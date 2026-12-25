"""Protótipo offline e independente de tokenização bilíngue PT-BR/EN.

O módulo não baixa modelos nem datasets.  Ele oferece:
- um protocolo pequeno de encode/decode;
- adaptadores determinísticos em stdlib (bytes e byte-BPE sintético de controle);
- extensão append-only de tokens com medição PT-BR/EN em splits separados;
- integração com scoring verificável de respostas, mantido em módulo separado.

Não é um framework completo nem executa treino/modelo.  As métricas de tokens são
medidas de compressão/integridade, não evidência de melhor compreensão semântica.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

SCHEMA_VERSION = "tokenizacao_ptbr.v1"

DEFAULT_BUDGETS = (32, 64, 128)
DEFAULT_DISCOVERY_RATIO = 0.70
DEFAULT_VALIDATION_RATIO = 0.15
DEFAULT_SEED = "tokenizacao-ptbr-v1"


class TokenizerAdapterProtocol(Protocol):
    """Contrato mínimo para plugar tokenizadores distintos no experimento."""

    @property
    def vocab_size(self) -> int:
        """Número de tokens regulares do vocabulário base."""

    @property
    def next_token_id(self) -> int:
        """Primeiro ID livre depois de tokens regulares e especiais/adicionados."""

    @property
    def special_tokens(self) -> Mapping[str, int]:
        """Mapeamento conteúdo literal -> ID para tokens especiais protegidos."""

    @property
    def unk_token_id(self) -> int | None:
        """ID de unknown, se existir."""

    def encode(self, text: str) -> list[int]:
        """Codifica texto sem adicionar moldura automática de chat/documento."""

    def decode(self, ids: Sequence[int]) -> str:
        """Decodifica IDs sem descartar tokens especiais."""


def _validate_special_tokens(special_tokens: Mapping[str, int] | None) -> dict[str, int]:
    items = dict(special_tokens or {})
    if len(set(items)) != len(items):
        raise ValueError("Tokens especiais duplicados.")
    ids = list(items.values())
    if len(set(ids)) != len(ids):
        raise ValueError("IDs de tokens especiais duplicados.")
    for content, token_id in items.items():
        if not content:
            raise ValueError("Token especial vazio.")
        if int(token_id) < 0:
            raise ValueError(f"ID especial negativo para {content!r}.")
    return {str(k): int(v) for k, v in items.items()}


def _group_literals_by_first_char(literals: Mapping[str, int]) -> dict[str, list[tuple[str, int]]]:
    grouped: dict[str, list[tuple[str, int]]] = {}
    for literal, token_id in sorted(literals.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        grouped.setdefault(literal[0], []).append((literal, token_id))
    return grouped




def _has_boundary_overlap(left: str, right: str) -> bool:
    """Detecta sobreposição sufixo/prefixo que criaria ambiguidade em textos adjacentes."""
    limit = min(len(left), len(right))
    return any(
        left.endswith(right[:size]) or right.endswith(left[:size])
        for size in range(1, limit + 1)
    )


def _overlaps_special_literal(token: str, special: str) -> bool:
    return bool(special) and (
        special in token or token in special or _has_boundary_overlap(token, special)
    )


def _encode_with_literal_tokens(
    text: str,
    literals: Mapping[str, int],
    encode_chunk: Callable[[str], list[int]],
) -> list[int]:
    """Divide em literais protegidos usando varredura leftmost-longest."""
    if not text:
        return []
    ids: list[int] = []
    grouped = _group_literals_by_first_char(literals)
    chunk_start = 0
    pos = 0
    while pos < len(text):
        match: tuple[str, int] | None = None
        for literal, token_id in grouped.get(text[pos], ()):
            if text.startswith(literal, pos):
                match = (literal, token_id)
                break
        if match is None:
            pos += 1
            continue
        literal, token_id = match
        if pos > chunk_start:
            ids.extend(encode_chunk(text[chunk_start:pos]))
        ids.append(token_id)
        pos += len(literal)
        chunk_start = pos
    if chunk_start < len(text):
        ids.extend(encode_chunk(text[chunk_start:]))
    return ids


class ByteTokenizerAdapter:
    """Tokenizador UTF-8 de bytes puros, útil como controle/double offline."""

    def __init__(self, special_tokens: Mapping[str, int] | None = None):
        self._special_tokens = _validate_special_tokens(special_tokens)
        collision = set(range(256)).intersection(self._special_tokens.values())
        if collision:
            raise ValueError(f"IDs especiais colidem com bytes 0..255: {sorted(collision)}")

    @property
    def vocab_size(self) -> int:
        return 256

    @property
    def next_token_id(self) -> int:
        ids = set(range(256)).union(self._special_tokens.values())
        return max(ids) + 1

    @property
    def special_tokens(self) -> Mapping[str, int]:
        return dict(self._special_tokens)

    @property
    def unk_token_id(self) -> int | None:
        return None

    def encode(self, text: str) -> list[int]:
        return _encode_with_literal_tokens(
            text,
            self._special_tokens,
            lambda chunk: list(chunk.encode("utf-8")),
        )

    def decode(self, ids: Sequence[int]) -> str:
        ordinary = bytearray()
        parts: list[str] = []
        inverse_specials = {v: k for k, v in self._special_tokens.items()}

        def flush() -> None:
            nonlocal ordinary
            if ordinary:
                parts.append(bytes(ordinary).decode("utf-8", errors="strict"))
                ordinary = bytearray()

        for raw_id in ids:
            token_id = int(raw_id)
            if token_id in inverse_specials:
                flush()
                parts.append(inverse_specials[token_id])
            elif 0 <= token_id <= 255:
                ordinary.append(token_id)
            else:
                raise ValueError(f"ID fora do vocabulário byte: {token_id}")
        flush()
        return "".join(parts)


class ByteBPETokenizerAdapter:
    """Byte-level BPE pequeno e determinístico, apenas para referência offline.

    O vocabulário aprendido começa nos bytes 0..255 e cresce em ordem de merges.
    Tokens especiais recebem IDs depois do vocabulário regular, evitando colisão.
    """

    def __init__(
        self,
        id_to_bytes: Mapping[int, bytes],
        merge_id_pairs: Sequence[tuple[int, int, int]],
        special_tokens: Mapping[str, int] | None = None,
    ):
        self._id_to_bytes = {int(k): bytes(v) for k, v in id_to_bytes.items()}
        self._bytes_to_id = {v: k for k, v in self._id_to_bytes.items()}
        if len(self._bytes_to_id) != len(self._id_to_bytes):
            raise ValueError("Vocabulário BPE contém sequências duplicadas.")
        self._merge_id_pairs = tuple((int(a), int(b), int(c)) for a, b, c in merge_id_pairs)
        self._pair_to_new = {(a, b): c for a, b, c in self._merge_id_pairs}
        self._pair_rank = {(a, b): rank for rank, (a, b, _c) in enumerate(self._merge_id_pairs)}
        self._special_tokens = _validate_special_tokens(special_tokens)
        regular_ids = set(self._id_to_bytes)
        collision = regular_ids.intersection(self._special_tokens.values())
        if collision:
            raise ValueError(f"IDs especiais colidem com vocabulário regular: {sorted(collision)}")

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_bytes)

    def has_exact_token(self, token: str) -> bool:
        return token.encode("utf-8") in self._id_to_bytes.values()

    @property
    def next_token_id(self) -> int:
        ids = set(self._id_to_bytes).union(self._special_tokens.values())
        return max(ids) + 1 if ids else 0

    @property
    def special_tokens(self) -> Mapping[str, int]:
        return dict(self._special_tokens)

    @property
    def unk_token_id(self) -> int | None:
        return None

    @property
    def merge_count(self) -> int:
        return len(self._merge_id_pairs)

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            best_pair: tuple[int, int] | None = None
            best_rank: int | None = None
            for idx in range(len(ids) - 1):
                pair = (ids[idx], ids[idx + 1])
                rank = self._pair_rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = self._pair_to_new[best_pair]
            merged: list[int] = []
            idx = 0
            while idx < len(ids):
                if idx + 1 < len(ids) and (ids[idx], ids[idx + 1]) == best_pair:
                    merged.append(new_id)
                    idx += 2
                else:
                    merged.append(ids[idx])
                    idx += 1
            ids = merged
        return ids

    def encode(self, text: str) -> list[int]:
        return _encode_with_literal_tokens(text, self._special_tokens, self._encode_chunk)

    def decode(self, ids: Sequence[int]) -> str:
        ordinary = bytearray()
        parts: list[str] = []
        inverse_specials = {v: k for k, v in self._special_tokens.items()}

        def flush() -> None:
            nonlocal ordinary
            if ordinary:
                parts.append(bytes(ordinary).decode("utf-8", errors="strict"))
                ordinary = bytearray()

        for raw_id in ids:
            token_id = int(raw_id)
            if token_id in inverse_specials:
                flush()
                parts.append(inverse_specials[token_id])
            elif token_id in self._id_to_bytes:
                ordinary.extend(self._id_to_bytes[token_id])
            else:
                raise ValueError(f"ID fora do vocabulário byte-BPE: {token_id}")
        flush()
        return "".join(parts)


def train_byte_bpe_tokenizer(
    texts: Sequence[str],
    *,
    target_vocab_size: int = 1024,
    min_pair_frequency: int = 2,
    max_train_chars: int = 250_000,
    special_token_strings: Sequence[str] = (),
) -> ByteBPETokenizerAdapter:
    """Treina um byte-BPE pequeno sem dependências, somente para controle offline.

    `target_vocab_size` conta apenas tokens regulares; especiais são acrescentados depois.
    """
    if target_vocab_size < 256:
        raise ValueError("target_vocab_size deve ser pelo menos 256 para byte-level BPE.")
    if min_pair_frequency < 1:
        raise ValueError("min_pair_frequency deve ser >= 1.")
    sequences: list[list[int]] = []
    used_chars = 0
    for text in texts:
        if used_chars >= max_train_chars:
            break
        remaining = max_train_chars - used_chars
        piece = text[:remaining]
        if piece:
            sequences.append(list(piece.encode("utf-8")))
            used_chars += len(piece)

    id_to_bytes: dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}
    merge_id_pairs: list[tuple[int, int, int]] = []
    while len(id_to_bytes) < target_vocab_size:
        counts: Counter[tuple[int, int]] = Counter()
        for seq in sequences:
            counts.update(zip(seq, seq[1:]))
        if not counts:
            break

        def pair_key(pair_freq: tuple[tuple[int, int], int]) -> tuple[int, bytes, bytes]:
            (left, right), freq = pair_freq
            return (-freq, id_to_bytes[left], id_to_bytes[right])

        (left, right), freq = min(counts.items(), key=pair_key)
        if freq < min_pair_frequency:
            break
        new_id = len(id_to_bytes)
        id_to_bytes[new_id] = id_to_bytes[left] + id_to_bytes[right]
        merge_id_pairs.append((left, right, new_id))
        new_sequences: list[list[int]] = []
        for seq in sequences:
            merged: list[int] = []
            idx = 0
            while idx < len(seq):
                if idx + 1 < len(seq) and seq[idx] == left and seq[idx + 1] == right:
                    merged.append(new_id)
                    idx += 2
                else:
                    merged.append(seq[idx])
                    idx += 1
            new_sequences.append(merged)
        sequences = new_sequences

    specials: dict[str, int] = {}
    next_id = max(id_to_bytes) + 1
    for content in special_token_strings:
        if content in specials:
            continue
        specials[content] = next_id
        next_id += 1
    return ByteBPETokenizerAdapter(id_to_bytes, merge_id_pairs, specials)


class HFTokenizerAdapter:
    """Adapter para tokenizador Hugging Face local, sem download.

    Aceita objetos `tokenizers.Tokenizer` ou `PreTrainedTokenizerFast` já carregados.
    `from_file` exige o pacote local `tokenizers`; não há reimplementação parcial da pipeline.
    """

    def __init__(self, tokenizer_obj: Any, *, source: str, special_tokens: Mapping[str, int] | None = None):
        self._tokenizer = tokenizer_obj
        self.source = source
        vocab = tokenizer_obj.get_vocab() if hasattr(tokenizer_obj, "get_vocab") else {}
        self._vocab = {str(k): int(v) for k, v in dict(vocab).items()}
        if special_tokens is not None:
            specials = dict(special_tokens)
        else:
            specials = {}
            decoder: Any = None
            try:
                if hasattr(tokenizer_obj, "get_added_tokens_decoder"):
                    decoder = tokenizer_obj.get_added_tokens_decoder()
                elif hasattr(tokenizer_obj, "added_tokens_decoder"):
                    decoder = tokenizer_obj.added_tokens_decoder
            except Exception:
                decoder = None
            if isinstance(decoder, Mapping):
                specials = {
                    str(token.content): int(token_id)
                    for token_id, token in decoder.items()
                    if getattr(token, "special", False) is True and getattr(token, "content", None) is not None
                }
            elif hasattr(tokenizer_obj, "get_added_vocab"):
                try:
                    specials = {str(k): int(v) for k, v in tokenizer_obj.get_added_vocab().items()}
                except Exception:
                    specials = {}
        self._special_tokens = _validate_special_tokens(specials)

    @classmethod
    def from_file(cls, path: str | Path) -> "HFTokenizerAdapter":
        local = Path(path)
        if not local.is_file():
            raise ValueError(f"tokenizer.json local não encontrado: {local}")
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ValueError("Pacote local 'tokenizers' é obrigatório para ler tokenizer.json real.") from exc
        tokenizer = Tokenizer.from_file(str(local))
        obj = json.loads(local.read_text(encoding="utf-8"))
        specials = {
            str(raw["content"]): int(raw["id"])
            for raw in obj.get("added_tokens", []) or []
            if isinstance(raw, Mapping)
            and raw.get("content") is not None
            and raw.get("id") is not None
            and raw.get("special") is True
        }
        return cls(tokenizer, source=str(local), special_tokens=specials)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def has_exact_token(self, token: str) -> bool:
        return token in self._vocab

    @property
    def next_token_id(self) -> int:
        ids = set(self._vocab.values()).union(self._special_tokens.values())
        return max(ids) + 1 if ids else 0

    @property
    def special_tokens(self) -> Mapping[str, int]:
        return dict(self._special_tokens)

    @property
    def unk_token_id(self) -> int | None:
        unk = getattr(self._tokenizer, "unk_token_id", None)
        return int(unk) if unk is not None else None

    def encode(self, text: str) -> list[int]:
        try:
            encoded = self._tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            encoded = self._tokenizer.encode(text)
        if hasattr(encoded, "ids"):
            return [int(x) for x in encoded.ids]
        return [int(x) for x in encoded]

    def decode(self, ids: Sequence[int]) -> str:
        try:
            return str(self._tokenizer.decode(list(ids), skip_special_tokens=False))
        except TypeError:
            return str(self._tokenizer.decode(list(ids)))


def make_special_token_map(contents: Sequence[str], *, start_id: int) -> dict[str, int]:
    if start_id < 0:
        raise ValueError("start_id deve ser >= 0.")
    return {content: start_id + idx for idx, content in enumerate(dict.fromkeys(contents))}


def _exists_exactly_in_base(base: TokenizerAdapterProtocol, token: str) -> bool:
    checker = getattr(base, "has_exact_token", None)
    if callable(checker) and checker(token):
        return True
    try:
        ids = base.encode(token)
        return len(ids) == 1 and base.decode(ids) == token
    except Exception:
        return False


class ExtendedTokenizerAdapter:
    """Wrapper append-only que preserva IDs antigos e adiciona literais ao final.

    A varredura é determinística leftmost-longest somente para extensões.  Tokens
    especiais continuam sendo tratados pelo próprio backend base dentro de cada chunk.
    """

    def __init__(
        self,
        base: TokenizerAdapterProtocol,
        extension_tokens: Sequence[str],
        *,
        start_id: int | None = None,
    ):
        self.base = base
        self.extension_tokens = list(dict.fromkeys(extension_tokens))
        if len(self.extension_tokens) != len(list(extension_tokens)):
            raise ValueError("Extensão contém tokens duplicados.")
        base_specials = dict(base.special_tokens)
        base_special_contents = set(base_specials)
        for token in self.extension_tokens:
            if not token:
                raise ValueError("Token de extensão vazio.")
            if _exists_exactly_in_base(base, token):
                raise ValueError(f"Token de extensão já existe como unidade atômica na base: {token!r}")
            if token in base_special_contents:
                raise ValueError(f"Extensão colide com token especial da base: {token!r}")
            if any(special and (special in token or token in special) for special in base_special_contents):
                raise ValueError(f"Extensão sobrepõe token especial da base: {token!r}")
            if any(_has_boundary_overlap(token, special) for special in base_special_contents):
                raise ValueError(f"Extensão tem sobreposição de borda com token especial da base: {token!r}")
        self.start_id = int(start_id if start_id is not None else base.next_token_id)
        if self.start_id < base.next_token_id:
            raise ValueError(
                f"start_id={self.start_id} colidiria com a base (next_token_id={base.next_token_id})."
            )
        self.extension_id_map = {token: self.start_id + idx for idx, token in enumerate(self.extension_tokens)}
        self._id_to_extension = {v: k for k, v in self.extension_id_map.items()}
        self._literals = dict(self.extension_id_map)

    @property
    def vocab_size(self) -> int:
        return self.base.vocab_size + len(self.extension_tokens)

    @property
    def next_token_id(self) -> int:
        return self.start_id + len(self.extension_tokens)

    @property
    def special_tokens(self) -> Mapping[str, int]:
        return dict(self.base.special_tokens)

    @property
    def unk_token_id(self) -> int | None:
        return self.base.unk_token_id

    def encode(self, text: str) -> list[int]:
        return _encode_with_literal_tokens(text, self._literals, self.base.encode)

    def decode(self, ids: Sequence[int]) -> str:
        parts: list[str] = []
        base_buffer: list[int] = []

        def flush() -> None:
            if base_buffer:
                parts.append(self.base.decode(base_buffer))
                base_buffer.clear()

        for raw_id in ids:
            token_id = int(raw_id)
            if token_id in self._id_to_extension:
                flush()
                parts.append(self._id_to_extension[token_id])
            else:
                base_buffer.append(token_id)
        flush()
        return "".join(parts)


@dataclass(frozen=True)
class CandidateToken:
    text: str
    frequency: int
    estimated_base_tokens: int
    estimated_savings: int
    utf8_bytes: int


def validate_utf8_text(text: str) -> str:
    """Valida que a string pode ser codificada como UTF-8 sem alterá-la."""
    text.encode("utf-8", errors="strict")
    return text


def evaluate_corpus(
    tokenizer: TokenizerAdapterProtocol,
    texts: Sequence[str],
    *,
    max_coverage_chars: int = 512,
    include_document_results: bool = False,
    protected_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Mede compressão, roundtrip e cobertura Unicode em corpus UTF-8."""
    total_tokens = 0
    total_bytes = 0
    total_chars = 0
    total_words = 0
    encode_failures = 0
    roundtrip_failures = 0
    unk_count = 0
    mismatch_examples: list[dict[str, Any]] = []
    unique_chars: set[str] = set()
    document_roundtrip_exact: list[bool] = []
    document_special_id_sequences: list[tuple[int, ...]] = []
    special_ids = set(tokenizer.special_tokens.values())
    if protected_token_ids:
        special_ids.update(int(token_id) for token_id in protected_token_ids)

    for idx, text in enumerate(texts):
        validate_utf8_text(text)
        total_chars += len(text)
        total_bytes += len(text.encode("utf-8"))
        total_words += len(re.findall(r"\S+", text))
        unique_chars.update(text)
        try:
            ids = tokenizer.encode(text)
            total_tokens += len(ids)
            if tokenizer.unk_token_id is not None:
                unk_count += sum(1 for token_id in ids if token_id == tokenizer.unk_token_id)
            document_special_id_sequences.append(tuple(token_id for token_id in ids if token_id in special_ids))
            decoded = tokenizer.decode(ids)
            document_roundtrip_exact.append(decoded == text)
            if decoded != text:
                roundtrip_failures += 1
                if len(mismatch_examples) < 3:
                    mismatch_examples.append(
                        {
                            "document_index": idx,
                            "input_preview": text[:120],
                            "decoded_preview": decoded[:120],
                        }
                    )
        except Exception as exc:  # adapter externo pode falhar; a métrica deve expor isso
            encode_failures += 1
            document_roundtrip_exact.append(False)
            document_special_id_sequences.append(())
            if len(mismatch_examples) < 3:
                mismatch_examples.append({"document_index": idx, "error": f"{type(exc).__name__}: {exc}"})

    coverage_total = 0
    coverage_ok = 0
    for char in sorted(unique_chars)[:max_coverage_chars]:
        coverage_total += 1
        try:
            if tokenizer.decode(tokenizer.encode(char)) == char:
                coverage_ok += 1
        except Exception:
            pass

    docs = len(texts)
    exact_total = max(0, docs - encode_failures)
    roundtrip_exact = exact_total - roundtrip_failures
    result = {
        "documents": docs,
        "characters": total_chars,
        "utf8_bytes": total_bytes,
        "whitespace_words": total_words,
        "tokens": total_tokens,
        "fertility_tokens_per_word": round(total_tokens / total_words, 6) if total_words else None,
        "tokens_per_byte": round(total_tokens / total_bytes, 6) if total_bytes else None,
        "bytes_per_token": round(total_bytes / total_tokens, 6) if total_tokens else None,
        "characters_per_token": round(total_chars / total_tokens, 6) if total_tokens else None,
        "mean_tokens_per_document": round(total_tokens / docs, 6) if docs else None,
        "encode_failures": encode_failures,
        "roundtrip_exact_documents": roundtrip_exact,
        "roundtrip_exact_ratio": round(roundtrip_exact / docs, 6) if docs else None,
        "roundtrip_failures": roundtrip_failures,
        "character_roundtrip_coverage": round(coverage_ok / coverage_total, 6) if coverage_total else None,
        "character_roundtrip_checked": coverage_total,
        "unique_characters": len(unique_chars),
        "unk_token_count": unk_count,
        "unk_token_rate": round(unk_count / total_tokens, 8) if total_tokens else None,
        "mismatch_examples": mismatch_examples,
    }
    if include_document_results:
        result["_roundtrip_exact_by_document"] = document_roundtrip_exact
        result["_special_id_sequences_by_document"] = document_special_id_sequences
    return result


def compare_metric_tokens(baseline: Mapping[str, Any], variant: Mapping[str, Any]) -> dict[str, Any]:
    base_tokens = int(baseline.get("tokens") or 0)
    variant_tokens = int(variant.get("tokens") or 0)
    saved = base_tokens - variant_tokens
    return {
        "baseline_tokens": base_tokens,
        "variant_tokens": variant_tokens,
        "tokens_saved": saved,
        "token_saving_ratio": round(saved / base_tokens, 6) if base_tokens else 0.0,
        "token_delta": variant_tokens - base_tokens,
        "roundtrip_exact_ratio_delta": round(
            float(variant.get("roundtrip_exact_ratio") or 0.0) - float(baseline.get("roundtrip_exact_ratio") or 0.0),
            6,
        ),
    }


def dedupe_documents(texts: Sequence[str]) -> list[str]:
    """Remove duplicatas exatas preservando a primeira ocorrência."""
    return list(dict.fromkeys(texts))


def deterministic_split(
    texts: Sequence[str],
    *,
    seed: str = DEFAULT_SEED,
    discovery_ratio: float = DEFAULT_DISCOVERY_RATIO,
    validation_ratio: float = DEFAULT_VALIDATION_RATIO,
) -> dict[str, list[str]]:
    """Split determinístico discovery/validation/holdout após deduplicação exata."""
    docs = dedupe_documents(texts)
    if not 0.0 < discovery_ratio < 1.0 or not 0.0 < validation_ratio < 1.0:
        raise ValueError("Ratios de split devem estar em (0, 1).")
    if discovery_ratio + validation_ratio >= 1.0:
        raise ValueError("discovery_ratio + validation_ratio deve ser < 1.")
    keyed = sorted(
        docs,
        key=lambda doc: hashlib.sha256((seed + "\0" + doc).encode("utf-8")).hexdigest(),
    )
    n = len(keyed)
    if n >= 3:
        n_discovery = max(1, int(n * discovery_ratio))
        n_validation = max(1, int(n * validation_ratio))
        if n_discovery + n_validation >= n:
            n_validation = 1
            n_discovery = n - 2
    elif n == 2:
        n_discovery, n_validation = 1, 1
    elif n == 1:
        n_discovery, n_validation = 1, 0
    else:
        n_discovery, n_validation = 0, 0
    return {
        "discovery": keyed[:n_discovery],
        "validation": keyed[n_discovery : n_discovery + n_validation],
        "holdout": keyed[n_discovery + n_validation :],
    }


def _split_reserving_shared_for_discovery(
    documents: Sequence[str], shared_documents: set[str], seed: str
) -> tuple[dict[str, list[str]], int]:
    unique_documents = dedupe_documents(documents)
    shared = [doc for doc in unique_documents if doc in shared_documents]
    exclusive = [doc for doc in unique_documents if doc not in shared_documents]
    split = deterministic_split(exclusive, seed=seed)
    split["discovery"] = sorted(
        shared + split["discovery"],
        key=lambda doc: hashlib.sha256((seed + "\0" + doc).encode("utf-8")).hexdigest(),
    )
    return split, len(shared)


def _capped_bilingual_documents(
    ptbr_texts: Sequence[str], en_texts: Sequence[str], max_chars: int | None
) -> list[str]:
    if max_chars is None:
        return list(ptbr_texts) + list(en_texts)
    if max_chars < 2:
        raise ValueError("max_discovery_chars deve ser pelo menos 2 para o controle bilíngue sintético.")
    en_budget = max_chars // 2
    ptbr_budget = max_chars - en_budget
    return cap_documents_by_chars(ptbr_texts, ptbr_budget) + cap_documents_by_chars(en_texts, en_budget)


def split_report(split: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    return {
        name: {
            "documents": len(docs),
            "characters": sum(len(x) for x in docs),
            "sha256": hashlib.sha256("\x1e".join(docs).encode("utf-8")).hexdigest(),
        }
        for name, docs in split.items()
    }


def cap_documents_by_chars(texts: Sequence[str], max_chars: int | None) -> list[str]:
    if max_chars is None or max_chars <= 0:
        return list(texts)
    out: list[str] = []
    used = 0
    for text in texts:
        if used >= max_chars:
            break
        piece = text[: max_chars - used]
        if piece:
            out.append(piece)
            used += len(piece)
    return out


_WORD_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", re.UNICODE)


def _valid_candidate_text(token: str, special_strings: Sequence[str], max_token_bytes: int) -> bool:
    if not token or not any(ch.isalpha() for ch in token):
        return False
    encoded = token.encode("utf-8")
    if len(encoded) < 2 or len(encoded) > max_token_bytes:
        return False
    if token[-1].isspace() or "\n" in token or "\r" in token or "\t" in token:
        return False
    if "<" in token or ">" in token:
        return False
    return not any(_overlaps_special_literal(token, special) for special in special_strings)


def generate_ptbr_candidates(
    discovery_texts: Sequence[str],
    base: TokenizerAdapterProtocol,
    *,
    min_frequency: int = 3,
    max_candidates: int = 192,
    max_token_bytes: int = 32,
    max_word_chars: int = 40,
    include_phrases: bool = True,
) -> list[CandidateToken]:
    """Extrai candidatos PT-BR por frequência em discovery, sem tocar holdout."""
    if min_frequency < 1:
        raise ValueError("min_frequency deve ser >= 1.")
    counts: Counter[str] = Counter()
    for text in discovery_texts:
        words = list(_WORD_RE.finditer(text))
        for match in words:
            word = match.group(0)
            counts[word] += 1
            if match.start() > 0 and text[match.start() - 1] == " ":
                counts[" " + word] += 1
            if len(word) <= max_word_chars:
                upper = min(12, len(word))
                for size in range(3, upper + 1):
                    if size == len(word):
                        continue
                    for start in range(0, len(word) - size + 1):
                        counts[word[start : start + size]] += 1
        if include_phrases:
            for ngram in (2, 3):
                for idx in range(0, len(words) - ngram + 1):
                    group = words[idx : idx + ngram]
                    contiguous = all(
                        text[group[j].end() : group[j + 1].start()] == " " for j in range(len(group) - 1)
                    )
                    if contiguous:
                        counts[text[group[0].start() : group[-1].end()]] += 1

    specials = list(base.special_tokens)
    candidates: list[CandidateToken] = []
    for token, freq in counts.items():
        if freq < min_frequency or not _valid_candidate_text(token, specials, max_token_bytes):
            continue
        base_cost = len(base.encode(token))
        if _exists_exactly_in_base(base, token):
            continue
        estimated = max(0, base_cost - 1) * freq
        candidates.append(
            CandidateToken(
                text=token,
                frequency=int(freq),
                estimated_base_tokens=base_cost,
                estimated_savings=int(estimated),
                utf8_bytes=len(token.encode("utf-8")),
            )
        )
    candidates.sort(
        key=lambda c: (-c.frequency, -c.estimated_savings, -len(c.text.encode("utf-8")), c.text)
    )
    return candidates[:max_candidates]


def candidate_to_dict(candidate: CandidateToken) -> dict[str, Any]:
    return {
        "text": candidate.text,
        "frequency": candidate.frequency,
        "estimated_base_tokens": candidate.estimated_base_tokens,
        "estimated_savings": candidate.estimated_savings,
        "utf8_bytes": candidate.utf8_bytes,
    }


def corpus_token_count(tokenizer: TokenizerAdapterProtocol, texts: Sequence[str]) -> int:
    return sum(len(tokenizer.encode(text)) for text in texts)


def _overlapping_positions(text: str, needle: str) -> tuple[int, ...]:
    positions: list[int] = []
    start = text.find(needle)
    while start >= 0:
        positions.append(start)
        start = text.find(needle, start + 1)
    return tuple(positions)


class _OccurrenceTokenCounter:
    """Contador exato do wrapper leftmost-longest usando ocorrências pré-indexadas.

    Evita re-tokenizar a validation inteira em cada avaliação greedy.  O resultado deve
    ser idêntico a `len(ExtendedTokenizerAdapter(base, tokens).encode(text))`; um teste
    cobre essa equivalência em texto misto.
    """

    def __init__(
        self,
        base: TokenizerAdapterProtocol,
        candidates: Sequence[CandidateToken],
        texts: Sequence[str],
    ):
        self.base = base
        self.chunk_cache: dict[str, int] = {}
        self.documents: list[tuple[str, dict[str, tuple[int, ...]]]] = []
        candidate_texts = list(dict.fromkeys(candidate.text for candidate in candidates))
        for text in texts:
            occurrences: dict[str, tuple[int, ...]] = {}
            for literal in candidate_texts:
                positions = _overlapping_positions(text, literal)
                if positions:
                    occurrences[literal] = positions
            self.documents.append((text, occurrences))

    def _base_count(self, chunk: str) -> int:
        cached = self.chunk_cache.get(chunk)
        if cached is not None:
            return cached
        count = len(self.base.encode(chunk))
        self.chunk_cache[chunk] = count
        return count

    def count(self, extension_tokens: Sequence[str]) -> int:
        selected = set(extension_tokens)
        total = 0
        for text, occurrences in self.documents:
            by_start: dict[int, tuple[int, int]] = {}
            active_literals = [token for token in selected if token in occurrences]
            for literal in active_literals:
                positions = occurrences.get(literal, ())
                width = len(literal)
                for start in positions:
                    end = start + width
                    current = by_start.get(start)
                    if current is None or width > current[1] - current[0]:
                        by_start[start] = (start, end)
            pos = 0
            cursor = 0
            while pos < len(text):
                interval = by_start.get(pos)
                if interval is None:
                    pos += 1
                    continue
                start, end = interval
                if start > cursor:
                    total += self._base_count(text[cursor:start])
                total += 1
                cursor = end
                pos = end
            if cursor < len(text):
                total += self._base_count(text[cursor:])
        return total


def select_extension_sequence(
    base: TokenizerAdapterProtocol,
    candidates: Sequence[CandidateToken],
    validation_ptbr: Sequence[str],
    validation_en: Sequence[str],
    *,
    strategy: str,
    max_budget: int,
    en_regression_tolerance: int = 0,
    min_candidate_gain: int = 1,
    marginal_pool_size: int = 48,
) -> dict[str, Any]:
    """Seleciona extensões usando somente validation; holdout permanece intocado.

    `frequency` usa a ordem de frequência, mas mede a economia real ao inserir.
    `marginal` reavalia greedy a economia real de tokens em PT-BR a cada passo,
    dentro de um pool contido de candidatos.
    """
    if strategy not in {"frequency", "marginal"}:
        raise ValueError("strategy deve ser 'frequency' ou 'marginal'.")
    if max_budget < 0:
        raise ValueError("max_budget deve ser >= 0.")
    if max_budget == 0 or not candidates:
        return {"strategy": strategy, "tokens": [], "steps": [], "evaluations": 0}
    special_strings = list(base.special_tokens)
    candidates = [
        candidate
        for candidate in candidates
        if not any(_overlaps_special_literal(candidate.text, special) for special in special_strings)
    ]
    if not candidates:
        return {"strategy": strategy, "tokens": [], "steps": [], "evaluations": 0}

    if strategy == "frequency":
        ordered = list(candidates)
    else:
        ordered = sorted(
            candidates,
            key=lambda c: (-c.estimated_savings, -c.frequency, -len(c.text.encode("utf-8")), c.text),
        )[: max(1, marginal_pool_size)]

    accepted: list[str] = []
    steps: list[dict[str, Any]] = []
    evaluations = 0
    counter_pt = _OccurrenceTokenCounter(base, candidates, validation_ptbr)
    counter_en = _OccurrenceTokenCounter(base, candidates, validation_en)
    current_pt = counter_pt.count(())
    current_en = counter_en.count(())
    initial_en = current_en

    def evaluate_tokens(tokens: Sequence[str]) -> tuple[int, int]:
        nonlocal evaluations
        evaluations += 1
        return counter_pt.count(tokens), counter_en.count(tokens)

    if strategy == "frequency":
        for candidate in ordered:
            if len(accepted) >= max_budget:
                break
            trial_tokens = accepted + [candidate.text]
            trial_pt, trial_en = evaluate_tokens(trial_tokens)
            saving = current_pt - trial_pt
            en_delta = trial_en - current_en
            cumulative_en_delta = trial_en - initial_en
            feasible = saving >= min_candidate_gain and cumulative_en_delta <= en_regression_tolerance
            steps.append(
                {
                    "candidate": candidate.text,
                    "frequency": candidate.frequency,
                    "marginal_ptbr_tokens_saved": saving,
                    "marginal_en_token_delta": en_delta,
                    "cumulative_en_token_delta": cumulative_en_delta,
                    "accepted": feasible,
                }
            )
            if feasible:
                accepted.append(candidate.text)
                current_pt, current_en = trial_pt, trial_en
    else:
        remaining = list(ordered)
        while len(accepted) < max_budget and remaining:
            best: dict[str, Any] | None = None
            iteration_rows: list[dict[str, Any]] = []
            for candidate in remaining:
                trial_tokens = accepted + [candidate.text]
                trial_pt, trial_en = evaluate_tokens(trial_tokens)
                saving = current_pt - trial_pt
                en_delta = trial_en - current_en
                cumulative_en_delta = trial_en - initial_en
                feasible = saving >= min_candidate_gain and cumulative_en_delta <= en_regression_tolerance
                row = {
                    "candidate": candidate.text,
                    "frequency": candidate.frequency,
                    "marginal_ptbr_tokens_saved": saving,
                    "marginal_en_token_delta": en_delta,
                    "cumulative_en_token_delta": cumulative_en_delta,
                    "feasible": feasible,
                }
                iteration_rows.append(row)
                if feasible and (
                    best is None
                    or (saving, -en_delta, candidate.frequency, len(candidate.text), candidate.text)
                    > (
                        best["marginal_ptbr_tokens_saved"],
                        -best["marginal_en_token_delta"],
                        best["frequency"],
                        len(best["candidate"]),
                        best["candidate"],
                    )
                ):
                    best = row
            ranked_preview = [
                dict(row)
                for row in sorted(
                    iteration_rows,
                    key=lambda row: (-row["marginal_ptbr_tokens_saved"], row["marginal_en_token_delta"], row["candidate"]),
                )[:8]
            ]
            if best is None:
                steps.append(
                    {
                        "accepted": False,
                        "reason": "no_feasible_candidate",
                        "evaluated_count": len(iteration_rows),
                        "evaluations_preview": ranked_preview,
                    }
                )
                break
            chosen = best["candidate"]
            accepted.append(chosen)
            current_pt, current_en = evaluate_tokens(accepted)
            best["accepted"] = True
            best["evaluated_count"] = len(iteration_rows)
            best["evaluations_preview"] = ranked_preview
            steps.append(best)
            remaining = [c for c in remaining if c.text != chosen]

    return {
        "strategy": strategy,
        "tokens": accepted,
        "steps": steps,
        "evaluations": evaluations,
        "validation_ptbr_tokens_final": current_pt,
        "validation_en_tokens_initial": initial_en,
        "validation_en_tokens_final": current_en,
        "cumulative_en_token_delta": current_en - initial_en,
    }


def validate_extension_integrity(base: TokenizerAdapterProtocol, extended: ExtendedTokenizerAdapter) -> dict[str, Any]:
    special_rows: list[dict[str, Any]] = []
    specials_ok = True
    for content, expected_id in sorted(base.special_tokens.items(), key=lambda kv: kv[1]):
        try:
            encoded = extended.encode(content)
            decoded = extended.decode([expected_id])
            atomic = encoded == [expected_id]
            roundtrip = decoded == content
        except Exception:
            atomic = False
            roundtrip = False
        specials_ok = specials_ok and atomic and roundtrip
        special_rows.append(
            {"token": content, "expected_id": expected_id, "atomic_encode": atomic, "roundtrip_decode": roundtrip}
        )
    extension_ids = list(extended.extension_id_map.values())
    return {
        "append_only": bool(extension_ids) and min(extension_ids, default=extended.start_id) >= base.next_token_id,
        "base_next_token_id": base.next_token_id,
        "extension_start_id": extended.start_id,
        "extension_ids": extension_ids,
        "existing_ids_preserved_structurally": extended.start_id >= base.next_token_id,
        "special_tokens_preserved": specials_ok,
        "special_token_checks": special_rows,
    }


def assess_model_extension_compatibility(
    extended: ExtendedTokenizerAdapter,
    model_config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Avalia compatibilidade estrutural com um config.json local, sem carregar pesos."""
    base_next = extended.base.next_token_id
    required_rows = extended.next_token_id
    extension_count = len(extended.extension_tokens)
    if model_config is None:
        return {
            "status": "config_not_provided",
            "base_next_token_id": base_next,
            "required_rows": required_rows,
            "extension_count": extension_count,
            "checks": [
                "informe config.json local para verificar vocab_size e tie_word_embeddings",
                "a ausência de config não bloqueia o plano de tokenização, mas bloqueia afirmações de compatibilidade",
            ],
        }

    raw_vocab = model_config.get("vocab_size")
    try:
        config_vocab = int(raw_vocab) if raw_vocab is not None else None
    except (TypeError, ValueError, OverflowError):
        config_vocab = None
    tied_raw = model_config.get("tie_word_embeddings")
    tied = bool(tied_raw) if tied_raw is not None else None
    architectures = model_config.get("architectures")
    warnings: list[str] = []
    errors: list[str] = []

    if config_vocab is None:
        errors.append("config.vocab_size ausente ou inválido")
        rows_to_add = None
        status = "unknown_vocab_size"
    elif config_vocab < base_next:
        errors.append(
            f"config.vocab_size={config_vocab} é menor que base.next_token_id={base_next}; a base já é incompatível"
        )
        rows_to_add = None
        status = "base_incompatible"
    elif config_vocab < required_rows:
        rows_to_add = required_rows - config_vocab
        status = "expansion_required"
    else:
        rows_to_add = 0
        status = "rows_already_allocated"
        warnings.append(
            "as linhas já existem estruturalmente (possível padding), mas ainda exigem inicialização/validação explícita"
        )

    control_token_ids: dict[str, list[int]] = {}
    extension_ids = set(extended.extension_id_map.values())
    control_collisions: dict[str, list[int]] = {}
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        raw_ids = model_config.get(key)
        if raw_ids is None:
            continue
        values = raw_ids if isinstance(raw_ids, (list, tuple)) else [raw_ids]
        parsed: set[int] = set()
        for value in values:
            try:
                parsed.add(int(value))
            except (TypeError, ValueError, OverflowError):
                warnings.append(f"{key} contém valor não inteiro ignorado: {value!r}")
        if parsed:
            control_token_ids[key] = sorted(parsed)
            collision = sorted(parsed.intersection(extension_ids))
            if collision:
                control_collisions[key] = collision
    if control_collisions:
        errors.append(f"IDs adicionados colidem com BOS/EOS/PAD do config: {control_collisions}")

    if tied is True:
        matrix_requirement = "tied: expandir/inicializar uma matriz compartilhada de entrada e saída"
    elif tied is False:
        matrix_requirement = "untied: expandir/inicializar embed_tokens e lm_head separadamente"
    else:
        matrix_requirement = "tie_word_embeddings desconhecido: inspecionar implementação antes do treino"
        warnings.append("tie_word_embeddings ausente; a exigência de lm_head não pode ser provada pelo config")

    return {
        "status": status,
        "architectures": architectures,
        "config_vocab_size": config_vocab,
        "tie_word_embeddings": tied,
        "base_next_token_id": base_next,
        "required_rows": required_rows,
        "extension_count": extension_count,
        "rows_to_add_beyond_current_config": rows_to_add,
        "control_token_ids": control_token_ids,
        "extension_control_token_collisions": control_collisions,
        "matrix_requirement": matrix_requirement,
        "errors": errors,
        "warnings": warnings,
        "compatible": not errors,
    }


def embedding_extension_plan(
    base: TokenizerAdapterProtocol,
    extended: ExtendedTokenizerAdapter,
    model_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Plano read-only para expansão de embeddings/saída em pós-treino."""
    rows: list[dict[str, Any]] = []
    for token, new_id in sorted(extended.extension_id_map.items(), key=lambda kv: kv[1]):
        decomposition = base.encode(token)
        rows.append(
            {
                "token": token,
                "new_id": new_id,
                "base_decomposition_ids": decomposition,
                "base_decomposition_length": len(decomposition),
                "input_embedding_init_proposal": "média das linhas da decomposição base ou mean_resizing",
                "output_embedding_init_proposal": "mesma média se tied; distribuição controlada/média se untied",
            }
        )
    return {
        "weights_modified": False,
        "append_only_ids": extended.start_id >= base.next_token_id,
        "required_input_embedding_rows": extended.next_token_id,
        "required_lm_head_rows_if_untied": extended.next_token_id,
        "tied_lm_head_requirement": "se tied, a mesma linha nova serve entrada e saída; se untied, expandir as duas matrizes",
        "new_rows": rows,
        "model_compatibility": assess_model_extension_compatibility(extended, model_config),
        "compatibility_checks": [
            "config.vocab_size deve ser atualizado para cobrir next_token_id",
            "tokenizer/model devem ser salvos juntos; tokenizer novo com pesos antigos é incompatível",
            "tokens especiais e IDs 0..base.next_token_id-1 não podem ser remapeados",
            "validar padding/múltiplos de hardware separadamente; padding não é token linguístico",
            "modelos com embeddings amarrados exigem uma única expansão; modelos untied exigem embed_tokens e lm_head",
        ],
    }


def _language_metric_pair(
    base: TokenizerAdapterProtocol,
    variant: TokenizerAdapterProtocol,
    texts: Sequence[str],
    *,
    protected_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    baseline = evaluate_corpus(
        base, texts, include_document_results=True, protected_token_ids=protected_token_ids
    )
    variant_metrics = evaluate_corpus(
        variant, texts, include_document_results=True, protected_token_ids=protected_token_ids
    )
    base_flags = baseline.pop("_roundtrip_exact_by_document")
    variant_flags = variant_metrics.pop("_roundtrip_exact_by_document")
    base_special_sequences = baseline.pop("_special_id_sequences_by_document")
    variant_special_sequences = variant_metrics.pop("_special_id_sequences_by_document")
    regressions = [idx for idx, (before, after) in enumerate(zip(base_flags, variant_flags)) if before and not after]
    repaired = [idx for idx, (before, after) in enumerate(zip(base_flags, variant_flags)) if not before and after]
    special_mismatches = [
        idx
        for idx, (before, after) in enumerate(zip(base_special_sequences, variant_special_sequences))
        if before != after
    ]
    comparison = compare_metric_tokens(baseline, variant_metrics)
    comparison["roundtrip_regressions"] = len(regressions)
    comparison["roundtrip_regression_document_indexes"] = regressions[:10]
    comparison["roundtrip_repaired_documents"] = len(repaired)
    comparison["special_id_sequence_mismatches"] = len(special_mismatches)
    comparison["special_id_sequence_mismatch_document_indexes"] = special_mismatches[:10]
    comparison["special_id_sequences_preserved"] = not special_mismatches
    comparison["special_id_sequence_mismatch_examples"] = [
        {
            "document_index": idx,
            "baseline_special_ids": list(base_special_sequences[idx]),
            "variant_special_ids": list(variant_special_sequences[idx]),
        }
        for idx in special_mismatches[:3]
    ]
    return {"baseline": baseline, "variant": variant_metrics, "comparison": comparison}


def _metric_pair_report(
    base: TokenizerAdapterProtocol,
    variant: TokenizerAdapterProtocol,
    ptbr_texts: Sequence[str],
    en_texts: Sequence[str],
    *,
    protected_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    return {
        "ptbr": _language_metric_pair(base, variant, ptbr_texts, protected_token_ids=protected_token_ids),
        "en": _language_metric_pair(base, variant, en_texts, protected_token_ids=protected_token_ids),
    }


def _model_config_control_token_ids(model_config: Mapping[str, Any] | None) -> list[int]:
    if model_config is None:
        return []
    protected: set[int] = set()
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        raw_ids = model_config.get(key)
        if raw_ids is None:
            continue
        values = raw_ids if isinstance(raw_ids, (list, tuple)) else [raw_ids]
        for value in values:
            try:
                protected.add(int(value))
            except (TypeError, ValueError, OverflowError):
                continue
    return sorted(protected)



def run_bilingual_extension_experiment(
    ptbr_documents: Sequence[str],
    en_documents: Sequence[str],
    *,
    base_tokenizer: TokenizerAdapterProtocol | None = None,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    seed: str = DEFAULT_SEED,
    reference_vocab_size: int = 1024,
    reference_special_tokens: Sequence[str] = (),
    candidate_min_frequency: int = 3,
    max_candidates: int = 192,
    marginal_pool_size: int = 48,
    max_token_bytes: int = 32,
    max_discovery_chars: int | None = 250_000,
    max_selection_chars: int | None = 25_000,
    en_regression_tolerance: int = 0,
    min_candidate_gain: int = 1,
    min_ptbr_improvement_ratio: float = 0.01,
    model_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Executa experimento offline com separação discovery/validation/holdout.

    O baseline é inalterado.  Se nenhum tokenizer externo for passado, treina-se uma
    referência byte-BPE somente no discovery combinado; isso é um controle de brinquedo,
    não um tokenizer de produção.
    """
    clean_budgets = sorted({int(b) for b in budgets if int(b) > 0})
    if not clean_budgets:
        raise ValueError("Informe ao menos um budget positivo.")
    if min_ptbr_improvement_ratio < 0:
        raise ValueError("min_ptbr_improvement_ratio deve ser >= 0.")

    shared_documents = set(dedupe_documents(ptbr_documents)).intersection(dedupe_documents(en_documents))
    pt_split, pt_shared_in_discovery = _split_reserving_shared_for_discovery(
        ptbr_documents, shared_documents, seed + ":pt-BR"
    )
    en_split, en_shared_in_discovery = _split_reserving_shared_for_discovery(
        en_documents, shared_documents, seed + ":en"
    )
    if not pt_split["discovery"] or not en_split["discovery"]:
        raise ValueError("Corpora PT-BR e EN precisam ter documentos após deduplicação.")
    for language, split in (("pt-BR", pt_split), ("en", en_split)):
        if not split["validation"] or not split["holdout"]:
            raise ValueError(
                f"Corpus {language} precisa de ao menos 3 documentos exclusivos para discovery/validation/holdout."
            )

    explicit_synthetic_byte_bpe = isinstance(base_tokenizer, ByteBPETokenizerAdapter)
    using_synthetic_reference_control = base_tokenizer is None or explicit_synthetic_byte_bpe
    if base_tokenizer is None:
        combined_discovery = _capped_bilingual_documents(
            pt_split["discovery"], en_split["discovery"], max_discovery_chars
        )
        base_tokenizer = train_byte_bpe_tokenizer(
            combined_discovery,
            target_vocab_size=reference_vocab_size,
            max_train_chars=sum(len(text) for text in combined_discovery),
            special_token_strings=reference_special_tokens,
        )
        baseline_kind = "synthetic_stdlib_byte_bpe_reference_discovery_only"
    elif explicit_synthetic_byte_bpe:
        baseline_kind = "synthetic_explicit_byte_bpe_adapter"
    else:
        baseline_kind = "external_local_adapter"

    config_control_token_ids = _model_config_control_token_ids(model_config)
    discovery_pt_for_candidates = cap_documents_by_chars(pt_split["discovery"], max_discovery_chars)
    candidates = generate_ptbr_candidates(
        discovery_pt_for_candidates,
        base_tokenizer,
        min_frequency=candidate_min_frequency,
        max_candidates=max_candidates,
        max_token_bytes=max_token_bytes,
    )
    max_budget = max(clean_budgets)
    greedy_selection_pt = cap_documents_by_chars(pt_split["validation"], max_selection_chars)
    greedy_selection_en = cap_documents_by_chars(en_split["validation"], max_selection_chars)
    validation_pt = list(pt_split["validation"])
    validation_en = list(en_split["validation"])
    selections = {
        strategy: select_extension_sequence(
            base_tokenizer,
            candidates,
            greedy_selection_pt,
            greedy_selection_en,
            strategy=strategy,
            max_budget=max_budget,
            en_regression_tolerance=en_regression_tolerance,
            min_candidate_gain=min_candidate_gain,
            marginal_pool_size=marginal_pool_size,
        )
        for strategy in ("frequency", "marginal")
    }

    validation_entries: list[dict[str, Any]] = []
    strategy_best: dict[str, dict[str, Any]] = {}
    for strategy, selection in selections.items():
        feasible_entries: list[dict[str, Any]] = []
        for budget in clean_budgets:
            tokens = selection["tokens"][:budget]
            if not tokens:
                continue
            extended = ExtendedTokenizerAdapter(base_tokenizer, tokens)
            metrics = _metric_pair_report(
                base_tokenizer,
                extended,
                validation_pt,
                validation_en,
                protected_token_ids=config_control_token_ids,
            )
            integrity = validate_extension_integrity(base_tokenizer, extended)
            pt_cmp = metrics["ptbr"]["comparison"]
            en_cmp = metrics["en"]["comparison"]
            hard_pass = (
                integrity["append_only"]
                and integrity["special_tokens_preserved"]
                and en_cmp["token_delta"] <= en_regression_tolerance
                and pt_cmp["token_saving_ratio"] >= min_ptbr_improvement_ratio
                and pt_cmp["roundtrip_exact_ratio_delta"] >= 0
                and en_cmp["roundtrip_exact_ratio_delta"] >= 0
                and pt_cmp["roundtrip_regressions"] == 0
                and en_cmp["roundtrip_regressions"] == 0
                and pt_cmp["special_id_sequence_mismatches"] == 0
                and en_cmp["special_id_sequence_mismatches"] == 0
            )
            entry = {
                "strategy": strategy,
                "budget": budget,
                "actual_extension_count": len(tokens),
                "extension_tokens_preview": tokens[:20],
                "metrics": metrics,
                "integrity": integrity,
                "validation_gate_pass": hard_pass,
            }
            validation_entries.append(entry)
            if hard_pass:
                feasible_entries.append(entry)
        if feasible_entries:
            strategy_best[strategy] = max(
                feasible_entries,
                key=lambda row: (
                    row["metrics"]["ptbr"]["comparison"]["token_saving_ratio"],
                    -row["metrics"]["en"]["comparison"]["token_delta"],
                    -row["budget"],
                ),
            )

    overall_winner = None
    if strategy_best:
        overall_winner = max(
            strategy_best.values(),
            key=lambda row: (
                row["metrics"]["ptbr"]["comparison"]["token_saving_ratio"],
                -row["metrics"]["en"]["comparison"]["token_delta"],
                -row["budget"],
                1 if row["strategy"] == "marginal" else 0,
            ),
        )

    holdout_baseline_metrics = {
        "ptbr": evaluate_corpus(base_tokenizer, pt_split["holdout"]),
        "en": evaluate_corpus(base_tokenizer, en_split["holdout"]),
    }
    holdout_entries: list[dict[str, Any]] = []
    for strategy, selection in sorted(selections.items()):
        if strategy in strategy_best:
            holdout_budget = int(strategy_best[strategy]["budget"])
            selection_rule = "validation_best"
        else:
            available_budgets = [budget for budget in clean_budgets if selection["tokens"][:budget]]
            if not available_budgets:
                continue
            holdout_budget = max(available_budgets)
            selection_rule = "max_budget_no_validation_gate_pass"
        tokens = selection["tokens"][:holdout_budget]
        if not tokens:
            continue
        extended = ExtendedTokenizerAdapter(base_tokenizer, tokens)
        metrics = _metric_pair_report(
            base_tokenizer,
            extended,
            pt_split["holdout"],
            en_split["holdout"],
            protected_token_ids=config_control_token_ids,
        )
        integrity = validate_extension_integrity(base_tokenizer, extended)
        holdout_entries.append(
            {
                "strategy": strategy,
                "budget": holdout_budget,
                "selection_rule": selection_rule,
                "actual_extension_count": len(tokens),
                "metrics": metrics,
                "integrity": integrity,
            }
        )

    champion_holdout = next((row for row in holdout_entries if overall_winner and row["strategy"] == overall_winner["strategy"]), None)
    holdout_gate_reasons: list[str] = []
    champion_pass = False
    if overall_winner is None:
        holdout_gate_reasons.append("nenhuma alternativa passou no gate de validação")
    elif champion_holdout is None:
        holdout_gate_reasons.append("campeão de validação ausente em holdout")
    else:
        pt_cmp = champion_holdout["metrics"]["ptbr"]["comparison"]
        en_cmp = champion_holdout["metrics"]["en"]["comparison"]
        if pt_cmp["token_saving_ratio"] < min_ptbr_improvement_ratio:
            holdout_gate_reasons.append("ganho PT-BR em holdout abaixo do mínimo")
        if en_cmp["token_delta"] > en_regression_tolerance:
            holdout_gate_reasons.append("regressão de tokens EN em holdout acima da tolerância")
        if not champion_holdout["integrity"]["special_tokens_preserved"]:
            holdout_gate_reasons.append("tokens especiais não preservados em holdout")
        if pt_cmp["roundtrip_exact_ratio_delta"] < 0 or en_cmp["roundtrip_exact_ratio_delta"] < 0:
            holdout_gate_reasons.append("roundtrip piorou em holdout")
        if pt_cmp["roundtrip_regressions"] or en_cmp["roundtrip_regressions"]:
            holdout_gate_reasons.append("documento individual perdeu roundtrip exato em holdout")
        if pt_cmp["special_id_sequence_mismatches"] or en_cmp["special_id_sequence_mismatches"]:
            holdout_gate_reasons.append("sequência de IDs especiais mudou em documento de holdout")
        champion_pass = not holdout_gate_reasons

    candidate_tokens: list[str] = []
    candidate_extended: ExtendedTokenizerAdapter | None = None
    if overall_winner is not None and champion_pass:
        candidate_tokens = selections[overall_winner["strategy"]]["tokens"][: overall_winner["budget"]]
        candidate_extended = ExtendedTokenizerAdapter(base_tokenizer, candidate_tokens)

    probes = [
        "Acentuação: avó, coração, ação, músico, péssimo, não.",
        "Unicode: emoji 😀, matemática ∑, combinação e\u0301, CRASP «» —.",
        "Código: def solve(x):\n    return x if x >= 0 else None\n",
    ]
    probe_rows: list[dict[str, Any]] = []
    probe_regressions: list[dict[str, Any]] = []
    protected_special_ids = set(base_tokenizer.special_tokens.values()).union(config_control_token_ids)
    for probe_index, probe in enumerate(probes):
        row: dict[str, Any] = {"probe": probe}
        for name, tok in (("baseline", base_tokenizer), ("candidate", candidate_extended)):
            if tok is None:
                row[name] = None
                continue
            try:
                ids = tok.encode(probe)
                row[name] = {
                    "tokens": len(ids),
                    "roundtrip_exact": tok.decode(ids) == probe,
                    "special_id_sequence": [token_id for token_id in ids if token_id in protected_special_ids],
                }
            except Exception as exc:
                row[name] = {"error": f"{type(exc).__name__}: {exc}"}
        baseline_probe = row["baseline"]
        candidate_probe = row["candidate"]
        regression_reasons: list[str] = []
        if isinstance(candidate_probe, dict) and candidate_probe is not None:
            if "error" in candidate_probe:
                regression_reasons.append("candidate_probe_error")
            elif isinstance(baseline_probe, dict) and "error" not in baseline_probe:
                if baseline_probe.get("roundtrip_exact") is True and candidate_probe.get("roundtrip_exact") is not True:
                    regression_reasons.append("roundtrip_exact_lost")
                if int(candidate_probe.get("tokens") or 0) > int(baseline_probe.get("tokens") or 0):
                    regression_reasons.append("token_count_increased")
                if candidate_probe.get("special_id_sequence") != baseline_probe.get("special_id_sequence"):
                    regression_reasons.append("special_id_sequence_changed")
        row["regression_vs_baseline"] = bool(regression_reasons)
        if regression_reasons:
            probe_regressions.append({"probe_index": probe_index, "reasons": regression_reasons})
        probe_rows.append(row)

    embedding_plan = (
        embedding_extension_plan(base_tokenizer, candidate_extended, model_config=model_config)
        if candidate_extended is not None
        else None
    )
    embedding_incompatible = bool(
        embedding_plan
        and embedding_plan["model_compatibility"].get("compatible") is False
    )
    recommendation_blockers: list[str] = []
    if candidate_extended is None:
        recommendation_blockers.extend(holdout_gate_reasons)
    if using_synthetic_reference_control:
        recommendation_blockers.append("controle sintético byte-BPE não autoriza recomendação de candidato")
    if probe_regressions:
        recommendation_blockers.append("probe Unicode/acentos/código regrediu contra o controle")
    if embedding_incompatible:
        recommendation_blockers.append("embeddings/saída incompatíveis com config.json local")

    candidate_for_validation = candidate_extended is not None and not recommendation_blockers
    action = "candidate_for_post_training_validation" if candidate_for_validation else "keep_base_conservative"
    recommended_tokens = candidate_tokens if candidate_for_validation else []
    recommended_extended = candidate_extended if candidate_for_validation else None
    return {
        "schema_version": SCHEMA_VERSION,
        "model_or_training_executed": False,
        "semantic_comprehension_claim": False,
        "baseline_control": {
            "kind": baseline_kind,
            "vocab_size": base_tokenizer.vocab_size,
            "next_token_id": base_tokenizer.next_token_id,
            "special_tokens": dict(base_tokenizer.special_tokens),
            "unchanged": True,
            "synthetic_reference": using_synthetic_reference_control,
            "candidate_recommendation_allowed": not using_synthetic_reference_control,
        },
        "cross_language_exact_overlap": {
            "shared_documents": len(shared_documents),
            "assigned_to_discovery": {"ptbr": pt_shared_in_discovery, "en": en_shared_in_discovery},
        },
        "splits": {
            "ptbr": {
                **split_report(pt_split),
                "input_documents": len(ptbr_documents),
                "unique_documents": sum(len(pt_split[name]) for name in ("discovery", "validation", "holdout")),
                "exact_duplicates_removed": len(ptbr_documents)
                - sum(len(pt_split[name]) for name in ("discovery", "validation", "holdout")),
            },
            "en": {
                **split_report(en_split),
                "input_documents": len(en_documents),
                "unique_documents": sum(len(en_split[name]) for name in ("discovery", "validation", "holdout")),
                "exact_duplicates_removed": len(en_documents)
                - sum(len(en_split[name]) for name in ("discovery", "validation", "holdout")),
            },
        },
        "candidate_generation": {
            "source": "ptbr_discovery_only",
            "max_discovery_chars": max_discovery_chars,
            "discovery_characters_used": sum(len(x) for x in discovery_pt_for_candidates),
            "generated": len(candidates),
            "top_candidates": [candidate_to_dict(c) for c in candidates[:30]],
            "min_frequency": candidate_min_frequency,
            "max_candidates": max_candidates,
        },
        "selection": {
            "validation_characters": {"ptbr": sum(len(x) for x in validation_pt), "en": sum(len(x) for x in validation_en)},
            "greedy_validation_characters": {"ptbr": sum(len(x) for x in greedy_selection_pt), "en": sum(len(x) for x in greedy_selection_en)},
            "max_selection_chars": max_selection_chars,
            "strategies": {
                name: {
                    "tokens": sel["tokens"],
                    "selected_count": len(sel["tokens"]),
                    "steps": sel["steps"],
                    "evaluations": sel["evaluations"],
                }
                for name, sel in selections.items()
            },
        },
        "validation": {
            "entries": validation_entries,
            "strategy_best": strategy_best,
            "winner": overall_winner,
            "constraints": {
                "en_regression_tolerance_tokens": en_regression_tolerance,
                "min_ptbr_improvement_ratio": min_ptbr_improvement_ratio,
                "roundtrip_must_not_regress": True,
                "special_tokens_must_be_preserved": True,
                "special_id_sequences_must_be_preserved": True,
                "config_control_token_ids_protected": config_control_token_ids,
            },
        },
        "holdout": {
            "baseline_metrics": holdout_baseline_metrics,
            "entries": holdout_entries,
            "champion_gate_pass": champion_pass,
            "champion_gate_reasons": holdout_gate_reasons,
        },
        "recommendation": {
            "action": action,
            "strategy": overall_winner["strategy"] if recommended_extended is not None else None,
            "budget": overall_winner["budget"] if recommended_extended is not None else 0,
            "extension_tokens": recommended_tokens,
            "extension_ids": recommended_extended.extension_id_map if recommended_extended else {},
            "blocked_reasons": recommendation_blockers,
            "probe_regressions": probe_regressions,
            "extension_adoption_authorized": False,
            "post_training_validation_required": True,
            "rationale": (
                "candidato append-only apenas para validação em pós-treino; economia isolada não autoriza adoção"
                if recommended_extended is not None
                else "manter base inalterada: não há candidato liberado sob as restrições bilíngues e estruturais"
            ),
        },
        "embedding_extension_plan": embedding_plan,
        "roundtrip_probes": probe_rows,
        "limits": [
            "sem execução de modelo, GPU, downloads, servidor ou benchmark real",
            "economia de tokens não implica melhor compreensão; compreensão exige avaliação pareada de respostas",
            "o wrapper leftmost-longest é um protocolo de planejamento; valide no tokenizer de produção antes do treino",
            "splits pequenos são pilotos e têm alta variância",
        ],
    }


def load_utf8_documents(paths: Sequence[str | Path], *, split_mode: str = "lines") -> list[str]:
    """Carrega corpus UTF-8 local como linhas não vazias ou documentos inteiros."""
    if split_mode not in {"lines", "documents"}:
        raise ValueError("split_mode deve ser 'lines' ou 'documents'.")
    docs: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            text = path.read_bytes().decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Arquivo não é UTF-8 válido: {path}: {exc}") from exc
        if split_mode == "documents":
            if text.strip():
                docs.append(text)
        else:
            docs.extend(line for line in text.splitlines() if line.strip())
    return docs


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL {path}:{lineno} não é objeto.")
            rows.append(obj)
    return rows
