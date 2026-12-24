"""Protótipo offline e independente de tokenização bilíngue PT-BR/EN.

O módulo não baixa modelos nem datasets.  Ele oferece:
- um protocolo pequeno de encode/decode;
- adaptadores determinísticos em stdlib (bytes, byte-BPE e tokenizer.json BPE local);
- extensão append-only de tokens com medição PT-BR/EN em splits separados;
- um avaliador verificável de respostas para piloto de compreensão de instruções.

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
INSTRUCTION_SCHEMA_VERSION = "tokenizacao_ptbr_instructions.v1"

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


def _bytes_to_unicode() -> dict[int, str]:
    """Mapa byte->char no formato GPT-2/RoBERTa, implementado em stdlib."""
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    extra = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + extra)
            extra += 1
    return dict(zip(bs, (chr(n) for n in cs)))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}


def _parse_hf_merge(raw: Any) -> tuple[str, str]:
    if isinstance(raw, str):
        left, sep, right = raw.partition(" ")
        if not sep:
            raise ValueError(f"Merge HF inválido: {raw!r}")
        return left, right
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return str(raw[0]), str(raw[1])
    if isinstance(raw, dict):
        return str(raw["first"]), str(raw["second"])
    raise ValueError(f"Merge HF em formato não suportado: {raw!r}")


class TokenizerJsonBPEAdapter:
    """Fallback stdlib para `tokenizer.json` BPE byte-level simples.

    É uma aproximação de conveniência para fixtures/offline.  Para métricas de produção,
    prefira `HFTokenizerAdapter` com o pacote `tokenizers`, que executa a pipeline completa.
    """

    def __init__(self, tokenizer_obj: Mapping[str, Any], *, source: str = "tokenizer.json"):
        model = tokenizer_obj.get("model")
        if not isinstance(model, Mapping) or model.get("type") != "BPE":
            raise ValueError("Fallback stdlib suporta apenas tokenizer.json com model.type='BPE'.")
        vocab_raw = model.get("vocab")
        if not isinstance(vocab_raw, Mapping):
            raise ValueError("tokenizer.json BPE sem model.vocab.")
        self._vocab = {str(k): int(v) for k, v in vocab_raw.items()}
        self._id_to_token = {v: k for k, v in self._vocab.items()}
        self._merge_ranks: dict[tuple[str, str], int] = {}
        for rank, raw_merge in enumerate(model.get("merges", [])):
            self._merge_ranks[_parse_hf_merge(raw_merge)] = rank
        self.source = source

        added: dict[str, int] = {}
        for raw in tokenizer_obj.get("added_tokens", []) or []:
            if isinstance(raw, Mapping) and raw.get("content") is not None and raw.get("id") is not None:
                added[str(raw["content"])] = int(raw["id"])
        self._special_tokens = _validate_special_tokens(added)
        unk = model.get("unk_token")
        self._unk_token_id = self._vocab.get(str(unk)) if unk is not None else None

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def next_token_id(self) -> int:
        ids = set(self._vocab.values()).union(self._special_tokens.values())
        return max(ids) + 1 if ids else 0

    @property
    def special_tokens(self) -> Mapping[str, int]:
        return dict(self._special_tokens)

    @property
    def unk_token_id(self) -> int | None:
        return self._unk_token_id

    def _encode_chunk(self, chunk: str) -> list[int]:
        symbols = [_BYTE_ENCODER[b] for b in chunk.encode("utf-8")]
        while len(symbols) > 1:
            best: tuple[int, tuple[str, str]] | None = None
            for idx in range(len(symbols) - 1):
                pair = (symbols[idx], symbols[idx + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, pair)
            if best is None:
                break
            pair = best[1]
            merged_symbol = pair[0] + pair[1]
            merged: list[str] = []
            idx = 0
            while idx < len(symbols):
                if idx + 1 < len(symbols) and (symbols[idx], symbols[idx + 1]) == pair:
                    merged.append(merged_symbol)
                    idx += 2
                else:
                    merged.append(symbols[idx])
                    idx += 1
            symbols = merged
        ids: list[int] = []
        for symbol in symbols:
            token_id = self._vocab.get(symbol, self._unk_token_id)
            if token_id is None:
                raise ValueError(f"Símbolo BPE ausente no vocabulário e sem unk: {symbol!r}")
            ids.append(token_id)
        return ids

    def encode(self, text: str) -> list[int]:
        return _encode_with_literal_tokens(text, self._special_tokens, self._encode_chunk)

    def decode(self, ids: Sequence[int]) -> str:
        inverse_added = {v: k for k, v in self._special_tokens.items()}
        encoded_parts: list[str] = []
        parts: list[str] = []

        def flush() -> None:
            if encoded_parts:
                joined = "".join(encoded_parts)
                raw = bytes(_BYTE_DECODER[ch] for ch in joined)
                parts.append(raw.decode("utf-8", errors="strict"))
                encoded_parts.clear()

        for raw_id in ids:
            token_id = int(raw_id)
            if token_id in inverse_added:
                flush()
                parts.append(inverse_added[token_id])
                continue
            token = self._id_to_token.get(token_id)
            if token is None:
                raise ValueError(f"ID fora do vocabulário tokenizer.json: {token_id}")
            if all(ch in _BYTE_DECODER for ch in token):
                encoded_parts.append(token)
            else:
                # Alguns vocabulários mantêm literais como <unk> fora do alfabeto byte-level.
                flush()
                parts.append(token)
        flush()
        return "".join(parts)


class HFTokenizerAdapter:
    """Adapter para tokenizador Hugging Face local, sem download.

    Aceita objetos `tokenizers.Tokenizer` ou `PreTrainedTokenizerFast` já carregados.
    Use `from_file` para um `tokenizer.json` local.  Se o pacote `tokenizers` não estiver
    instalado, `from_file(..., allow_stdlib_fallback=True)` usa o fallback BPE simples.
    """

    def __init__(self, tokenizer_obj: Any, *, source: str, special_tokens: Mapping[str, int] | None = None):
        self._tokenizer = tokenizer_obj
        self.source = source
        vocab = tokenizer_obj.get_vocab() if hasattr(tokenizer_obj, "get_vocab") else {}
        self._vocab = {str(k): int(v) for k, v in dict(vocab).items()}
        specials = dict(special_tokens or {})
        if not specials and hasattr(tokenizer_obj, "get_added_vocab"):
            try:
                specials = {str(k): int(v) for k, v in tokenizer_obj.get_added_vocab().items()}
            except Exception:
                specials = {}
        self._special_tokens = _validate_special_tokens(specials)

    @classmethod
    def from_file(cls, path: str | Path, *, allow_stdlib_fallback: bool = True) -> "HFTokenizerAdapter | TokenizerJsonBPEAdapter":
        local = Path(path)
        if not local.is_file():
            raise ValueError(f"tokenizer.json local não encontrado: {local}")
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
        except ImportError:
            if not allow_stdlib_fallback:
                raise ValueError("Pacote opcional 'tokenizers' ausente; instale localmente ou use fallback stdlib.")
            obj = json.loads(local.read_text(encoding="utf-8"))
            return TokenizerJsonBPEAdapter(obj, source=str(local))
        tokenizer = Tokenizer.from_file(str(local))
        obj = json.loads(local.read_text(encoding="utf-8"))
        specials = {
            str(raw["content"]): int(raw["id"])
            for raw in obj.get("added_tokens", []) or []
            if isinstance(raw, Mapping) and raw.get("content") is not None and raw.get("id") is not None
        }
        return cls(tokenizer, source=str(local), special_tokens=specials)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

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


class ExtendedTokenizerAdapter:
    """Wrapper append-only que preserva IDs antigos e adiciona literais ao final.

    A varredura é determinística leftmost-longest.  Tokens especiais da base têm
    precedência sobre extensões; uma extensão nunca pode colidir com eles.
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
            if token in base_special_contents:
                raise ValueError(f"Extensão colide com token especial da base: {token!r}")
            if any(special and (special in token or token in special) for special in base_special_contents):
                raise ValueError(f"Extensão sobrepõe token especial da base: {token!r}")
        self.start_id = int(start_id if start_id is not None else base.next_token_id)
        if self.start_id < base.next_token_id:
            raise ValueError(
                f"start_id={self.start_id} colidiria com a base (next_token_id={base.next_token_id})."
            )
        self.extension_id_map = {token: self.start_id + idx for idx, token in enumerate(self.extension_tokens)}
        self._id_to_extension = {v: k for k, v in self.extension_id_map.items()}
        self._literals = dict(base_specials)
        self._literals.update(self.extension_id_map)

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
            decoded = tokenizer.decode(ids)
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
    return {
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
    return not any(special and (special in token or token in special) for special in special_strings)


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
            for literal in list(base.special_tokens) + candidate_texts:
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
            active_literals = list(self.base.special_tokens) + [token for token in selected if token in occurrences]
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
    except (TypeError, ValueError):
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


def _metric_pair_report(
    base: TokenizerAdapterProtocol,
    variant: TokenizerAdapterProtocol,
    ptbr_texts: Sequence[str],
    en_texts: Sequence[str],
) -> dict[str, Any]:
    pt_base = evaluate_corpus(base, ptbr_texts)
    pt_variant = evaluate_corpus(variant, ptbr_texts)
    en_base = evaluate_corpus(base, en_texts)
    en_variant = evaluate_corpus(variant, en_texts)
    return {
        "ptbr": {"baseline": pt_base, "variant": pt_variant, "comparison": compare_metric_tokens(pt_base, pt_variant)},
        "en": {"baseline": en_base, "variant": en_variant, "comparison": compare_metric_tokens(en_base, en_variant)},
    }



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

    pt_split = deterministic_split(ptbr_documents, seed=seed + ":pt-BR")
    en_split = deterministic_split(en_documents, seed=seed + ":en")
    if not pt_split["discovery"] or not en_split["discovery"]:
        raise ValueError("Corpora PT-BR e EN precisam ter documentos após deduplicação.")
    for language, split in (("pt-BR", pt_split), ("en", en_split)):
        if not split["validation"] or not split["holdout"]:
            raise ValueError(
                f"Corpus {language} precisa de ao menos 3 documentos únicos para discovery/validation/holdout."
            )

    if base_tokenizer is None:
        combined_discovery = list(pt_split["discovery"]) + list(en_split["discovery"])
        base_tokenizer = train_byte_bpe_tokenizer(
            combined_discovery,
            target_vocab_size=reference_vocab_size,
            max_train_chars=(
                max_discovery_chars if max_discovery_chars is not None else sum(len(text) for text in combined_discovery)
            ),
            special_token_strings=reference_special_tokens,
        )
        baseline_kind = "stdlib_byte_bpe_reference_discovery_only"
    else:
        baseline_kind = "external_local_adapter"

    discovery_pt_for_candidates = cap_documents_by_chars(pt_split["discovery"], max_discovery_chars)
    candidates = generate_ptbr_candidates(
        discovery_pt_for_candidates,
        base_tokenizer,
        min_frequency=candidate_min_frequency,
        max_candidates=max_candidates,
        max_token_bytes=max_token_bytes,
    )
    max_budget = max(clean_budgets)
    selection_pt = cap_documents_by_chars(pt_split["validation"], max_selection_chars)
    selection_en = cap_documents_by_chars(en_split["validation"], max_selection_chars)
    selections = {
        strategy: select_extension_sequence(
            base_tokenizer,
            candidates,
            selection_pt,
            selection_en,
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
            metrics = _metric_pair_report(base_tokenizer, extended, selection_pt, selection_en)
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
        metrics = _metric_pair_report(base_tokenizer, extended, pt_split["holdout"], en_split["holdout"])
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
        champion_pass = not holdout_gate_reasons

    recommended_tokens: list[str] = []
    recommended_extended: ExtendedTokenizerAdapter | None = None
    if overall_winner is not None and champion_pass:
        recommended_tokens = selections[overall_winner["strategy"]]["tokens"][: overall_winner["budget"]]
        recommended_extended = ExtendedTokenizerAdapter(base_tokenizer, recommended_tokens)

    probes = [
        "Acentuação: avó, coração, ação, músico, péssimo, não.",
        "Unicode: emoji 😀, matemática ∑, combinação e\u0301, CRASP «» —.",
        "Código: def solve(x):\n    return x if x >= 0 else None\n",
    ]
    probe_rows: list[dict[str, Any]] = []
    for probe in probes:
        row: dict[str, Any] = {"probe": probe}
        for name, tok in (("baseline", base_tokenizer), ("recommended", recommended_extended)):
            if tok is None:
                row[name] = None
                continue
            try:
                row[name] = {
                    "tokens": len(tok.encode(probe)),
                    "roundtrip_exact": tok.decode(tok.encode(probe)) == probe,
                }
            except Exception as exc:
                row[name] = {"error": f"{type(exc).__name__}: {exc}"}
        probe_rows.append(row)

    action = "extend_append_only" if recommended_extended is not None else "keep_base_conservative"
    embedding_plan = (
        embedding_extension_plan(base_tokenizer, recommended_extended, model_config=model_config)
        if recommended_extended is not None
        else None
    )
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
            "validation_characters": {"ptbr": sum(len(x) for x in selection_pt), "en": sum(len(x) for x in selection_en)},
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
            "strategy": overall_winner["strategy"] if overall_winner and champion_pass else None,
            "budget": overall_winner["budget"] if overall_winner and champion_pass else 0,
            "extension_tokens": recommended_tokens,
            "extension_ids": recommended_extended.extension_id_map if recommended_extended else {},
            "rationale": (
                "adotar extensão append-only somente porque passou validação e gate confirmatório de holdout"
                if recommended_extended is not None
                else "manter base inalterada: não há evidência suficiente sob as restrições bilíngues"
            ),
        },
        "embedding_extension_plan": embedding_plan,
        "roundtrip_probes": probe_rows,
        "limits": [
            "sem execução de modelo, GPU, downloads, servidor ou benchmark real",
            "economia de tokens não implica melhor compreensão; compreensão exige avaliação pareada de respostas",
            "o wrapper leftmost-longest é um protocolo de planejamento; valide no tokenizer de produção antes do treino",
            "fallback tokenizer.json stdlib é aproximação para BPE byte-level simples, não pipeline HF completa",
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
            text = path.read_text(encoding="utf-8", errors="strict")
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


def _match_value(text: str, value: str, case_sensitive: bool) -> bool:
    if case_sensitive:
        return value in text
    return value.casefold() in text.casefold()


def score_instruction_check(response: str, check: Mapping[str, Any]) -> dict[str, Any]:
    """Aplica uma verificação determinística e auditável a uma resposta."""
    check_type = str(check.get("type") or "")
    case_sensitive = bool(check.get("case_sensitive", True))
    passed = False
    detail: dict[str, Any] = {"type": check_type}

    if check_type == "contains_all":
        values = [str(v) for v in check.get("values", [])]
        missing = [v for v in values if not _match_value(response, v, case_sensitive)]
        passed = not missing and bool(values)
        detail.update({"missing": missing, "values": values})
    elif check_type == "contains_any":
        values = [str(v) for v in check.get("values", [])]
        matches = [v for v in values if _match_value(response, v, case_sensitive)]
        passed = bool(matches)
        detail.update({"matches": matches, "values": values})
    elif check_type == "not_contains":
        values = [str(v) for v in check.get("values", [])]
        present = [v for v in values if _match_value(response, v, case_sensitive)]
        passed = not present
        detail.update({"present": present, "values": values})
    elif check_type == "regex":
        pattern = str(check.get("pattern") or "")
        flags = 0 if case_sensitive else re.IGNORECASE
        found = re.findall(pattern, response, flags=flags)
        min_count = int(check.get("min_count", 1))
        max_count = check.get("max_count")
        passed = len(found) >= min_count and (max_count is None or len(found) <= int(max_count))
        detail.update({"pattern": pattern, "count": len(found), "min_count": min_count, "max_count": max_count})
    elif check_type == "line_count":
        lines = response.splitlines()
        exact = check.get("exact")
        minimum = check.get("min")
        maximum = check.get("max")
        passed = True
        if exact is not None:
            passed = len(lines) == int(exact)
        if minimum is not None:
            passed = passed and len(lines) >= int(minimum)
        if maximum is not None:
            passed = passed and len(lines) <= int(maximum)
        detail.update({"count": len(lines), "exact": exact, "min": minimum, "max": maximum})
    elif check_type == "starts_with":
        value = str(check.get("value") or "")
        lhs = response if case_sensitive else response.casefold()
        rhs = value if case_sensitive else value.casefold()
        passed = lhs.startswith(rhs)
        detail.update({"value": value})
    elif check_type == "ends_with":
        value = str(check.get("value") or "")
        lhs = response if case_sensitive else response.casefold()
        rhs = value if case_sensitive else value.casefold()
        passed = lhs.endswith(rhs)
        detail.update({"value": value})
    elif check_type == "char_count":
        minimum = check.get("min")
        maximum = check.get("max")
        passed = True
        if minimum is not None:
            passed = len(response) >= int(minimum)
        if maximum is not None:
            passed = passed and len(response) <= int(maximum)
        detail.update({"count": len(response), "min": minimum, "max": maximum})
    elif check_type == "json_keys":
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError:
            parsed = None
        required = sorted(str(v) for v in check.get("required", []))
        exact = bool(check.get("exact", False))
        keys = sorted(parsed) if isinstance(parsed, dict) else []
        passed = isinstance(parsed, dict) and all(k in keys for k in required)
        if exact:
            passed = passed and keys == required
        detail.update({"keys": keys, "required": required, "exact": exact})
    else:
        detail["error"] = "tipo de verificação não suportado"

    return {
        "name": str(check.get("name") or check_type),
        "type": check_type,
        "passed": bool(passed),
        "detail": detail,
    }


def validate_instruction_tasks(tasks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    required = {"task_id", "language", "pair_id", "instruction", "checks"}
    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(tasks):
        missing = required.difference(raw)
        if missing:
            raise ValueError(f"Tarefa {idx} sem campos obrigatórios: {sorted(missing)}")
        task_id = str(raw["task_id"])
        if task_id in seen:
            raise ValueError(f"task_id duplicado: {task_id}")
        seen.add(task_id)
        language = str(raw["language"])
        if language not in {"pt-BR", "en"}:
            raise ValueError(f"language deve ser 'pt-BR' ou 'en': {task_id}")
        checks = raw["checks"]
        if not isinstance(checks, list) or not checks:
            raise ValueError(f"Tarefa sem checks: {task_id}")
        validated.append(dict(raw))
    return validated


def score_instruction_response_task(task: Mapping[str, Any], response: str) -> dict[str, Any]:
    checks = [score_instruction_check(response, check) for check in task["checks"]]
    return {
        "passed": all(row["passed"] for row in checks),
        "checks": checks,
        "passed_checks": sum(1 for row in checks if row["passed"]),
        "total_checks": len(checks),
    }


def evaluate_instruction_response_file(
    tasks: Sequence[Mapping[str, Any]],
    responses: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Pontua piloto pareado control/variant a partir de respostas já gravadas em arquivo.

    Nenhum modelo é executado.  A acurácia é binária por tarefa: todos os checks passam.
    """
    validated_tasks = validate_instruction_tasks(tasks)
    response_map: dict[tuple[str, str], str] = {}
    synthetic_rows = 0
    for idx, row in enumerate(responses):
        for key in ("task_id", "arm", "response"):
            if key not in row:
                raise ValueError(f"Resposta {idx} sem campo obrigatório {key!r}.")
        arm = str(row["arm"])
        if arm not in {"control", "variant"}:
            raise ValueError(f"arm deve ser control/variant na resposta {idx}.")
        key = (str(row["task_id"]), arm)
        if key in response_map:
            raise ValueError(f"Resposta duplicada para {key}.")
        response_map[key] = str(row["response"])
        synthetic_rows += 1 if row.get("synthetic") is True else 0

    per_task: list[dict[str, Any]] = []
    regressions: list[str] = []
    improvements: list[str] = []
    language_stats: dict[str, dict[str, dict[str, int]]] = {
        lang: {arm: {"passed": 0, "total": 0} for arm in ("control", "variant")} for lang in ("pt-BR", "en")
    }

    for task in validated_tasks:
        task_id = str(task["task_id"])
        missing = [arm for arm in ("control", "variant") if (task_id, arm) not in response_map]
        if missing:
            raise ValueError(f"Tarefa {task_id} sem resposta pareada em {missing}.")
        row: dict[str, Any] = {
            "task_id": task_id,
            "language": task["language"],
            "pair_id": task["pair_id"],
            "instruction": task["instruction"],
        }
        for arm in ("control", "variant"):
            response_text = response_map[(task_id, arm)]
            scored = score_instruction_response_task(task, response_text)
            row[arm] = {
                "response_sha256": hashlib.sha256(response_text.encode("utf-8")).hexdigest(),
                "response_characters": len(response_text),
                **scored,
            }
            language_stats[str(task["language"])][arm]["passed"] += int(scored["passed"])
            language_stats[str(task["language"])][arm]["total"] += 1
        if row["control"]["passed"] and not row["variant"]["passed"]:
            regressions.append(task_id)
        if not row["control"]["passed"] and row["variant"]["passed"]:
            improvements.append(task_id)
        row["regression_vs_control"] = bool(row["control"]["passed"] and not row["variant"]["passed"])
        row["improvement_vs_control"] = bool(not row["control"]["passed"] and row["variant"]["passed"])
        per_task.append(row)

    language_report: dict[str, Any] = {}
    for language, arms in language_stats.items():
        language_report[language] = {}
        for arm, stats in arms.items():
            total = stats["total"]
            language_report[language][arm] = {
                "passed": stats["passed"],
                "total": total,
                "accuracy": round(stats["passed"] / total, 6) if total else None,
            }

    return {
        "schema_version": INSTRUCTION_SCHEMA_VERSION,
        "pilot": True,
        "model_execution": False,
        "synthetic_response_rows": synthetic_rows,
        "semantic_evidence_warning": (
            "amostra pequena; se as respostas forem sintéticas, o resultado valida apenas o scorer, não um modelo"
        ),
        "tasks_total": len(validated_tasks),
        "languages": language_report,
        "regressions_vs_control": regressions,
        "improvements_vs_control": improvements,
        "per_task": per_task,
    }
