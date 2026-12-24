"""Formato canônico de ``completion`` do Dory2.0 e validação anti-vazamento de tags."""

from __future__ import annotations

import re

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

# Tokens especiais de chat/geração (ex.: <|im_start|>, <|im_end|>, <|endoftext|>)
# nunca devem vazar para reasoning, content ou completion serializada.
SPECIAL_TOKEN_RE = re.compile(r"<\|[^<>\r\n]*\|>")


class CompletionFormatError(ValueError):
    """Completion fora do template canônico ou com tags/tokens residuais."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _find_leaked_special(text: str) -> str | None:
    match = SPECIAL_TOKEN_RE.search(text)
    return match.group(0) if match else None


def validate_completion_parts(reasoning: str | None, content: str) -> None:
    """Rejeita tags ``think`` residuais e tokens especiais antes de formatar."""
    if reasoning is not None and not isinstance(reasoning, str):
        raise CompletionFormatError("malformed_tags", "reasoning deve ser string ou null")
    if not isinstance(content, str):
        raise CompletionFormatError("malformed_tags", "content deve ser string")

    for label, text in (("reasoning", reasoning or ""), ("content", content)):
        if THINK_OPEN in text or THINK_CLOSE in text:
            raise CompletionFormatError(
                "malformed_tags", f"{label} contém tag <think>/</think> residual ou desbalanceada"
            )
        leaked = _find_leaked_special(text)
        if leaked is not None:
            raise CompletionFormatError(
                "special_token_leak", f"{label} contém token especial vazado {leaked!r}"
            )


def canonical_completion_parts(reasoning: str | None, content: str) -> tuple[str, str]:
    """Normaliza somente a distinção think/nothink, preservando o texto das partes."""
    r = reasoning or ""
    if not r.strip():
        r = ""
    return r, content or ""


def format_dory2_completion(reasoning: str | None, content: str) -> str:
    """Formata completion conforme ``chat_template.jinja`` oficial do Dory2.0.

    Com raciocínio: ``"<think>\n" + reasoning + "</think>" + content``.
    Sem raciocínio: ``"<think></think>" + content``.
    """
    validate_completion_parts(reasoning, content)
    r, c = canonical_completion_parts(reasoning, content)
    if r:
        return f"{THINK_OPEN}\n{r}{THINK_CLOSE}{c}"
    return f"{THINK_OPEN}{THINK_CLOSE}{c}"


def parse_dory2_completion(completion: str) -> tuple[str, str]:
    """Faz parse estrito de uma completion canônica e retorna ``(reasoning, content)``.

    O parse é canonicalizante: formatar o par retornado deve reproduzir exatamente
    a string de entrada. Formas como ``<think>texto</think>`` sem a quebra após
    a abertura, ``<think>\n</think>`` para raciocínio vazio, tags desbalanceadas,
    tags residuais no corpo e tokens especiais vazados são rejeitadas.
    """
    if not isinstance(completion, str) or not completion:
        raise CompletionFormatError("malformed_tags", "completion deve ser string não vazia")
    leaked = _find_leaked_special(completion)
    if leaked is not None:
        raise CompletionFormatError(
            "special_token_leak", f"completion contém token especial vazado {leaked!r}"
        )

    empty_prefix = f"{THINK_OPEN}{THINK_CLOSE}"
    think_prefix = f"{THINK_OPEN}\n"
    if completion.startswith(empty_prefix):
        reasoning = ""
        content = completion[len(empty_prefix) :]
    elif completion.startswith(think_prefix):
        close_at = completion.find(THINK_CLOSE, len(think_prefix))
        if close_at < 0:
            raise CompletionFormatError("malformed_tags", "completion possui <think> sem </think>")
        reasoning = completion[len(think_prefix) : close_at]
        content = completion[close_at + len(THINK_CLOSE) :]
        if not reasoning.strip():
            raise CompletionFormatError(
                "malformed_tags", "raciocínio vazio deve usar a forma canônica <think></think>"
            )
    else:
        raise CompletionFormatError("malformed_tags", "completion não inicia com o bloco <think> canônico")

    validate_completion_parts(reasoning, content)
    if format_dory2_completion(reasoning, content) != completion:
        raise CompletionFormatError("malformed_tags", "completion não está na forma canônica do Dory2.0")
    return reasoning, content


def validate_dory2_completion(
    completion: str,
    *,
    reasoning: str | None = None,
    content: str | None = None,
) -> tuple[str, str]:
    """Valida completion e, quando fornecidos, exige correspondência exata com as partes."""
    parsed_reasoning, parsed_content = parse_dory2_completion(completion)
    if reasoning is not None and parsed_reasoning != canonical_completion_parts(reasoning, "")[0]:
        raise CompletionFormatError("malformed_tags", "completion diverge de reasoning")
    if content is not None and parsed_content != canonical_completion_parts(None, content)[1]:
        raise CompletionFormatError("malformed_tags", "completion diverge de content")
    return parsed_reasoning, parsed_content


def completion_parts_rejection(reasoning: str | None, content: str) -> str | None:
    """Retorna motivo estável de rejeição (ou ``None``) sem lançar exceção."""
    try:
        validate_completion_parts(reasoning, content)
    except CompletionFormatError as exc:
        return exc.reason
    return None
