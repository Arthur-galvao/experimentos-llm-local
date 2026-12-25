"""Utilidades pequenas para separar raciocínio `<think>` da resposta final."""

from __future__ import annotations

import re

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_FENCE_OPEN_RE = re.compile(r"^\s*```([a-zA-Z0-9_+-]*)\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s*```\s*$")


def _positions_outside_fenced_code(text: str, needle: str) -> list[int]:
    """Encontra posições de ``needle`` fora de blocos cercados Markdown.

    A análise de cercas é deliberadamente simples e linha-a-linha, igual ao
    extrator de código do sandbox. É uma proteção de melhor esforço para não
    tratar ``</think>`` dentro de código final cercado como delimitador real.
    """
    positions: list[int] = []
    in_fence = False
    offset = 0
    inline_open_re = re.compile(r"```[a-zA-Z0-9_+-]*\s*$")
    for line in text.splitlines(keepends=True):
        line_body = line.rstrip("\r\n")
        opens_fence = False
        open_at: int | None = None
        closes_fence = in_fence is True and _FENCE_CLOSE_RE.match(line_body) is not None

        if not in_fence:
            if _FENCE_OPEN_RE.match(line_body) is not None:
                opens_fence = True
                open_at = 0
            else:
                inline_open = inline_open_re.search(line_body)
                if inline_open:
                    close_before_open = line_body.rfind(needle, 0, inline_open.start())
                    if close_before_open >= 0:
                        between = line_body[close_before_open + len(needle) : inline_open.start()]
                        prefix = line_body[:close_before_open]
                        if not between.strip() and not prefix.rstrip().endswith("```"):
                            # Aceitar `</think>```python` na mesma linha sem confundir
                            # as crases finais de uma citação inline ```</think>``` com cerca.
                            opens_fence = True
                            open_at = inline_open.start()

            start = 0
            while True:
                found = line.find(needle, start)
                if found < 0:
                    break
                if open_at is not None and found + len(needle) > open_at:
                    break
                positions.append(offset + found)
                start = found + len(needle)

        if opens_fence:
            in_fence = True
        elif closes_fence:
            in_fence = False
        offset += len(line)
    return positions


def split_thinking_final(text: str) -> tuple[str, str, bool]:
    """Separa `(final, raciocínio, fechou)` usando o último fechamento real.

    Usar o último ``</think>`` fora de blocos de código reproduz a semântica
    anti-vazamento do LCB quando a CoT menciona o próprio delimitador. Se só
    houver abertura, a resposta final é vazia porque o raciocínio foi truncado.
    Sem nenhuma tag, o texto permanece inalterado.
    """
    if not text:
        return "", "", False

    close_positions = _positions_outside_fenced_code(text, _THINK_CLOSE)
    if close_positions:
        close_at = close_positions[-1]
        head = text[:close_at]
        final = text[close_at + len(_THINK_CLOSE) :]
        open_at = head.find(_THINK_OPEN)
        reasoning = head[open_at + len(_THINK_OPEN) :] if open_at >= 0 else head
        return final, reasoning, True

    open_at = text.find(_THINK_OPEN)
    if open_at >= 0:
        return "", text[open_at + len(_THINK_OPEN) :], False
    return text, "", False
