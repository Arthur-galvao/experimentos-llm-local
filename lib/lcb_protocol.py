"""Canonical LiveCodeBench official-protocol identifier validation."""

from __future__ import annotations

import re
from typing import Any

LCB_OFFICIAL_PROTOCOL_PREFIX = "lcb_official_all_tests"
LCB_OFFICIAL_PROTOCOL_MIN_VERSION = 2
_LCB_OFFICIAL_PROTOCOL_RE = re.compile(r"^lcb_official_all_tests_v(\d+)$")


def is_official_lcb_protocol_id(value: Any) -> bool:
    """Return True only for a complete canonical `lcb_official_all_tests_v<N>` with N >= 2."""
    if not isinstance(value, str):
        return False
    match = _LCB_OFFICIAL_PROTOCOL_RE.fullmatch(value)
    if match is None:
        return False
    version_text = match.group(1)
    version = int(version_text)
    return str(version) == version_text and version >= LCB_OFFICIAL_PROTOCOL_MIN_VERSION
