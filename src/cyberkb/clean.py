"""Text cleaning, normalized fingerprints and quarantine gates.

Cleaning runs after adapters and before chunking so every downstream stage sees
normalized text. Quarantine rules return only a rule name; sample objects carry
a short hash of the normalized text and never the original text or a matched
secret value.
"""

from __future__ import annotations

import hashlib
import html
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

_INLINE_WHITESPACE_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        re.IGNORECASE,
    ),
    re.compile(r"disregard\s+(the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?system\s+prompt", re.IGNORECASE),
)

_PEM_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    _PEM_PRIVATE_KEY_RE,
    re.compile(r"sk-[A-Za-z0-9_-]{32,}"),
)

_PLACEHOLDER_TOKENS = ("EXAMPLE", "XXXX", "AAAA")
_SECRET_MIN_LENGTH = 20
_SECRET_MIN_ENTROPY = 3.5
_GARBLED_REPLACEMENT_RATIO = 0.02
_GARBLED_CONTROL_RATIO = 0.01
_ALLOWED_CONTROLS = frozenset("\n\t")
_DIGEST_PREFIX_LENGTH = 12


def clean_text(text: str) -> str:
    """Normalize text for embedding and storage.

    Unescapes literal ``\\n``/``\\t``/``\\r`` sequences, unescapes HTML
    entities, unifies newlines, removes NUL and non-printable control
    characters, collapses inline whitespace, collapses runs of three or more
    newlines to a single blank line, and strips outer whitespace.
    """

    if not text:
        return ""
    value = (
        text.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\r", "\n")
        .replace("\\t", "\t")
    )
    value = html.unescape(value)
    value = (
        value.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
        .replace("\x85", "\n")
    )
    value = "".join(
        char
        for char in value
        if char in _ALLOWED_CONTROLS
        or unicodedata.category(char) not in {"Cc", "Cs"}
    )
    lines = [_INLINE_WHITESPACE_RE.sub(" ", line).strip() for line in value.split("\n")]
    value = "\n".join(lines)
    value = _MULTI_NEWLINE_RE.sub("\n\n", value)
    return value.strip()


def normalized_fingerprint(text: str) -> str:
    """Exact deduplication key: sha256 of whitespace-collapsed lowercase text."""

    normalized = " ".join(text.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _shannon_entropy(value: str) -> float:
    length = len(value)
    if length == 0:
        return 0.0
    counts = Counter(value)
    return -sum(
        (count / length) * math.log2(count / length) for count in counts.values()
    )


def _is_placeholder_secret(matched: str) -> bool:
    upper = matched.upper()
    return any(token in upper for token in _PLACEHOLDER_TOKENS)


def _secret_like(text: str) -> bool:
    for pattern in _SECRET_PATTERNS:
        for match in pattern.finditer(text):
            value = match.group(0)
            if len(value) < _SECRET_MIN_LENGTH:
                continue
            if _is_placeholder_secret(value):
                continue
            # A PEM private-key header is a structural marker (its low-alphabet
            # header text cannot meet the entropy gate); exempt it from entropy
            # while keeping the length and placeholder checks. Other patterns
            # still require the entropy gate.
            if (
                pattern is not _PEM_PRIVATE_KEY_RE
                and _shannon_entropy(value) < _SECRET_MIN_ENTROPY
            ):
                continue
            return True
    return False


def quarantine_reason(text: str) -> str | None:
    """Return the first matching quarantine rule name, or ``None``.

    Rules run in order: ``garbled`` (replacement-character ratio > 2% or
    non-whitespace control-character ratio > 1%), ``secret_like`` (high
    confidence secret patterns passing length/entropy gates, excluding
    EXAMPLE/XXXX/AAAA placeholders; PEM private-key headers are structural
    markers and are exempt from the entropy gate), then ``prompt_injection``
    (case insensitive instruction-override phrases).
    """

    if not text:
        return None
    length = len(text)
    if text.count("\ufffd") / length > _GARBLED_REPLACEMENT_RATIO:
        return "garbled"
    control_count = sum(
        1
        for char in text
        if char not in "\n\r\t" and unicodedata.category(char) == "Cc"
    )
    if control_count / length > _GARBLED_CONTROL_RATIO:
        return "garbled"
    if _secret_like(text):
        return "secret_like"
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            return "prompt_injection"
    return None


@dataclass(frozen=True)
class QuarantineSample:
    """Audit record for a quarantined record; never contains source text."""

    path: str
    record_index: int
    rule: str
    digest: str

    @classmethod
    def from_text(
        cls, *, path: str, record_index: int, rule: str, text: str
    ) -> "QuarantineSample":
        return cls(
            path=path,
            record_index=record_index,
            rule=rule,
            digest=normalized_fingerprint(text)[:_DIGEST_PREFIX_LENGTH],
        )
