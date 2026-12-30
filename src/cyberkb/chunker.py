"""Tokenizer-based parent-child chunking.

Chunks are continuous slices of the cleaned source text selected from real
tokenizer offsets. Boundaries prefer paragraphs, then diff hunks, then
newlines, then sentence ends, with a hard cut as the last resort. Chunks
overlap by a small fraction of the previous chunk's tokens; overlap comes from
re-slicing the original text, never from decoding and re-normalizing tokens.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from .clean import clean_text
from .models import AUTHORITY_WEIGHTS, ChunkDraft, RawRecord, SourceSpec

_DEFAULT_TOKENIZER_REPO = "BAAI/bge-m3"
_TITLE_LIMIT = 200
_DIFF_HUNK_PREFIXES = ("@@ ", "diff --git")
_OVERLAP_MIN_RATIO = 0.10
_OVERLAP_MAX_RATIO = 0.15


class TokenizerUnavailable(RuntimeError):
    """Raised when the configured tokenizer cannot be loaded."""


class TokenCounter(Protocol):
    """Tokenizer abstraction returning original-text character offsets."""

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        """Return ordered, non-overlapping ``(start, end)`` offsets into text."""
        ...

    def count(self, text: str) -> int:
        """Return the number of tokens in text (default ``len(encode_offsets)``)."""
        return len(self.encode_offsets(text))


class HfTokenCounter:
    """Tokenizer loaded from a Hugging Face repository (default BAAI/bge-m3)."""

    def __init__(self, repo_id: str = _DEFAULT_TOKENIZER_REPO) -> None:
        self.repo_id = repo_id
        try:
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
        except Exception as exc:  # pragma: no cover - dependency import failure
            raise TokenizerUnavailable(
                f"tokenizer dependencies unavailable for {repo_id!r}: {exc}"
            ) from exc
        try:
            self._tokenizer = Tokenizer.from_pretrained(repo_id)
            tokenizer_path = hf_hub_download(repo_id, "tokenizer.json")
            tokenizer_bytes = Path(tokenizer_path).read_bytes()
        except Exception as exc:
            raise TokenizerUnavailable(
                f"failed to load tokenizer {repo_id!r}: {exc}"
            ) from exc
        self.tokenizer_fingerprint = hashlib.sha256(tokenizer_bytes).hexdigest()

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        return [(int(start), int(end)) for start, end in encoding.offsets]

    def count(self, text: str) -> int:
        return len(self.encode_offsets(text))


@dataclass(frozen=True)
class ChunkingConfig:
    tokenizer_repo: str = _DEFAULT_TOKENIZER_REPO
    target_tokens: int = 400
    min_tokens: int = 300
    max_tokens: int = 450
    overlap_ratio: float = 0.12
    min_final_tokens: int = 30

    def validate(self) -> None:
        if not (_OVERLAP_MIN_RATIO <= self.overlap_ratio <= _OVERLAP_MAX_RATIO):
            raise ValueError(
                "overlap_ratio must be within "
                f"[{_OVERLAP_MIN_RATIO}, {_OVERLAP_MAX_RATIO}], "
                f"got {self.overlap_ratio!r}"
            )


@dataclass(frozen=True)
class ChunkStats:
    chunks: list[ChunkDraft]
    tail_dropped_tokens: int = 0
    too_short_tokens: int = 0


def _is_paragraph_boundary(text: str, pos: int) -> bool:
    return text.startswith("\n\n", pos)


def _is_diff_hunk_boundary(text: str, pos: int) -> bool:
    newline = text.find("\n", pos)
    if newline == -1:
        return False
    line_start = newline + 1
    line_end = text.find("\n", line_start)
    if line_end == -1:
        line_end = len(text)
    line = text[line_start:line_end]
    return line.startswith(_DIFF_HUNK_PREFIXES)


def _is_newline_boundary(text: str, pos: int) -> bool:
    return text.startswith("\n", pos)


def _is_sentence_boundary(text: str, pos: int) -> bool:
    if pos <= 0 or pos >= len(text):
        return False
    return text[pos - 1] in ".?!" and text[pos].isspace()


_BOUNDARY_LAYERS: tuple[Callable[[str, int], bool], ...] = (
    _is_paragraph_boundary,
    _is_diff_hunk_boundary,
    _is_newline_boundary,
    _is_sentence_boundary,
)


def _select_split(
    text: str,
    offsets: list[tuple[int, int]],
    start: int,
    hard_end: int,
    cfg: ChunkingConfig,
) -> int:
    first_candidate = start + cfg.min_tokens
    if first_candidate > hard_end:
        return hard_end
    target = start + cfg.target_tokens
    for predicate in _BOUNDARY_LAYERS:
        candidates = [
            end
            for end in range(first_candidate, hard_end + 1)
            if predicate(text, offsets[end - 1][1])
        ]
        if candidates:
            return min(candidates, key=lambda end: (abs(end - target), -end))
    return hard_end


def _next_start(start: int, end: int, overlap_ratio: float) -> int:
    length = end - start
    if length <= 0:
        raise RuntimeError(f"invalid chunk bounds: start={start}, end={end}")
    overlap = round(length * overlap_ratio)
    if not (_OVERLAP_MIN_RATIO * length <= overlap <= _OVERLAP_MAX_RATIO * length):
        raise RuntimeError(
            f"overlap {overlap} outside [0.10, 0.15] of chunk length {length}"
        )
    return end - overlap


def _make_draft(
    *,
    record: RawRecord,
    spec: SourceSpec,
    title: str,
    chunk_index: int,
    content: str,
    token_count: int,
) -> ChunkDraft:
    return ChunkDraft(
        parent_id=record.parent_id,
        chunk_index=chunk_index,
        content=content,
        token_count=token_count,
        title=title,
        source_id=record.source_id,
        kind=record.kind,
        authority=AUTHORITY_WEIGHTS[spec.route],
        synthetic=spec.route == "synthetic",
    )


def chunk_record_with_stats(
    record: RawRecord,
    counter: TokenCounter,
    spec: SourceSpec,
    cfg: ChunkingConfig,
) -> ChunkStats:
    """Chunk one record and report dropped-token counts alongside the chunks."""

    cfg.validate()
    text = clean_text(record.text)
    offsets = counter.encode_offsets(text)
    n = len(offsets)

    if n < cfg.min_final_tokens:
        return ChunkStats(chunks=[], too_short_tokens=n)

    title = record.title[:_TITLE_LIMIT]
    chunks: list[ChunkDraft] = []

    def _emit(start: int, end: int) -> int:
        # ``strip()`` can change how the boundary tokens re-tokenize, so the
        # emitted content may count higher than the span of offsets it came
        # from.  Pull the end back to the last token index that fits the cap.
        while True:
            content = text[offsets[start][0] : offsets[end - 1][1]].strip()
            token_count = counter.count(content)
            if token_count <= cfg.max_tokens:
                break
            if end - start <= cfg.min_tokens:
                raise RuntimeError(
                    f"chunk token count {token_count} exceeds max "
                    f"{cfg.max_tokens} even at minimum chunk length"
                )
            end -= 1
        chunks.append(
            _make_draft(
                record=record,
                spec=spec,
                title=title,
                chunk_index=len(chunks),
                content=content,
                token_count=token_count,
            )
        )
        return end

    if n <= cfg.max_tokens:
        effective_end = _emit(0, n)
        return ChunkStats(
            chunks=chunks, tail_dropped_tokens=n - effective_end
        )

    start = 0
    tail_dropped_tokens = 0
    while True:
        hard_end = min(start + cfg.max_tokens, n)
        if hard_end == n:
            final_length = n - start
            if final_length < cfg.min_final_tokens:
                tail_dropped_tokens += final_length
                break
            end = n
        else:
            end = _select_split(text, offsets, start, hard_end, cfg)
            length = end - start
            if not (cfg.min_tokens <= length <= cfg.max_tokens):
                raise RuntimeError(
                    f"non-final chunk length {length} outside "
                    f"[{cfg.min_tokens}, {cfg.max_tokens}]"
                )
        effective_end = _emit(start, end)
        if effective_end < end:
            if hard_end == n:
                tail_dropped_tokens += n - effective_end
                break
            end = effective_end
        if end >= n:
            break
        next_start = _next_start(start, end, cfg.overlap_ratio)
        if next_start <= start:
            raise RuntimeError(
                f"chunk start did not advance: start={start}, end={end}, "
                f"next_start={next_start}"
            )
        start = next_start

    return ChunkStats(
        chunks=chunks,
        tail_dropped_tokens=tail_dropped_tokens,
    )


def chunk_record(
    record: RawRecord,
    counter: TokenCounter,
    spec: SourceSpec,
    cfg: ChunkingConfig,
) -> list[ChunkDraft]:
    return chunk_record_with_stats(record, counter, spec, cfg).chunks
