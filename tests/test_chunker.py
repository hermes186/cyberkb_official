"""Tests for the tokenizer-based parent-child chunker.

Default tests run without network access using ``FakeTokenCounter`` (whitespace
tokenization with character offsets). The real ``BAAI/bge-m3`` tokenizer test is
gated behind ``KB_LIVE_TOKENIZER=1`` and never prints corpus bodies.
"""

from __future__ import annotations

import os
import re

import pytest

from cyberkb.chunker import (
    ChunkingConfig,
    HfTokenCounter,
    TokenizerUnavailable,
    _next_start,
    chunk_record,
    chunk_record_with_stats,
)
from cyberkb.clean import clean_text
from cyberkb.models import AUTHORITY_WEIGHTS, RawRecord, SourceSpec


class FakeTokenCounter:
    """Whitespace tokenizer returning character offsets into the input text."""

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]

    def count(self, text: str) -> int:
        return len(self.encode_offsets(text))


def make_spec(route: str = "authoritative") -> SourceSpec:
    return SourceSpec(
        source_id="src-1",
        match="fixture",
        scope="file",
        format="markdown",
        kind="writeup",
        route=route,  # type: ignore[arg-type]
    )


def make_record(
    text: str,
    *,
    title: str = "Example title",
    metadata: dict | None = None,
) -> RawRecord:
    return RawRecord(
        parent_id="parent-1",
        source_id="src-1",
        kind="writeup",
        title=title,
        text=text,
        metadata={} if metadata is None else metadata,
    )


def words(count: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{index}" for index in range(count))


def test_chunks_stay_within_token_bounds() -> None:
    counter = FakeTokenCounter()
    cfg = ChunkingConfig()
    text = words(2500, "token")
    raw_record = make_record(text)

    chunks = chunk_record(raw_record, counter, make_spec(), cfg)
    cleaned = clean_text(text)

    assert len(chunks) >= 5
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    for index, chunk in enumerate(chunks):
        assert chunk.content in cleaned
        assert chunk.token_count == counter.count(chunk.content)
        assert chunk.token_count <= cfg.max_tokens
        if index < len(chunks) - 1:
            assert cfg.min_tokens <= chunk.token_count <= cfg.max_tokens
        else:
            assert cfg.min_final_tokens <= chunk.token_count <= cfg.max_tokens


def test_retokenized_chunk_never_exceeds_max_tokens() -> None:
    class RetokenizeInflationCounter(FakeTokenCounter):
        """Mimics a tokenizer whose count grows by one after ``strip()``."""

        def count(self, text: str) -> int:
            base = super().count(text)
            return base + 1 if base == 450 else base

    counter = RetokenizeInflationCounter()
    cfg = ChunkingConfig()
    text = words(600, "inflate")

    chunks = chunk_record(make_record(text), counter, make_spec(), cfg)

    assert len(chunks) >= 2
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.token_count <= cfg.max_tokens for chunk in chunks)
    assert all(
        chunk.token_count == counter.count(chunk.content) for chunk in chunks
    )
    assert cfg.min_tokens <= chunks[0].token_count <= cfg.max_tokens


def test_overlap_within_ten_to_fifteen_percent() -> None:
    counter = FakeTokenCounter()
    cfg = ChunkingConfig()
    text = words(2500, "tok")
    cleaned = clean_text(text)

    chunks = chunk_record(make_record(text), counter, make_spec(), cfg)
    offsets = counter.encode_offsets(cleaned)
    token_start_at = {start: index for index, (start, _end) in enumerate(offsets)}
    token_end_at = {end: index + 1 for index, (_start, end) in enumerate(offsets)}

    ranges: list[tuple[int, int]] = []
    for chunk in chunks:
        char_start = cleaned.index(chunk.content)
        char_end = char_start + len(chunk.content)
        ranges.append((token_start_at[char_start], token_end_at[char_end]))

    assert len(ranges) >= 2
    for (start_a, end_a), (start_b, _end_b) in zip(ranges, ranges[1:]):
        previous_length = end_a - start_a
        overlap = end_a - start_b
        assert start_b > start_a
        ratio = overlap / previous_length
        assert 0.10 <= ratio <= 0.15, (previous_length, overlap, ratio)


def test_paragraph_boundary_preferred_over_hard_cut() -> None:
    counter = FakeTokenCounter()
    cfg = ChunkingConfig()
    # Paragraph boundaries end at token indices 380 and 420. Both are within
    # [300, 450]; 420 is tied with 380 for distance to the 400 target and the
    # later candidate must win.
    text = (
        words(380, "p1_")
        + "\n\n"
        + words(40, "p2_")
        + "\n\n"
        + words(800, "p3_")
    )

    chunks = chunk_record(make_record(text), counter, make_spec(), cfg)

    assert counter.count(chunks[0].content) == 420
    assert chunks[0].content.endswith("p2_39")
    assert "p3_0" not in chunks[0].content


@pytest.mark.parametrize("marker", ["@@ -1,3 +1,4 @@", "diff --git a/x b/x"])
def test_diff_hunk_boundary_preferred(marker: str) -> None:
    counter = FakeTokenCounter()
    cfg = ChunkingConfig()
    # The marker line starts at token 380 (a diff hunk boundary). There are
    # plain newline boundaries at token 380, 384 and 404; the later newline at
    # 404 is closer to the 400 target, so only diff-hunk priority selects 380.
    text = (
        words(380, "lead_")
        + "\n"
        + marker
        + "\n"
        + words(20, "tail_")
        + "\n"
        + words(800, "rest_")
    )

    chunks = chunk_record(make_record(text), counter, make_spec(), cfg)

    assert counter.count(chunks[0].content) == 380
    assert chunks[0].content.endswith("lead_379")
    assert marker not in chunks[0].content


def test_sentence_boundary_used_when_no_newline() -> None:
    counter = FakeTokenCounter()
    cfg = ChunkingConfig()
    punctuation = (".", "?", "!")
    tokens: list[str] = []
    for sentence in range(16):
        tokens.extend(f"sentence{sentence}_w{index}" for index in range(49))
        tokens.append(f"sentence{sentence}_end{punctuation[sentence % 3]}")
    text = " ".join(tokens)
    assert "\n" not in text

    chunks = chunk_record(make_record(text), counter, make_spec(), cfg)

    # Sentence boundaries fall at 50-token multiples: 300, 350, 400, 450.
    assert counter.count(chunks[0].content) == 400
    assert chunks[0].content.endswith("sentence7_end?")


def test_short_record_single_chunk_or_dropped_below_30() -> None:
    counter = FakeTokenCounter()
    cfg = ChunkingConfig()
    spec = make_spec()

    short_text = words(100, "short")
    chunks = chunk_record(make_record(short_text), counter, spec, cfg)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].token_count == 100
    assert chunks[0].content == clean_text(short_text)

    exact_min_text = words(30, "edge")
    exact_min_chunks = chunk_record(make_record(exact_min_text), counter, spec, cfg)
    assert len(exact_min_chunks) == 1
    assert exact_min_chunks[0].token_count == 30

    exact_max_text = words(450, "limit")
    exact_max_chunks = chunk_record(make_record(exact_max_text), counter, spec, cfg)
    assert len(exact_max_chunks) == 1
    assert exact_max_chunks[0].token_count == 450

    tiny_text = words(29, "tiny")
    stats = chunk_record_with_stats(make_record(tiny_text), counter, spec, cfg)
    assert stats.chunks == []
    assert stats.too_short_tokens == 29
    assert stats.tail_dropped_tokens == 0
    assert chunk_record(make_record(tiny_text), counter, spec, cfg) == []


def test_trailing_tiny_remainder_dropped() -> None:
    counter = FakeTokenCounter()
    # With 500 tokens the first chunk is a 450-token hard cut; overlap is
    # round(450 * 0.12) = 54, so the remaining final slice is 104 tokens.
    # Raising min_final_tokens above 104 makes that remainder a tiny tail.
    cfg = ChunkingConfig(min_final_tokens=150)
    text = words(500, "tailtok")

    stats = chunk_record_with_stats(
        make_record(text), counter, make_spec(), cfg
    )

    assert len(stats.chunks) == 1
    assert stats.chunks[0].token_count == 450
    assert stats.tail_dropped_tokens == 104
    assert stats.too_short_tokens == 0
    assert chunk_record(make_record(text), counter, make_spec(), cfg) == stats.chunks


def test_no_overlap_infinite_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = FakeTokenCounter()
    text = words(2500, "loop")

    with pytest.raises(ValueError):
        ChunkingConfig(overlap_ratio=0.0).validate()
    with pytest.raises(ValueError):
        chunk_record(
            make_record(text),
            counter,
            make_spec(),
            ChunkingConfig(overlap_ratio=0.0),
        )

    assert _next_start(0, 450, 0.12) == 396
    with pytest.raises(RuntimeError):
        _next_start(0, 10, 1.0)

    # If overlap computation ever returned the same start, chunking must fail
    # with an internal error instead of looping forever.
    import cyberkb.chunker as chunker_module

    monkeypatch.setattr(chunker_module, "_next_start", lambda start, end, ratio: start)
    with pytest.raises(RuntimeError):
        chunk_record(make_record(text), counter, make_spec(), ChunkingConfig())


@pytest.mark.parametrize(
    "ratio", [0.0, 0.05, 0.0999, 0.1501, 0.5, 1.0, -0.12]
)
def test_invalid_overlap_ratio_rejected(ratio: float) -> None:
    cfg = ChunkingConfig(overlap_ratio=ratio)
    with pytest.raises(ValueError):
        cfg.validate()


@pytest.mark.parametrize("ratio", [0.10, 0.12, 0.15])
def test_valid_overlap_ratio_accepted(ratio: float) -> None:
    ChunkingConfig(overlap_ratio=ratio).validate()


def test_chunk_metadata_title_truncation_and_route() -> None:
    counter = FakeTokenCounter()
    long_title = "T" * 250
    record = make_record(
        words(80, "meta"),
        title=long_title,
        metadata={"cve": "CVE-2024-0001"},
    )
    for route, expected_synthetic in (
        ("authoritative", False),
        ("curated", False),
        ("community", False),
        ("synthetic", True),
    ):
        chunks = chunk_record(record, counter, make_spec(route), ChunkingConfig())
        assert len(chunks) == 1
        chunk = chunks[0]
        assert chunk.parent_id == "parent-1"
        assert chunk.source_id == "src-1"
        assert chunk.kind == "writeup"
        assert chunk.title == "T" * 200
        assert len(chunk.title) == 200
        assert chunk.authority == AUTHORITY_WEIGHTS[route]
        assert chunk.synthetic is expected_synthetic


def test_hf_token_counter_load_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import tokenizers

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("tokenizer unavailable")

    monkeypatch.setattr(
        tokenizers.Tokenizer,
        "from_pretrained",
        classmethod(_fail),
    )
    with pytest.raises(TokenizerUnavailable):
        HfTokenCounter("BAAI/bge-m3")


@pytest.mark.skipif(
    os.environ.get("KB_LIVE_TOKENIZER") != "1",
    reason="set KB_LIVE_TOKENIZER=1 to run against the real BAAI/bge-m3 tokenizer",
)
def test_real_tokenizer_chunk_counts_gated() -> None:
    counter = HfTokenCounter("BAAI/bge-m3")
    assert len(counter.tokenizer_fingerprint) == 64
    int(counter.tokenizer_fingerprint, 16)

    blocks: list[str] = []
    for index in range(60):
        blocks.append(
            f"CVE-2024-{1000 + index} affects component-{index} "
            f"when parsing a crafted packet {index}."
        )
        blocks.append(
            f"diff --git a/mod{index}.c b/mod{index}.c\n"
            f"@@ -1,3 +1,4 @@\n"
            f"-return old_value_{index};\n"
            f"+return checked_value_{index};\n"
        )
    text = "\n".join(blocks)
    cleaned = clean_text(text)

    cfg = ChunkingConfig()
    chunks = chunk_record(make_record(text), counter, make_spec(), cfg)

    assert counter.count(cleaned) > cfg.max_tokens
    assert chunks
    for index, chunk in enumerate(chunks):
        assert chunk.chunk_index == index
        assert chunk.token_count <= cfg.max_tokens
        assert chunk.token_count == counter.count(chunk.content)
        assert chunk.content in cleaned
