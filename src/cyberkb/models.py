"""Fixed data contracts shared across the CyberKB pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Route = Literal["authoritative", "curated", "community", "synthetic"]

AUTHORITY_WEIGHTS: dict[Route, float] = {
    "authoritative": 1.0,
    "curated": 0.85,
    "community": 0.65,
    "synthetic": 0.5,
}


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    match: str
    scope: Literal["file", "defect-tree"]
    format: str
    kind: str
    route: Route


@dataclass(frozen=True)
class SourceFileRef:
    source_id: str
    path: str
    size: int
    xet_hash: str
    uploaded_at: str | None


@dataclass(frozen=True)
class RawRecord:
    parent_id: str
    source_id: str
    kind: str
    title: str
    text: str
    metadata: dict


@dataclass(frozen=True)
class ChunkDraft:
    parent_id: str
    chunk_index: int
    content: str
    token_count: int
    title: str
    source_id: str
    kind: str
    authority: float
    synthetic: bool


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    parent_id: str
    title: str
    source_id: str
    kind: str
    content: str
    score: float
    rerank_score: float | None
    authority: float
    synthetic: bool


@dataclass(frozen=True)
class Degradation:
    code: str
    detail: str
