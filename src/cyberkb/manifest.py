"""Versioned index package manifest schema and compatibility checks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import Settings

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestIncompatible(Exception):
    """Raised when a package manifest cannot be served with the given settings."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BucketInfo(_StrictModel):
    repo_id: str = Field(min_length=1)
    listed_at: str = Field(min_length=1)


class EmbeddingInfo(_StrictModel):
    provider: str = "siliconflow"
    dimensions: int = 1024
    normalization: str = "l2"
    free_model: str = "BAAI/bge-m3"
    pro_model: str = "Pro/BAAI/bge-m3"

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        if value != "siliconflow":
            raise ValueError("embedding provider must be 'siliconflow'")
        return value

    @field_validator("dimensions")
    @classmethod
    def _validate_dimensions(cls, value: int) -> int:
        if value != 1024:
            raise ValueError("embedding dimensions must be 1024")
        return value

    @field_validator("normalization")
    @classmethod
    def _validate_normalization(cls, value: str) -> str:
        if value != "l2":
            raise ValueError("embedding normalization must be 'l2'")
        return value

    @field_validator("free_model", "pro_model")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("embedding model name must not be empty")
        return value


class RerankInfo(_StrictModel):
    provider: str = "siliconflow"
    free_model: str = "BAAI/bge-reranker-v2-m3"
    pro_model: str = "Pro/BAAI/bge-reranker-v2-m3"

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        if value != "siliconflow":
            raise ValueError("rerank provider must be 'siliconflow'")
        return value

    @field_validator("free_model", "pro_model")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("rerank model name must not be empty")
        return value


class ChunkingInfo(_StrictModel):
    tokenizer: str = "BAAI/bge-m3"
    target_tokens: int = 400
    min_tokens: int = 300
    max_tokens: int = 450
    overlap_ratio: float = 0.12

    @model_validator(mode="after")
    def _validate_bounds(self) -> "ChunkingInfo":
        if not self.tokenizer.strip():
            raise ValueError("chunking tokenizer must not be empty")
        if not (0 < self.min_tokens <= self.target_tokens <= self.max_tokens):
            raise ValueError(
                "chunk token bounds must satisfy 0 < min_tokens <= target_tokens <= max_tokens"
            )
        if self.max_tokens > 450:
            raise ValueError("max_tokens must not exceed 450")
        if not (0.10 <= self.overlap_ratio <= 0.15):
            raise ValueError("overlap_ratio must be between 0.10 and 0.15")
        return self


class ManifestFile(_StrictModel):
    source_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    size: int = Field(ge=0)
    xet_hash: str = Field(min_length=1)
    uploaded_at: str | None = None
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    records: int = Field(ge=0)
    chunks: int = Field(ge=0)
    tokens: int = Field(ge=0)
    quarantine: int = Field(ge=0)


class ManifestCounts(_StrictModel):
    files: int = Field(default=0, ge=0)
    sources: int = Field(default=0, ge=0)
    records: int = Field(default=0, ge=0)
    parents: int = Field(default=0, ge=0)
    chunks: int = Field(default=0, ge=0)
    tokens: int = Field(default=0, ge=0)
    quarantine: int = Field(default=0, ge=0)


class Manifest(_StrictModel):
    schema_version: Literal[1] = 1
    kb_version: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    bucket: BucketInfo
    embedding: EmbeddingInfo = Field(default_factory=EmbeddingInfo)
    rerank: RerankInfo = Field(default_factory=RerankInfo)
    chunking: ChunkingInfo = Field(default_factory=ChunkingInfo)
    files: list[ManifestFile] = Field(default_factory=list)
    counts: ManifestCounts = Field(default_factory=ManifestCounts)
    checksums: dict[str, str] = Field(default_factory=dict)

    @field_validator("checksums")
    @classmethod
    def _validate_checksums(cls, value: dict[str, str]) -> dict[str, str]:
        for name, digest in value.items():
            if not name or not _SHA256_RE.match(digest):
                raise ValueError(f"invalid sha256 checksum for {name!r}")
        return value


def model_family(model_name: str) -> str:
    """Strip the free/Pro routing tier from a model name to get its family."""

    name = model_name.strip()
    if name.startswith("Pro/"):
        return name[len("Pro/") :]
    return name


def verify_compatible(manifest: Manifest, settings: Settings) -> None:
    embedding = manifest.embedding
    if embedding.provider != "siliconflow":
        raise ManifestIncompatible(
            f"unsupported embedding provider: {embedding.provider!r}"
        )
    if embedding.dimensions != settings.embed_dim:
        raise ManifestIncompatible(
            "embedding dimensions "
            f"{embedding.dimensions} do not match configured {settings.embed_dim}"
        )
    if embedding.normalization != "l2":
        raise ManifestIncompatible(
            f"unsupported embedding normalization: {embedding.normalization!r}"
        )
    if manifest.rerank.provider != "siliconflow":
        raise ManifestIncompatible(
            f"unsupported rerank provider: {manifest.rerank.provider!r}"
        )

    comparisons = (
        (
            "embedding free model",
            embedding.free_model,
            settings.free_embed_model,
        ),
        (
            "embedding pro model",
            embedding.pro_model,
            settings.pro_embed_model,
        ),
        (
            "rerank free model",
            manifest.rerank.free_model,
            settings.free_rerank_model,
        ),
        (
            "rerank pro model",
            manifest.rerank.pro_model,
            settings.pro_rerank_model,
        ),
    )
    for label, manifest_model, configured_model in comparisons:
        manifest_family = model_family(manifest_model)
        configured_family = model_family(configured_model)
        if manifest_family != configured_family:
            raise ManifestIncompatible(
                f"{label} family {manifest_family!r} does not match configured "
                f"{configured_family!r}"
            )


def write_manifest(manifest: Manifest, path: Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump(mode="json")
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def load_manifest(path: Path) -> Manifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Manifest.model_validate(data)
