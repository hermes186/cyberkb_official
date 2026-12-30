import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from cyberkb.config import Settings
from cyberkb.manifest import (
    Manifest,
    ManifestIncompatible,
    load_manifest,
    verify_compatible,
    write_manifest,
)

HEX_A = "a" * 64
HEX_B = "b" * 64


def _settings(**overrides) -> Settings:
    settings = Settings.from_env("pack", {})
    return replace(settings, **overrides) if overrides else settings


def _manifest_data(**overrides) -> dict:
    data = {
        "kb_version": "kb-2026-12-23",
        "created_at": "2026-12-23T01:02:03Z",
        "bucket": {
            "repo_id": "Vyber07/Cybersecurity-data",
            "listed_at": "2026-12-23T00:00:00Z",
        },
        "embedding": {
            "provider": "siliconflow",
            "dimensions": 1024,
            "normalization": "l2",
            "free_model": "BAAI/bge-m3",
            "pro_model": "Pro/BAAI/bge-m3",
        },
        "rerank": {
            "provider": "siliconflow",
            "free_model": "BAAI/bge-reranker-v2-m3",
            "pro_model": "Pro/BAAI/bge-reranker-v2-m3",
        },
        "chunking": {
            "tokenizer": "BAAI/bge-m3",
            "target_tokens": 400,
            "min_tokens": 300,
            "max_tokens": 450,
            "overlap_ratio": 0.12,
        },
        "files": [
            {
                "source_id": "train",
                "path": "train.jsonl",
                "size": 1234,
                "xet_hash": HEX_A,
                "uploaded_at": "2026-12-23T00:00:00Z",
                "sha256": HEX_B,
                "records": 10,
                "chunks": 25,
                "tokens": 9000,
                "quarantine": 1,
            }
        ],
        "counts": {
            "files": 1,
            "sources": 1,
            "records": 10,
            "parents": 8,
            "chunks": 25,
            "tokens": 9000,
            "quarantine": 1,
        },
        "checksums": {
            "chunks.sqlite": HEX_A,
            "vectors.f32": HEX_B,
        },
    }
    data.update(overrides)
    return data


def _manifest(**overrides) -> Manifest:
    return Manifest.model_validate(_manifest_data(**overrides))


def test_manifest_roundtrip_and_incompatible_dimension(tmp_path: Path):
    manifest = _manifest()
    path = tmp_path / "manifest.json"
    write_manifest(manifest, path)
    loaded = load_manifest(path)

    assert loaded == manifest
    assert loaded.schema_version == 1
    raw = json.loads(path.read_text("utf-8"))
    assert raw["embedding"]["provider"] == "siliconflow"
    assert raw["embedding"]["dimensions"] == 1024
    assert raw["embedding"]["normalization"] == "l2"

    verify_compatible(loaded, _settings())

    for overrides in [
        {"embed_dim": 768},
        {"free_embed_model": "BAAI/bge-large-en-v1.5"},
        {"pro_embed_model": "Pro/BAAI/bge-large-en-v1.5"},
        {"free_rerank_model": "BAAI/other-reranker"},
        {"pro_rerank_model": "Pro/BAAI/other-reranker"},
    ]:
        with pytest.raises(ManifestIncompatible):
            verify_compatible(loaded, _settings(**overrides))

    bad_provider = _manifest()
    bad_provider.embedding.provider = "openai"
    with pytest.raises(ManifestIncompatible):
        verify_compatible(bad_provider, _settings())

    bad_dimensions = _manifest()
    bad_dimensions.embedding.dimensions = 768
    with pytest.raises(ManifestIncompatible):
        verify_compatible(bad_dimensions, _settings())

    bad_normalization = _manifest()
    bad_normalization.embedding.normalization = "none"
    with pytest.raises(ManifestIncompatible):
        verify_compatible(bad_normalization, _settings())

    bad_rerank = _manifest()
    bad_rerank.rerank.provider = "other"
    with pytest.raises(ManifestIncompatible):
        verify_compatible(bad_rerank, _settings())


def test_manifest_requires_l2_siliconflow_1024():
    for field_name, bad_value in [
        ("provider", "openai"),
        ("dimensions", 768),
        ("normalization", "none"),
    ]:
        data = _manifest_data()
        data["embedding"][field_name] = bad_value
        with pytest.raises(ValidationError):
            Manifest.model_validate(data)


def test_manifest_rejects_extra_fields_and_bad_schema_version():
    data = _manifest_data()
    data["unexpected"] = True
    with pytest.raises(ValidationError):
        Manifest.model_validate(data)

    data = _manifest_data()
    data["files"][0]["unexpected"] = True
    with pytest.raises(ValidationError):
        Manifest.model_validate(data)

    data = _manifest_data(schema_version=2)
    with pytest.raises(ValidationError):
        Manifest.model_validate(data)


def test_manifest_validates_chunking_and_checksums():
    data = _manifest_data()
    data["chunking"]["overlap_ratio"] = 0.5
    with pytest.raises(ValidationError):
        Manifest.model_validate(data)

    data = _manifest_data()
    data["checksums"]["chunks.sqlite"] = "not-a-sha256"
    with pytest.raises(ValidationError):
        Manifest.model_validate(data)

    data = _manifest_data()
    data["files"][0]["sha256"] = "short"
    with pytest.raises(ValidationError):
        Manifest.model_validate(data)
