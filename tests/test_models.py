from dataclasses import FrozenInstanceError, fields
from typing import get_args

import pytest

from cyberkb.models import (
    AUTHORITY_WEIGHTS,
    ChunkDraft,
    Degradation,
    RawRecord,
    Route,
    SearchHit,
    SourceFileRef,
    SourceSpec,
)


def test_authority_weights_are_fixed():
    assert AUTHORITY_WEIGHTS == {
        "authoritative": 1.0,
        "curated": 0.85,
        "community": 0.65,
        "synthetic": 0.5,
    }
    assert set(get_args(Route)) == set(AUTHORITY_WEIGHTS)


def test_contract_dataclasses_are_frozen_and_have_expected_fields():
    expected = {
        SourceSpec: ["source_id", "match", "scope", "format", "kind", "route"],
        SourceFileRef: ["source_id", "path", "size", "xet_hash", "uploaded_at"],
        RawRecord: ["parent_id", "source_id", "kind", "title", "text", "metadata"],
        ChunkDraft: [
            "parent_id",
            "chunk_index",
            "content",
            "token_count",
            "title",
            "source_id",
            "kind",
            "authority",
            "synthetic",
        ],
        SearchHit: [
            "chunk_id",
            "parent_id",
            "title",
            "source_id",
            "kind",
            "content",
            "score",
            "rerank_score",
            "authority",
            "synthetic",
        ],
        Degradation: ["code", "detail"],
    }
    for cls, names in expected.items():
        assert [f.name for f in fields(cls)] == names

    spec = SourceSpec(
        source_id="mitre-attack-techniques",
        match="vulnerability-intelligence/mitre-attack-techniques.json",
        scope="file",
        format="json",
        kind="mitre-technique",
        route="authoritative",
    )
    ref = SourceFileRef(
        source_id="mitre-attack-techniques",
        path="vulnerability-intelligence/mitre-attack-techniques.json",
        size=42,
        xet_hash="a" * 64,
        uploaded_at=None,
    )
    record = RawRecord(
        parent_id="mitre-technique:T1055.011",
        source_id="mitre-attack-techniques",
        kind="mitre-technique",
        title="T1055.011",
        text="body",
        metadata={"id": "T1055.011"},
    )
    draft = ChunkDraft(
        parent_id="mitre-technique:T1055.011",
        chunk_index=0,
        content="body",
        token_count=1,
        title="T1055.011",
        source_id="mitre-attack-techniques",
        kind="mitre-technique",
        authority=1.0,
        synthetic=False,
    )
    hit = SearchHit(
        chunk_id=7,
        parent_id="mitre-technique:T1055.011",
        title="T1055.011",
        source_id="mitre-attack-techniques",
        kind="mitre-technique",
        content="body",
        score=0.5,
        rerank_score=None,
        authority=1.0,
        synthetic=False,
    )
    degradation = Degradation(code="embedding_unavailable", detail="timeout")

    for obj, attr, value in [
        (spec, "kind", "other"),
        (ref, "size", 43),
        (record, "title", "other"),
        (draft, "token_count", 2),
        (hit, "score", 0.9),
        (degradation, "code", "other"),
    ]:
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, value)
