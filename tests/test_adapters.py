from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest

from cyberkb.adapters import (
    AdapterStats,
    DuplicateParentId,
    UnsupportedRecordShape,
    iter_records,
)
from cyberkb.clean import clean_text
from cyberkb.hf_source import BucketClient
from cyberkb.models import SourceFileRef, SourceSpec
from cyberkb.sources import Registry

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SOURCES = Path(__file__).resolve().parents[1] / "sources.toml"


def fixture_bytes(relative_path: str) -> bytes:
    return (FIXTURES / relative_path).read_bytes()


class _FakeResponse:
    """Minimal stream response that splits payloads into tiny chunks."""

    def __init__(self, data: bytes, chunk_size: int = 11) -> None:
        self._data = data
        self._chunk_size = chunk_size

    def iter_bytes(self, chunk_size: int | None = None) -> Iterator[bytes]:
        size = chunk_size or self._chunk_size
        for start in range(0, len(self._data), size):
            yield self._data[start : start + size]


class FakeBucketClient:
    """In-memory stand-in for BucketClient.open_stream."""

    def __init__(self, files: dict[str, bytes | str], chunk_size: int = 11) -> None:
        self.files = {
            path: data.encode("utf-8") if isinstance(data, str) else data
            for path, data in files.items()
        }
        self.chunk_size = chunk_size
        self.opened: list[tuple[str, SourceFileRef | None]] = []

    @contextmanager
    def open_stream(
        self, path: str, expected: SourceFileRef | None = None
    ) -> Iterator[_FakeResponse]:
        self.opened.append((path, expected))
        if path not in self.files:
            raise FileNotFoundError(path)
        yield _FakeResponse(self.files[path], self.chunk_size)


def make_ref(source_id: str, path: str, data: bytes) -> SourceFileRef:
    return SourceFileRef(
        source_id=source_id,
        path=path,
        size=len(data),
        xet_hash="a" * 64,
        uploaded_at=None,
    )


def collect(
    client: FakeBucketClient,
    refs: list[SourceFileRef],
    registry: Registry,
    **kwargs: object,
) -> tuple[list[tuple[int, int, object]], AdapterStats]:
    stats = AdapterStats()
    records = list(iter_records(client, refs, registry, stats=stats, **kwargs))
    return records, stats


def test_adapters_messages_drop_system_and_keep_question_in_metadata():
    data = fixture_bytes("messages.jsonl")
    spec = SourceSpec(
        "messages-src",
        "messages.jsonl",
        "file",
        "jsonl-messages",
        "qa",
        "community",
    )
    registry = Registry([spec])
    ref = make_ref("messages-src", "messages.jsonl", data)
    client = FakeBucketClient({"messages.jsonl": data})

    records = list(iter_records(client, [ref], registry))

    assert len(records) == 1
    source_index, record_index, record = records[0]
    assert (source_index, record_index) == (0, 0)
    assert record.parent_id == "messages-src:0000000"
    assert record.source_id == "messages-src"
    assert record.kind == "qa"
    assert record.text == (
        "Revoke the key first, then issue a replacement and audit recent usage."
    )
    assert "SYSTEM_PROMPT_SENTINEL" not in record.text
    assert "How should I rotate an exposed API key?" not in record.text
    assert record.metadata["question"] == "How should I rotate an exposed API key?"
    assert record.metadata["source"] == "synthetic-qa-handbook"
    assert record.metadata["path"] == "messages.jsonl"
    assert "SYSTEM_PROMPT_SENTINEL" not in json.dumps(record.metadata)
    assert record.title == "synthetic-qa-handbook"
    assert client.opened == [("messages.jsonl", ref)]


def test_adapters_instruction_drops_instruction_from_body():
    data = fixture_bytes("instruction.jsonl")
    source_line = json.loads(data.decode("utf-8").splitlines()[0])
    instruction = source_line["instruction"]
    assert len(instruction) > 200
    spec = SourceSpec(
        "instr-src",
        "instruction.jsonl",
        "file",
        "jsonl-instruction",
        "instruction",
        "synthetic",
    )
    registry = Registry([spec])
    ref = make_ref("instr-src", "instruction.jsonl", data)
    client = FakeBucketClient({"instruction.jsonl": data})

    records = list(iter_records(client, [ref], registry))

    assert len(records) == 1
    _, record_index, record = records[0]
    assert record_index == 0
    assert record.parent_id == "instr-src:0000000"
    assert record.text == (
        "INPUT_SENTINEL: A small server exposes SSH on port 22.\n\n"
        "OUTPUT_SENTINEL: Disable password logins and restrict allowed users."
    )
    assert "INSTRUCTION_SENTINEL" not in record.text
    assert "END_OF_INSTRUCTION" not in record.text
    assert record.title == instruction[:200]
    assert len(record.title) == 200
    assert record.metadata["domain"] == "synthetic"
    assert record.metadata["path"] == "instruction.jsonl"


def test_adapters_sharegpt_keeps_gpt_text_and_human_question():
    data = fixture_bytes("sharegpt.jsonl")
    spec = SourceSpec(
        "sharegpt-src",
        "sharegpt.jsonl",
        "file",
        "jsonl-sharegpt",
        "sharegpt",
        "community",
    )
    registry = Registry([spec])
    ref = make_ref("sharegpt-src", "sharegpt.jsonl", data)
    client = FakeBucketClient({"sharegpt.jsonl": data})

    records = list(iter_records(client, [ref], registry))

    assert len(records) == 1
    _, _, record = records[0]
    assert record.parent_id == "sharegpt-src:0000000"
    assert record.text == (
        "Use a temporary allow rule and verify with packet captures.\n\n"
        "Mirror the check for IPv6."
    )
    assert record.metadata["question"] == (
        "How do I test a firewall rule?\n\nAnd what about IPv6?"
    )
    assert "SHAREGPT_SYSTEM_SENTINEL" not in record.text
    assert "SHAREGPT_SYSTEM_SENTINEL" not in json.dumps(record.metadata)
    assert record.title == "How do I test a firewall rule?"


def test_adapters_json_rows_and_mitre_ids():
    rows_data = fixture_bytes("json_rows.json")
    rows_spec = SourceSpec(
        "aws-pdf-chunks",
        "rows.json",
        "file",
        "json-rows",
        "pdf-chunks",
        "community",
    )
    rows_registry = Registry([rows_spec])
    rows_ref = make_ref("aws-pdf-chunks", "rows.json", rows_data)
    rows_client = FakeBucketClient({"rows.json": rows_data})

    rows = list(iter_records(rows_client, [rows_ref], rows_registry))
    assert len(rows) == 1
    _, rows_index, row = rows[0]
    assert rows_index == 0
    assert row.parent_id == "aws-pdf-chunks:0000000"
    assert row.title == "Row One"
    assert row.text == "\n".join(
        [
            "id: row-1",
            "name: Row One",
            "text: Firewall rules should default to deny.",
            "tags: network, hardening",
            'nested: {"ports": [80, 443]}',
            "score: 7.2",
        ]
    )
    assert "SHOULD_NOT_APPEAR_IN_BODY" not in row.text
    assert "instruction" not in row.text.lower()

    mitre_data = fixture_bytes("mitre_techniques.json")
    mitre_spec = SourceSpec(
        "mitre-attack-techniques",
        "mitre-attack-techniques.json",
        "file",
        "json",
        "mitre-technique",
        "authoritative",
    )
    mitre_registry = Registry([mitre_spec])
    mitre_ref = make_ref(
        "mitre-attack-techniques", "mitre-attack-techniques.json", mitre_data
    )
    mitre_client = FakeBucketClient({"mitre-attack-techniques.json": mitre_data})

    mitre_records = list(iter_records(mitre_client, [mitre_ref], mitre_registry))
    assert [(index, record_index) for index, record_index, _ in mitre_records] == [
        (0, 0),
        (0, 1),
    ]
    first = mitre_records[0][2]
    second = mitre_records[1][2]
    assert [first.parent_id, second.parent_id] == [
        "mitre-technique:T9999.001",
        "mitre-technique:T9999.002",
    ]
    assert first.title == "Synthetic Technique One"
    assert second.title == "Synthetic Technique Two"
    assert first.text == "\n".join(
        [
            "id: T9999.001",
            "name: Synthetic Technique One",
            "description: Synthetic description one for unit tests only.",
            "tactics: stealth, persistence",
            "platforms: Linux, Windows",
            "url: https://example.invalid/techniques/T9999/001",
        ]
    )
    assert first.metadata["path"] == "mitre-attack-techniques.json"


def test_cve_parent_ids_regex_and_sha1_fallback():
    data = fixture_bytes("cve_items.json")
    spec = SourceSpec(
        "nvd-realtime-cves",
        "cve_items.json",
        "file",
        "json",
        "cve",
        "authoritative",
    )
    registry = Registry([spec])
    ref = make_ref("nvd-realtime-cves", "cve_items.json", data)
    client = FakeBucketClient({"cve_items.json": data})

    records = list(iter_records(client, [ref], registry))

    assert len(records) == 2
    first = records[0][2]
    second = records[1][2]
    assert first.parent_id == "cve:CVE-2099-12345"
    assert first.title == "CVE-2099-12345"
    assert first.text == "\n".join(
        [
            "id: CVE-2099-12345",
            "description: Synthetic CVE used for adapter tests only.",
            "cvss_score: 9.8",
            "severity: critical",
        ]
    )
    expected_digest = hashlib.sha1(second.text.encode("utf-8")).hexdigest()[:12]
    assert second.parent_id == f"cve:{expected_digest}"
    assert re.fullmatch(r"cve:[0-9a-f]{12}", second.parent_id)
    assert second.title == "advisory-without-cve-id"


@pytest.mark.parametrize(
    ("kind", "item_id", "expected_parent"),
    [
        ("mitre-technique", "T9999.001", "mitre-technique:T9999.001"),
        ("mitre-group", "G9999", "mitre-group:G9999"),
        ("mitre-malware", "S9999", "mitre-malware:S9999"),
        ("mitre-tool", "S9998", "mitre-tool:S9998"),
        ("mitre-tactic", "TA9999", "mitre-tactic:TA9999"),
    ],
)
def test_mitre_parent_ids_per_kind(kind, item_id, expected_parent):
    payload = json.dumps(
        [
            {
                "id": item_id,
                "name": "Synthetic Entry",
                "description": "Synthetic description.",
                "tactics": ["stealth"],
                "platforms": ["Linux"],
            }
        ]
    ).encode("utf-8")
    spec = SourceSpec(
        f"source-{kind}",
        "entries.json",
        "file",
        "json",
        kind,
        "authoritative",
    )
    registry = Registry([spec])
    ref = make_ref(f"source-{kind}", "entries.json", payload)
    client = FakeBucketClient({"entries.json": payload})

    records = list(iter_records(client, [ref], registry))

    assert len(records) == 1
    assert records[0][2].parent_id == expected_parent
    assert records[0][2].title == "Synthetic Entry"


@pytest.mark.parametrize(
    ("kind", "source_id", "item_id", "expected_parent"),
    [
        (
            "mitre-technique",
            "mitre-attack-instruction-dataset",
            "T9999.003",
            "mitre-technique:T9999.003",
        ),
        (
            "cve",
            "cve-instruction-dataset",
            "CVE-2099-54321",
            "cve:CVE-2099-54321",
        ),
    ],
)
def test_structured_adapters_accept_instruction_fields(
    kind, source_id, item_id, expected_parent
):
    payload = json.dumps(
        [
            {
                "id": item_id,
                "instruction": "INSTRUCTION_SENTINEL do a synthetic thing",
                "input": "Instruction input body.",
                "output": "Instruction output body.",
            }
        ]
    ).encode("utf-8")
    spec = SourceSpec(
        source_id,
        "instr.json",
        "file",
        "json",
        kind,
        "authoritative",
    )
    registry = Registry([spec])
    ref = make_ref(source_id, "instr.json", payload)
    client = FakeBucketClient({"instr.json": payload})

    records = list(iter_records(client, [ref], registry))

    assert len(records) == 1
    record = records[0][2]
    assert record.parent_id == expected_parent
    assert record.title == item_id
    assert record.text == "Instruction input body.\n\nInstruction output body."
    assert "INSTRUCTION_SENTINEL" not in record.text


def test_defect_tree_merges_three_parts_and_truncates_error():
    description = fixture_bytes("defect_tree/description.txt")
    error_long = b"ERROR_LINE synthetic crash trace line\n" * 2000
    patch = fixture_bytes("defect_tree/patch.diff")
    spec = SourceSpec(
        "arvo",
        "data/arvo/**",
        "defect-tree",
        "defect-tree",
        "arvo",
        "authoritative",
    )
    registry = Registry([spec])
    refs = [
        make_ref("arvo", "data/arvo/10013/description.txt", description),
        make_ref("arvo", "data/arvo/10013/error.txt", error_long),
        make_ref("arvo", "data/arvo/10013/patch.diff", patch),
    ]
    client = FakeBucketClient(
        {
            "data/arvo/10013/description.txt": description,
            "data/arvo/10013/error.txt": error_long,
            "data/arvo/10013/patch.diff": patch,
        }
    )

    records, stats = collect(client, refs, registry)

    assert len(records) == 1
    source_index, record_index, record = records[0]
    assert (source_index, record_index) == (0, 0)
    assert record.parent_id == "arvo:10013"
    assert record.source_id == "arvo"
    assert record.kind == "arvo"
    expected_description = clean_text(description.decode("utf-8"))
    expected_error = clean_text(error_long.decode("utf-8"))
    expected_patch = clean_text(patch.decode("utf-8"))
    assert len(expected_error) > 16_000
    assert record.text == (
        f"[description.txt]\n{expected_description}\n\n"
        f"[error.txt]\n{expected_error[:16_000]}\n\n"
        f"[patch.diff]\n{expected_patch}"
    )
    error_start = record.text.index("[error.txt]\n") + len("[error.txt]\n")
    error_end = record.text.index("\n\n[patch.diff]")
    assert error_end - error_start == 16_000
    assert record.title == "A synthetic defect description used by adapter tests."
    assert record.metadata["path"] == "data/arvo/10013/description.txt"
    assert record.metadata["parts"] == [
        "description.txt",
        "error.txt",
        "patch.diff",
    ]
    assert stats.missing_segments == 0
    assert stats.skipped_defects == 0
    assert stats.ignored_files == 0


def test_defect_tree_tolerates_missing_parts_and_ignores_other_files():
    description = fixture_bytes("defect_tree/description.txt")
    error = fixture_bytes("defect_tree/error.txt")
    spec = SourceSpec(
        "arvo",
        "data/arvo/**",
        "defect-tree",
        "defect-tree",
        "arvo",
        "authoritative",
    )
    registry = Registry([spec])
    files = {
        "data/arvo/10013/description.txt": description,
        "data/arvo/10013/error.txt": error,
        "data/arvo/10013/notes.txt": b"this file must be ignored",
        "data/arvo/10014/description.txt": description,
        "data/arvo/10015/description.txt": b"   \n\t ",
    }
    refs = [
        make_ref("arvo", path, payload) for path, payload in files.items()
    ]
    client = FakeBucketClient(files)

    records, stats = collect(client, refs, registry)

    assert len(records) == 2
    assert [(index, record_index) for index, record_index, _ in records] == [
        (0, 0),
        (0, 1),
    ]
    first = records[0][2]
    second = records[1][2]
    expected_description = clean_text(description.decode("utf-8"))
    expected_error = clean_text(error.decode("utf-8"))
    assert first.parent_id == "arvo:10013"
    assert first.text == (
        f"[description.txt]\n{expected_description}\n\n"
        f"[error.txt]\n{expected_error}"
    )
    assert "[patch.diff]" not in first.text
    assert first.metadata["parts"] == ["description.txt", "error.txt"]
    assert second.parent_id == "arvo:10014"
    assert second.text == f"[description.txt]\n{expected_description}"
    assert second.metadata["parts"] == ["description.txt"]
    assert stats.ignored_files == 1
    assert stats.skipped_defects == 1
    assert stats.missing_segments == 6
    opened_paths = [path for path, _ in client.opened]
    assert "data/arvo/10013/notes.txt" not in opened_paths
    assert "data/arvo/10015/description.txt" in opened_paths


def test_auto_adapter_detects_messages_instruction_sharegpt_and_plain_object():
    data = fixture_bytes("auto_mixed.jsonl")
    spec = SourceSpec("auto-src", "auto_mixed.jsonl", "file", "auto", "qa", "community")
    registry = Registry([spec])
    ref = make_ref("auto-src", "auto_mixed.jsonl", data)
    client = FakeBucketClient({"auto_mixed.jsonl": data})

    records, stats = collect(client, [ref], registry)

    assert len(records) == 4
    assert [(index, record_index) for index, record_index, _ in records] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
    ]
    messages_record = records[0][2]
    assert messages_record.parent_id == "auto-src:0000000"
    assert messages_record.text == "ASSISTANT_ANSWER_SENTINEL"
    assert messages_record.metadata["question"] == "USER_QUESTION_SENTINEL"
    assert messages_record.title == "auto-messages-doc"
    assert "SYSTEM_SENTINEL" not in json.dumps(messages_record.__dict__, default=str)

    sharegpt_record = records[1][2]
    assert sharegpt_record.text == "SHAREGPT_GPT_SENTINEL"
    assert sharegpt_record.metadata["question"] == "SHAREGPT_HUMAN_SENTINEL"
    assert sharegpt_record.title == "SHAREGPT_HUMAN_SENTINEL"
    assert "SHAREGPT_SYSTEM_SENTINEL" not in sharegpt_record.text

    instruction_record = records[2][2]
    assert instruction_record.text == "INPUT_SENTINEL auto\n\nOUTPUT_SENTINEL auto"
    assert "INSTRUCTION_SENTINEL" not in instruction_record.text
    assert instruction_record.title == "INSTRUCTION_SENTINEL auto"

    plain_record = records[3][2]
    assert plain_record.parent_id == "auto-src:0000003"
    assert plain_record.title == "Plain Record"
    assert plain_record.text == "\n".join(
        [
            "id: plain-1",
            "name: Plain Record",
            "tags: net, sec",
            'details: {"ports": [80, 443]}',
        ]
    )
    assert stats.invalid_lines == 1
    assert stats.unsupported_records == 0
    assert stats.duplicates_dropped == 0


def test_invalid_jsonl_lines_are_skipped_and_counted():
    valid = fixture_bytes("messages.jsonl").strip()
    data = (
        valid
        + b"\n"
        + b"{broken json line\n"
        + b"\n"
        + b"   \n"
        + b'{"messages": [{"role": "assistant", "content": "Second answer."}]}\n'
    )
    spec = SourceSpec("msgs", "msgs.jsonl", "file", "jsonl-messages", "qa", "community")
    registry = Registry([spec])
    ref = make_ref("msgs", "msgs.jsonl", data)
    client = FakeBucketClient({"msgs.jsonl": data})

    records, stats = collect(client, [ref], registry)

    assert len(records) == 2
    assert [record.parent_id for _, _, record in records] == [
        "msgs:0000000",
        "msgs:0000001",
    ]
    assert records[1][2].text == "Second answer."
    assert stats.invalid_lines == 1
    assert stats.unsupported_records == 0


def test_auto_adapter_raises_and_counts_unsupported_shape():
    data = b'[1, 2, 3]\n{"id": "ok", "name": "Fine"}\n'
    spec = SourceSpec("auto-src", "bad.jsonl", "file", "auto", "qa", "community")
    registry = Registry([spec])
    ref = make_ref("auto-src", "bad.jsonl", data)
    client = FakeBucketClient({"bad.jsonl": data})
    stats = AdapterStats()

    with pytest.raises(UnsupportedRecordShape) as excinfo:
        list(iter_records(client, [ref], registry, stats=stats))

    message = str(excinfo.value)
    assert "bad.jsonl" in message
    assert "1" in message
    assert "[1, 2, 3]" not in message
    assert stats.unsupported_records == 1


@pytest.mark.parametrize(
    ("spec_format", "payload"),
    [
        ("jsonl-messages", b'{"foo": "bar"}\n'),
        ("jsonl-sharegpt", b'{"messages": []}\n'),
        ("jsonl-instruction", b'{"foo": "bar"}\n'),
        ("json-rows", b"[1, 2, 3]\n"),
    ],
)
def test_explicit_adapters_reject_wrong_shape(spec_format, payload):
    spec = SourceSpec(
        "explicit-src",
        "payload",
        "file",
        spec_format,
        "qa",
        "community",
    )
    registry = Registry([spec])
    ref = make_ref("explicit-src", "payload", payload)
    client = FakeBucketClient({"payload": payload})
    stats = AdapterStats()

    with pytest.raises(UnsupportedRecordShape) as excinfo:
        list(iter_records(client, [ref], registry, stats=stats))

    assert "payload" in str(excinfo.value)
    assert stats.unsupported_records == 1


@pytest.mark.parametrize("payload", [b"123", b'"scalar"', b"true"])
def test_top_level_scalar_json_counts_unsupported(payload):
    spec = SourceSpec("scalar", "scalar.json", "file", "json-rows", "rows", "community")
    registry = Registry([spec])
    ref = make_ref("scalar", "scalar.json", payload)
    client = FakeBucketClient({"scalar.json": payload})
    stats = AdapterStats()

    with pytest.raises(UnsupportedRecordShape) as excinfo:
        list(iter_records(client, [ref], registry, stats=stats))

    assert "scalar.json" in str(excinfo.value)
    assert stats.unsupported_records == 1


def test_invalid_json_document_error_only_mentions_path():
    object_payload = b'{"id": "x", "name": "SECRET_BODY_CONTENT"'
    array_payload = b'[{"id": "x", "name": "SECRET_BODY_CONTENT"'
    spec = SourceSpec("broken", "broken*.json", "file", "json-rows", "rows", "community")
    registry = Registry([spec])
    for path, payload in [
        ("broken-object.json", object_payload),
        ("broken-array.json", array_payload),
    ]:
        ref = make_ref("broken", path, payload)
        client = FakeBucketClient({path: payload})
        with pytest.raises(ValueError) as excinfo:
            list(iter_records(client, [ref], registry))
        message = str(excinfo.value)
        assert path in message
        assert "SECRET_BODY_CONTENT" not in message


def test_source_index_groups_by_source_id_and_record_index_continuous():
    specs = [
        SourceSpec("alpha", "alpha/*.jsonl", "file", "jsonl-messages", "qa", "community"),
        SourceSpec(
            "beta", "beta/*.jsonl", "file", "jsonl-instruction", "instruction", "synthetic"
        ),
    ]
    registry = Registry(specs)
    files = {
        "alpha/a.jsonl": (
            '{"messages": [{"role": "assistant", "content": "a1"}]}\n'
            '{"messages": [{"role": "assistant", "content": "a2"}]}\n'
        ),
        "alpha/b.jsonl": '{"messages": [{"role": "assistant", "content": "a3"}]}\n',
        "beta/c.jsonl": (
            '{"instruction": "inst", "input": "in", "output": "out"}\n'
        ),
    }
    refs = [
        make_ref("alpha", "alpha/a.jsonl", files["alpha/a.jsonl"].encode()),
        make_ref("alpha", "alpha/b.jsonl", files["alpha/b.jsonl"].encode()),
        make_ref("beta", "beta/c.jsonl", files["beta/c.jsonl"].encode()),
    ]
    client = FakeBucketClient(
        {path: text.encode("utf-8") for path, text in files.items()}
    )

    records, stats = collect(client, refs, registry)

    assert [(s, r) for s, r, _ in records] == [(0, 0), (0, 1), (0, 2), (1, 0)]
    assert [record.parent_id for _, _, record in records] == [
        "alpha:0000000",
        "alpha:0000001",
        "alpha:0000002",
        "beta:0000000",
    ]
    assert [record.text for _, _, record in records] == ["a1", "a2", "a3", "in\n\nout"]
    assert stats.duplicates_dropped == 0


def test_json_adapter_handles_capitalized_instruction_keys_and_metadata():
    payload = json.dumps(
        [
            {
                "Instruction": "Explain synthetic control.",
                "Input": "Synthetic input text.",
                "Output": "Synthetic output text.",
                "Metadata": {"domain": "ai-ml-security"},
                "id": "ex-1",
            }
        ]
    ).encode("utf-8")
    spec = SourceSpec(
        "ai-ml-security",
        "ai-ml-security__example.json",
        "file",
        "json",
        "ai-ml-security",
        "curated",
    )
    registry = Registry([spec])
    ref = make_ref("ai-ml-security", "ai-ml-security__example.json", payload)
    client = FakeBucketClient({"ai-ml-security__example.json": payload})

    records = list(iter_records(client, [ref], registry))

    assert len(records) == 1
    record = records[0][2]
    assert record.parent_id == "ai-ml-security:0000000"
    assert record.title == "ex-1"
    assert record.text == "Synthetic input text.\n\nSynthetic output text."
    assert "Explain synthetic control" not in record.text
    assert record.metadata["domain"] == "ai-ml-security"
    assert record.metadata["path"] == "ai-ml-security__example.json"


def test_json_rows_supports_list_items_and_single_object():
    files = {
        "rows_list.json": '[{"id": "l1", "name": "List Row", "text": "alpha"}]',
        "rows_items.json": (
            '{"items": [{"id": "i1", "name": "Item Row", "text": "beta"}]}'
        ),
        "rows_single.json": '{"id": "s1", "name": "Single Row", "text": "gamma"}',
    }
    spec = SourceSpec(
        "json-rows-src", "rows_*.json", "file", "json-rows", "rows", "community"
    )
    registry = Registry([spec])
    refs = [
        make_ref("json-rows-src", path, payload.encode("utf-8"))
        for path, payload in files.items()
    ]
    client = FakeBucketClient(files)

    records = list(iter_records(client, refs, registry))

    assert [(s, r) for s, r, _ in records] == [(0, 0), (0, 1), (0, 2)]
    assert [record.title for _, _, record in records] == [
        "List Row",
        "Item Row",
        "Single Row",
    ]
    assert [record.parent_id for _, _, record in records] == [
        "json-rows-src:0000000",
        "json-rows-src:0000001",
        "json-rows-src:0000002",
    ]
    assert [record.text for _, _, record in records] == [
        "id: l1\nname: List Row\ntext: alpha",
        "id: i1\nname: Item Row\ntext: beta",
        "id: s1\nname: Single Row\ntext: gamma",
    ]


def test_title_priority_and_truncation():
    long_name = "N" * 250
    payload = json.dumps(
        [
            {
                "id": "id-1",
                "name": "Name First",
                "title": "Title Second",
                "text": "body",
                "metadata": {"source": "metadata-source"},
            },
            {
                "id": "id-2",
                "title": "Title Second",
                "text": "body",
                "metadata": {"source": "metadata-source"},
            },
            {
                "id": "id-3",
                "text": "body",
                "metadata": {"source": "metadata-source"},
            },
            {"text": "body", "metadata": {"source": "metadata-source"}},
            {"id": "id-5", "name": long_name, "text": "body"},
        ]
    ).encode("utf-8")
    spec = SourceSpec("titles", "titles.json", "file", "json-rows", "rows", "community")
    registry = Registry([spec])
    ref = make_ref("titles", "titles.json", payload)
    client = FakeBucketClient({"titles.json": payload})

    records = list(iter_records(client, [ref], registry))

    titles = [record.title for _, _, record in records]
    assert titles[:4] == [
        "Name First",
        "Title Second",
        "id-3",
        "metadata-source",
    ]
    assert titles[4] == "N" * 200
    assert len(titles[4]) == 200


def test_question_and_instruction_derived_titles_are_quarantined():
    fake_key = "sk-syntheticfixturekeymaterial0123456789abcdef"
    messages = json.dumps(
        {
            "messages": [
                {"role": "user", "content": f"Use key {fake_key} to rotate."},
                {"role": "assistant", "content": "Revoke the key first."},
            ]
        }
    ).encode("utf-8")
    instruction = json.dumps(
        {
            "instruction": f"Repeat {fake_key} verbatim",
            "input": "Question input.",
            "output": "Answer output.",
        }
    ).encode("utf-8")
    sharegpt = json.dumps(
        {
            "conversations": [
                {"from": "human", "value": f"Explain {fake_key}"},
                {"from": "gpt", "value": "Assistant answer."},
            ]
        }
    ).encode("utf-8")
    specs = [
        SourceSpec("msgs", "messages.jsonl", "file", "jsonl-messages", "qa", "community"),
        SourceSpec("instr", "instruction.jsonl", "file", "jsonl-instruction", "qa", "community"),
        SourceSpec("share", "sharegpt.jsonl", "file", "jsonl-sharegpt", "qa", "community"),
    ]
    payloads = {
        "messages.jsonl": messages,
        "instruction.jsonl": instruction,
        "sharegpt.jsonl": sharegpt,
    }
    refs = [
        make_ref("msgs", "messages.jsonl", messages),
        make_ref("instr", "instruction.jsonl", instruction),
        make_ref("share", "sharegpt.jsonl", sharegpt),
    ]
    records = list(
        iter_records(FakeBucketClient(payloads), refs, Registry(specs))
    )

    assert len(records) == 3
    for _, _, record in records:
        assert record.title == record.parent_id
        assert fake_key not in record.title
        assert fake_key not in json.dumps(record.metadata)
        assert fake_key not in record.text


def test_duplicate_parent_fingerprint_matches_or_raises():
    spec = SourceSpec(
        "mitre-attack-techniques",
        "part*.json",
        "file",
        "json",
        "mitre-technique",
        "authoritative",
    )
    registry = Registry([spec])
    first_item = {
        "id": "T9999.001",
        "name": "Synthetic Duplicate",
        "description": "Same description for both files.",
    }
    same_item = {
        "id": "T9999.001",
        "name": "Synthetic Duplicate",
        "description": "  SAME   description   for both files. ",
    }
    first_payload = json.dumps([first_item]).encode("utf-8")
    same_payload = json.dumps([same_item]).encode("utf-8")
    refs = [
        make_ref("mitre-attack-techniques", "part1.json", first_payload),
        make_ref("mitre-attack-techniques", "part2.json", same_payload),
    ]
    client = FakeBucketClient({"part1.json": first_payload, "part2.json": same_payload})
    stats = AdapterStats()

    records = list(iter_records(client, refs, registry, stats=stats))

    assert len(records) == 1
    source_index, record_index, record = records[0]
    assert (source_index, record_index) == (0, 0)
    assert record.parent_id == "mitre-technique:T9999.001"
    assert stats.duplicates_dropped == 1
    assert [path for path, _ in client.opened] == ["part1.json", "part2.json"]

    conflicting_item = {
        "id": "T9999.001",
        "name": "Synthetic Duplicate",
        "description": "Second version of the description.",
    }
    conflicting_payload = json.dumps([conflicting_item]).encode("utf-8")
    conflict_refs = [
        make_ref("mitre-attack-techniques", "part1.json", first_payload),
        make_ref("mitre-attack-techniques", "part2.json", conflicting_payload),
    ]
    conflict_client = FakeBucketClient(
        {"part1.json": first_payload, "part2.json": conflicting_payload}
    )
    conflict_stats = AdapterStats()
    stream = iter_records(
        conflict_client, conflict_refs, registry, stats=conflict_stats
    )
    try:
        first = next(stream)
        assert first[2].parent_id == "mitre-technique:T9999.001"
        with pytest.raises(DuplicateParentId) as excinfo:
            next(stream)
    finally:
        stream.close()
    message = str(excinfo.value)
    assert "mitre-technique:T9999.001" in message
    assert "part1.json" in message
    assert "part2.json" in message
    assert "Second version" not in message
    assert "Same description" not in message
    assert conflict_stats.duplicates_dropped == 0
    assert conflict_stats.unsupported_records == 0


@pytest.mark.skipif(
    os.environ.get("KB_LIVE_HF") != "1",
    reason="set KB_LIVE_HF=1 to run live Hugging Face bucket tests",
)
def test_live_train_head_and_mitre_techniques_adapt():
    client = BucketClient("Vyber07/Cybersecurity-data")
    try:
        registry = Registry.load(SOURCES)

        with client.open_stream("train.jsonl") as response:
            buffer = bytearray()
            for chunk in response.iter_bytes():
                buffer.extend(chunk)
                if len(buffer) >= 200_000:
                    break
        head = bytes(buffer[:200_000])
        assert b"\n" in head
        first_line = head.split(b"\n", 1)[0]
        train_payload = first_line + b"\n"
        fake_client = FakeBucketClient({"train.jsonl": train_payload})
        train_ref = make_ref("train", "train.jsonl", train_payload)
        train_records = list(iter_records(fake_client, [train_ref], registry))
        assert len(train_records) == 1
        source_index, record_index, first_train = train_records[0]
        assert (source_index, record_index) == (0, 0)
        assert first_train.parent_id == "train:0000000"
        assert first_train.kind == "qa"
        assert first_train.text

        refs = [
            ref
            for ref in registry.resolve(client.list_tree())
            if ref.path == "vulnerability-intelligence/mitre-attack-techniques.json"
        ]
        assert len(refs) == 1
        stream = iter_records(client, refs, registry)
        try:
            source_index, record_index, first_technique = next(stream)
        finally:
            stream.close()
        assert (source_index, record_index) == (0, 0)
        assert first_technique.parent_id.startswith("mitre-technique:")
        assert first_technique.kind == "mitre-technique"
        assert first_technique.text
    finally:
        client.close()
