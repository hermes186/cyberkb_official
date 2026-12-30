from dataclasses import dataclass
from pathlib import Path

import pytest

from cyberkb.models import AUTHORITY_WEIGHTS
from cyberkb.sources import ALLOWED_FORMATS, DEFECT_TREE_FILES, Registry, pathglob

SOURCES = Path(__file__).resolve().parents[1] / "sources.toml"

CURATED_CATEGORY_DIRS = [
    "ai-ml-security",
    "ai-security",
    "api-security",
    "blockchain-security",
    "botnet-ddos",
    "bug-bounty",
    "cloud-security",
    "compliance",
    "container-security",
    "cryptography",
    "defensive-security",
    "devsecops",
    "digital-forensics",
    "identity-access-management",
    "iot-openthread-security",
    "labs-scenarios",
    "mobile-security",
    "network-security",
    "offensive-security",
    "osint",
    "penetration-testing",
    "phishing",
    "ransomware",
    "reverse-engineering",
    "security-research",
    "social-engineering",
    "supply-chain-security",
    "vapt",
]


@dataclass(frozen=True)
class FakeEntry:
    path: str
    size: int
    xet_hash: str
    uploaded_at: str | None = None


@pytest.fixture(scope="module")
def registry() -> Registry:
    return Registry.load(SOURCES)


def test_registry_routes_authority_and_synthetic(registry: Registry):
    train = registry.match("train.jsonl")
    assert train is not None
    assert train.route == "community"
    assert AUTHORITY_WEIGHTS[train.route] == 0.65

    instruction = registry.match(
        "vulnerability-intelligence/mitre-attack-instruction-dataset.json"
    )
    assert instruction is not None
    assert instruction.route == "synthetic"
    assert AUTHORITY_WEIGHTS[instruction.route] == 0.5

    mitre = registry.match("vulnerability-intelligence/mitre-attack-techniques.json")
    assert mitre is not None
    assert mitre.route == "authoritative"
    assert mitre.kind == "mitre-technique"
    assert AUTHORITY_WEIGHTS[mitre.route] == 1.0

    for path in [
        "embeddings/foo.parquet",
        "data/arvo/10013/archive.tar.gz",
        "data/example.tar.gz",
        "archive.zip",
        "image.png",
        "LICENSE",
        "README.md",
        "tasks.json",
        "combined_reduced.csv",
        "cybersecurity-news-en-title-3000.csv",
        "unknown_root_file.json",
    ]:
        assert registry.match(path) is None, path


def test_unknown_root_duplicate_skipped(registry: Registry):
    assert (
        registry.match("vulnerability-intelligence__mitre-attack-techniques.json")
        is None
    )


def test_authoritative_table_routes(registry: Registry):
    expectations = {
        "vulnerability-intelligence/mitre-attack-techniques.json": "mitre-technique",
        "vulnerability-intelligence/mitre-attack-groups.json": "mitre-group",
        "vulnerability-intelligence/mitre-attack-tactics.json": "mitre-tactic",
        "malware/malware__mitre-attack-malware.json": "mitre-malware",
        "red-team/red-team__mitre-attack-tools.json": "mitre-tool",
        "vulnerability-intelligence/nvd-realtime-cves-2024-01-01.json": "cve",
    }
    for path, kind in expectations.items():
        spec = registry.match(path)
        assert spec is not None, path
        assert spec.route == "authoritative"
        assert spec.kind == kind
        assert spec.scope == "file"

    for path, kind in [
        ("data/arvo/10013/description.txt", "arvo"),
        ("data/oss-fuzz/368076871/patch.diff", "oss-fuzz"),
    ]:
        spec = registry.match(path)
        assert spec is not None, path
        assert spec.scope == "defect-tree"
        assert spec.format == "defect-tree"
        assert spec.kind == kind
        assert spec.route == "authoritative"


def test_synthetic_table_routes(registry: Registry):
    paths = [
        "vulnerability-intelligence/mitre-attack-instruction-dataset.json",
        "red-team/red-team__red-team-tools-instruction-dataset.json",
        "malware/malware__malware-instruction-dataset.json",
        "other-dir/some-instruction-dataset.json",
        "instruct_train_1.jsonl",
        "roleplay_train.jsonl",
        "code_train_2.jsonl",
        "cybersecurity-knowledge-expansion/expansion.json",
        "labs-scenarios/labs__something__realtime-scenarios.json",
        "nested/dir/component_realtime-scenarios_1.json",
    ]
    for path in paths:
        spec = registry.match(path)
        assert spec is not None, path
        assert spec.route == "synthetic", path

    assert registry.match("cybersecurity-knowledge-expansion/foo_manifest.json") is None
    assert registry.match("subdir/instruct_train_1.jsonl") is None


def test_curated_table_routes(registry: Registry):
    explicit = [
        "blue-team/blue-team__guide.json",
        "red-team/red-team__general.json",
        "malware/malware__general.json",
        "vulnerability-intelligence/defense-guides.json",
        "vulnerability-intelligence/real_vulnerability_intelligence_expansion.jsonl",
        "security-code/security-code__real_secure_coding_expansion.jsonl",
    ]
    for path in explicit:
        spec = registry.match(path)
        assert spec is not None, path
        assert spec.route == "curated", path
        assert AUTHORITY_WEIGHTS[spec.route] == 0.85

    for directory in CURATED_CATEGORY_DIRS:
        path = f"{directory}/{directory}__example.json"
        spec = registry.match(path)
        assert spec is not None, path
        assert spec.route == "curated", path
        assert spec.kind == directory
        assert registry.match(f"{directory}/not_double_underscore.json") is None


def test_community_table_routes_and_formats(registry: Registry):
    jsonl_paths = [
        "train.jsonl",
        "valid.jsonl",
        "full_train.jsonl",
        "full_train_no_reasoning.jsonl",
        "CyberSec-Dataset_escaped.jsonl",
        "220426-CyberSec-Dataset_escaped.jsonl",
        "Cybersecurity-ShareGPT.jsonl",
        "security-code/security-code__code_train_no_reasoning.jsonl",
    ]
    for path in jsonl_paths:
        spec = registry.match(path)
        assert spec is not None, path
        assert spec.route == "community", path
        assert spec.format == "auto", path

    pdf = registry.match("aws_pdf_chunks.json")
    assert pdf is not None
    assert pdf.route == "community"
    assert pdf.format == "json-rows"


def test_wildcards_do_not_cross_slash(registry: Registry):
    assert registry.match("blue-team/sub/nested.json") is None
    assert registry.match("ai-ml-security/sub/nested__file.json") is None
    assert registry.match("cloud-security/plain.json") is None


def test_pathglob_semantics():
    assert pathglob("blue-team/*.json", "blue-team/a.json")
    assert not pathglob("blue-team/*.json", "blue-team/sub/a.json")
    assert pathglob("data/**/*.tar.gz", "data/a.tar.gz")
    assert pathglob("data/**/*.tar.gz", "data/arvo/10013/a.tar.gz")
    assert pathglob("**/*instruction-dataset*.json", "x/y-instruction-dataset.json")
    assert pathglob("*__*", "vulnerability-intelligence__mitre-attack-techniques.json")
    assert not pathglob("*__*", "malware/malware__mitre-attack-malware.json")
    assert pathglob(
        "vulnerability-intelligence/nvd-realtime-cves*.json",
        "vulnerability-intelligence/nvd-realtime-cves-2024.json",
    )
    assert not pathglob(
        "vulnerability-intelligence/nvd-realtime-cves*.json",
        "vulnerability-intelligence/sub/nvd-realtime-cves-2024.json",
    )
    assert pathglob("**/*realtime-scenarios*.json", "a/b/realtime-scenarios.json")


def test_formats_and_defect_tree_names_are_restricted(registry: Registry):
    assert ALLOWED_FORMATS == {
        "json",
        "auto",
        "jsonl-messages",
        "jsonl-instruction",
        "json-rows",
        "defect-tree",
        "jsonl-sharegpt",
    }
    assert DEFECT_TREE_FILES == frozenset(
        {"description.txt", "error.txt", "patch.diff"}
    )
    for spec in registry.rules:
        assert spec.format in ALLOWED_FORMATS
        assert spec.route in AUTHORITY_WEIGHTS


def test_defect_tree_scope_only_allows_three_files(registry: Registry):
    assert registry.match("data/arvo/10013/description.txt") is not None
    assert registry.match("data/arvo/10013/error.txt") is not None
    assert registry.match("data/arvo/10013/patch.diff") is not None
    assert registry.match("data/arvo/10013/notes.txt") is None
    assert registry.match("data/oss-fuzz/368076871/other.txt") is None


def test_resolve_filters_dedupes_sorts_and_maps_fields(registry: Registry):
    entries = [
        FakeEntry(
            "data/arvo/10013/patch.diff",
            10,
            "h" * 64,
            "2026-01-01T00:00:00Z",
        ),
        FakeEntry("data/arvo/10013/description.txt", 20, "h" * 64),
        FakeEntry("data/arvo/10013/error.txt", 30, "h" * 64),
        FakeEntry("data/arvo/10013/notes.txt", 40, "h" * 64),
        FakeEntry("data/arvo/10013/archive.tar.gz", 50, "h" * 64),
        FakeEntry("data/arvo/10013/description.txt", 20, "h" * 64),
        FakeEntry("data/oss-fuzz/368076871/error.txt", 60, "h" * 64),
        FakeEntry("embeddings/foo.parquet", 70, "h" * 64),
        FakeEntry("train.jsonl", 80, "h" * 64),
    ]
    refs = registry.resolve(entries)
    assert [(ref.source_id, ref.path) for ref in refs] == [
        ("arvo", "data/arvo/10013/description.txt"),
        ("arvo", "data/arvo/10013/error.txt"),
        ("arvo", "data/arvo/10013/patch.diff"),
        ("oss-fuzz", "data/oss-fuzz/368076871/error.txt"),
        ("train", "train.jsonl"),
    ]
    by_path = {ref.path: ref for ref in refs}
    assert by_path["data/arvo/10013/description.txt"].size == 20
    assert by_path["data/arvo/10013/description.txt"].xet_hash == "h" * 64
    assert by_path["data/arvo/10013/description.txt"].uploaded_at is None
    assert (
        by_path["data/arvo/10013/patch.diff"].uploaded_at == "2026-01-01T00:00:00Z"
    )


def test_registry_first_match_wins_and_excludes(tmp_path: Path):
    path = tmp_path / "sources.toml"
    path.write_text(
        'exclude = ["skip/*"]\n'
        "\n"
        "[[rules]]\n"
        'source_id = "first"\n'
        'match = "a/*.json"\n'
        'format = "json"\n'
        'kind = "first-kind"\n'
        'route = "synthetic"\n'
        "\n"
        "[[rules]]\n"
        'source_id = "second"\n'
        'match = "a/b.json"\n'
        'format = "json"\n'
        'kind = "second-kind"\n'
        'route = "curated"\n',
        encoding="utf-8",
    )
    registry = Registry.load(path)
    first = registry.match("a/b.json")
    assert first is not None
    assert first.source_id == "first"
    assert first.route == "synthetic"
    assert registry.match("skip/b.json") is None


def test_registry_rejects_invalid_rules(tmp_path: Path):
    base = (
        "[[rules]]\n"
        'source_id = "x"\n'
        'match = "x.json"\n'
        "{extra}"
        'kind = "k"\n'
        "{route}"
    )
    cases = [
        base.format(extra='format = "xml"\n', route='route = "curated"\n'),
        base.format(extra='format = "json"\n', route='route = "unknown"\n'),
        (
            "[[rules]]\n"
            'source_id = "x"\n'
            'match = "x.json"\n'
            'format = "json"\n'
            'kind = "k"\n'
            'route = "curated"\n'
            'scope = "weird"\n'
        ),
    ]
    for index, content in enumerate(cases):
        path = tmp_path / f"bad-{index}.toml"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            Registry.load(path)
