from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Callable

import httpx
import pytest

from cyberkb.hf_source import (
    BucketClient,
    BucketHTTPError,
    SnapshotDriftError,
    TreeEntry,
    build_snapshot,
)
from cyberkb.models import SourceFileRef
from cyberkb.sources import Registry
from conftest import LocalHTTPServer

SOURCES = Path(__file__).resolve().parents[1] / "sources.toml"
REPO_ID = "Vyber07/Cybersecurity-data"
HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64
TREE_PATH = f"/api/buckets/{REPO_ID}/tree"
RESOLVE_PATH = f"/buckets/{REPO_ID}/resolve"


def _closed_base_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_list_tree_follows_link_pagination(
    http_server: Callable[[], LocalHTTPServer],
):
    server = http_server()

    def handle_tree(request):
        if "cursor=page2" in request.query:
            payload = [
                {
                    "type": "file",
                    "path": "full_train.jsonl",
                    "size": 30,
                    "xetHash": HASH_C,
                    "uploadedAt": "2026-01-03T00:00:00.000Z",
                }
            ]
            return (
                200,
                {"Content-Type": "application/json"},
                json.dumps(payload).encode("utf-8"),
            )
        payload = [
            {
                "type": "file",
                "path": "train.jsonl",
                "size": 10,
                "xetHash": HASH_A,
                "uploadedAt": "2026-01-01T00:00:00.000Z",
            },
            {"type": "directory", "path": "blue-team", "size": 0},
            {
                "type": "file",
                "path": "valid.jsonl",
                "size": 20,
                "xetHash": HASH_B,
            },
        ]
        link = (
            f"<{TREE_PATH}?limit=1000&recursive=true&sort=path&cursor=page2>; "
            'rel="next"'
        )
        return (
            200,
            {"Content-Type": "application/json", "Link": link},
            json.dumps(payload).encode("utf-8"),
        )

    server.route(TREE_PATH, handle_tree)
    client = BucketClient(REPO_ID, bases=(server.base_url,))
    try:
        entries = client.list_tree()
    finally:
        client.close()

    assert entries == [
        TreeEntry(
            path="train.jsonl",
            size=10,
            xet_hash=HASH_A,
            uploaded_at="2026-01-01T00:00:00.000Z",
        ),
        TreeEntry(
            path="valid.jsonl",
            size=20,
            xet_hash=HASH_B,
            uploaded_at=None,
        ),
        TreeEntry(
            path="full_train.jsonl",
            size=30,
            xet_hash=HASH_C,
            uploaded_at="2026-01-03T00:00:00.000Z",
        ),
    ]
    assert client.active_base == server.base_url
    requests = server.requests
    assert len(requests) == 2
    assert "limit=1000" in requests[0].query
    assert "recursive=true" in requests[0].query
    assert "sort=path" in requests[0].query
    assert "cursor=page2" in requests[1].query
    assert "authorization" not in requests[0].headers
    assert "authorization" not in requests[1].headers


def test_snapshot_uses_registry_and_skips_unknown(
    http_server: Callable[[], LocalHTTPServer],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    server = http_server()
    tree = [
        {
            "type": "file",
            "path": "train.jsonl",
            "size": 100,
            "xetHash": HASH_A,
            "uploadedAt": "2026-01-02T03:04:05.000Z",
        },
        {
            "type": "file",
            "path": "blue-team/blue-team__example.json",
            "size": 200,
            "xetHash": HASH_B,
        },
        {
            "type": "file",
            "path": "unknown/not-mapped.txt",
            "size": 300,
            "xetHash": HASH_C,
        },
        {
            "type": "file",
            "path": "embeddings/foo.parquet",
            "size": 400,
            "xetHash": HASH_C,
        },
        {"type": "file", "path": "README.md", "size": 5, "xetHash": HASH_C},
        {"type": "directory", "path": "mystery", "size": 0},
        {
            "type": "file",
            "path": "train.jsonl",
            "size": 100,
            "xetHash": HASH_A,
            "uploadedAt": "2026-01-02T03:04:05.000Z",
        },
    ]
    server.route(
        TREE_PATH,
        lambda request: (
            200,
            {"Content-Type": "application/json"},
            json.dumps(tree).encode("utf-8"),
        ),
    )
    monkeypatch.chdir(tmp_path)
    client = BucketClient(REPO_ID, bases=(server.base_url,))
    try:
        snapshot = build_snapshot(client, Registry.load(SOURCES))
    finally:
        client.close()

    assert set(snapshot) == {"repo_id", "listed_at", "files"}
    assert snapshot["repo_id"] == REPO_ID
    assert snapshot["listed_at"].endswith("Z")
    assert snapshot["files"] == [
        {
            "source_id": "blue-team",
            "path": "blue-team/blue-team__example.json",
            "size": 200,
            "xet_hash": HASH_B,
            "uploaded_at": None,
        },
        {
            "source_id": "train",
            "path": "train.jsonl",
            "size": 100,
            "xet_hash": HASH_A,
            "uploaded_at": "2026-01-02T03:04:05.000Z",
        },
    ]

    snapshot_path = tmp_path / "snapshot.json"
    assert snapshot_path.exists()
    assert json.loads(snapshot_path.read_text(encoding="utf-8")) == snapshot
    assert all(request.path == TREE_PATH for request in server.requests)


def test_open_stream_rejects_changed_etag_without_yielding_body(
    http_server: Callable[[], LocalHTTPServer],
):
    server = http_server()
    server.route(
        f"{RESOLVE_PATH}/train.jsonl",
        lambda request: (
            200,
            {"ETag": f'"{HASH_B}"', "Content-Type": "application/json"},
            b'{"body": "should never be yielded"}',
        ),
    )
    ref = SourceFileRef(
        source_id="train",
        path="train.jsonl",
        size=37,
        xet_hash=HASH_A,
        uploaded_at=None,
    )
    client = BucketClient(REPO_ID, bases=(server.base_url,))
    yielded: list[httpx.Response] = []
    try:
        with pytest.raises(SnapshotDriftError) as excinfo:
            with client.open_stream("train.jsonl", expected=ref) as response:
                yielded.append(response)
    finally:
        client.close()

    assert yielded == []
    assert excinfo.value.path == "train.jsonl"
    assert excinfo.value.expected_xet_hash == HASH_A
    assert HASH_B in excinfo.value.actual_etag
    assert client.active_base is None


def test_open_stream_accepts_matching_quoted_etag_and_streams_body(
    http_server: Callable[[], LocalHTTPServer],
):
    server = http_server()
    body = b"x" * ((2 << 20) + 7)
    server.route(
        f"{RESOLVE_PATH}/train.jsonl",
        lambda request: (200, {"ETag": f'"{HASH_A}"'}, body),
    )
    ref = SourceFileRef(
        source_id="train",
        path="train.jsonl",
        size=len(body),
        xet_hash=HASH_A,
        uploaded_at=None,
    )
    client = BucketClient(REPO_ID, bases=(server.base_url,))
    try:
        with client.open_stream("train.jsonl", expected=ref) as response:
            assert response.status_code == 200
            received = b"".join(response.iter_bytes(1 << 20))
    finally:
        client.close()

    assert received == body
    assert client.active_base == server.base_url


def test_open_stream_without_etag_streams_body(
    http_server: Callable[[], LocalHTTPServer],
):
    server = http_server()
    server.route(
        f"{RESOLVE_PATH}/valid.jsonl",
        lambda request: (200, {}, b"body-without-etag"),
    )
    ref = SourceFileRef(
        source_id="valid",
        path="valid.jsonl",
        size=17,
        xet_hash=HASH_A,
        uploaded_at=None,
    )
    client = BucketClient(REPO_ID, bases=(server.base_url,))
    try:
        with client.open_stream("valid.jsonl", expected=ref) as response:
            assert response.read() == b"body-without-etag"
    finally:
        client.close()


def test_open_stream_rejects_present_but_empty_etag(
    http_server: Callable[[], LocalHTTPServer],
):
    server = http_server()
    server.route(
        f"{RESOLVE_PATH}/valid.jsonl",
        lambda request: (200, {"ETag": ""}, b"body-with-empty-etag"),
    )
    ref = SourceFileRef(
        source_id="valid",
        path="valid.jsonl",
        size=23,
        xet_hash=HASH_A,
        uploaded_at=None,
    )
    client = BucketClient(REPO_ID, bases=(server.base_url,))
    yielded: list[httpx.Response] = []
    try:
        with pytest.raises(SnapshotDriftError) as excinfo:
            with client.open_stream("valid.jsonl", expected=ref) as response:
                yielded.append(response)
    finally:
        client.close()

    assert yielded == []
    assert excinfo.value.path == "valid.jsonl"
    assert excinfo.value.expected_xet_hash == HASH_A
    assert excinfo.value.actual_etag == ""
    assert client.active_base is None


def test_open_stream_falls_back_to_mirror_only_on_connection_failure(
    http_server: Callable[[], LocalHTTPServer],
):
    mirror = http_server()
    mirror.route(
        f"{RESOLVE_PATH}/train.jsonl",
        lambda request: (200, {"ETag": f'"{HASH_A}"'}, b"mirror-body"),
    )
    client = BucketClient(REPO_ID, bases=(_closed_base_url(), mirror.base_url))
    try:
        with client.open_stream("train.jsonl") as response:
            assert response.read() == b"mirror-body"
    finally:
        client.close()

    assert client.active_base == mirror.base_url
    assert len(mirror.requests) == 1

    primary = http_server()
    primary.route(
        f"{RESOLVE_PATH}/train.jsonl",
        lambda request: (404, {}, b"missing"),
    )
    unused_mirror = http_server()
    unused_mirror.route(
        f"{RESOLVE_PATH}/train.jsonl",
        lambda request: (200, {}, b"should-not-be-called"),
    )
    not_found = BucketClient(
        REPO_ID, bases=(primary.base_url, unused_mirror.base_url)
    )
    try:
        with pytest.raises(BucketHTTPError) as excinfo:
            with not_found.open_stream("train.jsonl"):
                pass
    finally:
        not_found.close()

    assert excinfo.value.status_code == 404
    assert len(primary.requests) == 1
    assert len(unused_mirror.requests) == 0
    assert not_found.active_base is None


def test_open_stream_falls_back_on_server_error(
    http_server: Callable[[], LocalHTTPServer],
):
    primary = http_server()
    primary.route(
        f"{RESOLVE_PATH}/train.jsonl",
        lambda request: (503, {}, b"unavailable"),
    )
    mirror = http_server()
    mirror.route(
        f"{RESOLVE_PATH}/train.jsonl",
        lambda request: (200, {}, b"ok"),
    )
    client = BucketClient(REPO_ID, bases=(primary.base_url, mirror.base_url))
    try:
        with client.open_stream("train.jsonl") as response:
            assert response.read() == b"ok"
    finally:
        client.close()

    assert client.active_base == mirror.base_url
    assert len(primary.requests) == 1
    assert len(mirror.requests) == 1

    only_primary = BucketClient(REPO_ID, bases=(primary.base_url,))
    try:
        with pytest.raises(BucketHTTPError) as excinfo:
            with only_primary.open_stream("train.jsonl"):
                pass
    finally:
        only_primary.close()
    assert excinfo.value.status_code == 503


def test_resolve_path_quotes_special_characters_and_uses_first_base():
    client = BucketClient(
        REPO_ID, bases=("https://hf.example/", "https://mirror.example")
    )
    try:
        assert client.resolve_path("train.jsonl") == (
            f"https://hf.example/buckets/{REPO_ID}/resolve/train.jsonl"
        )
        assert client.resolve_path("data/arvo/1 001/patch.diff#x") == (
            f"https://hf.example/buckets/{REPO_ID}/resolve/"
            "data/arvo/1%20001/patch.diff%23x"
        )
    finally:
        client.close()


class _CutStream(httpx.SyncByteStream):
    """Streams one chunk and then drops the connection mid-body."""

    def __init__(self, first: bytes) -> None:
        self._first = first

    def __iter__(self):
        yield self._first
        raise httpx.RemoteProtocolError("peer closed connection")


def _fresh_bucket(handler, *, bases=("https://hf.example",)):
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return BucketClient(REPO_ID, bases=bases, client=http_client), http_client


def test_open_stream_resumes_mid_body_with_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cyberkb.hf_source._STREAM_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        etag = f'"{HASH_A}"'
        if "range" not in request.headers:
            return httpx.Response(
                200,
                headers={"ETag": etag, "Content-Length": "6"},
                stream=_CutStream(b"abc"),
            )
        return httpx.Response(
            206,
            headers={
                "ETag": etag,
                "Content-Range": "bytes 3-5/6",
                "Content-Length": "3",
            },
            content=b"def",
        )

    bucket, http_client = _fresh_bucket(handler)
    ref = SourceFileRef(
        source_id="aws-pdf-chunks",
        path="aws_pdf_chunks.json",
        size=6,
        xet_hash=HASH_A,
        uploaded_at=None,
    )
    try:
        with bucket.open_stream("aws_pdf_chunks.json", expected=ref) as response:
            assert response.status_code == 200
            received = b"".join(response.iter_bytes())
    finally:
        bucket.close()
        http_client.close()

    assert received == b"abcdef"
    assert len(requests) == 2
    assert "range" not in requests[0].headers
    assert requests[0].headers["accept-encoding"] == "identity"
    assert requests[1].headers["range"] == "bytes=3-"
    assert requests[1].headers["accept-encoding"] == "identity"


def test_open_stream_resume_handles_server_ignoring_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("cyberkb.hf_source._STREAM_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, stream=_CutStream(b"abc"))
        return httpx.Response(200, content=b"abcdef")

    bucket, http_client = _fresh_bucket(handler)
    try:
        with bucket.open_stream("valid.jsonl") as response:
            received = b"".join(response.iter_bytes())
    finally:
        bucket.close()
        http_client.close()

    assert calls == 2
    assert received == b"abcdef"


def test_open_stream_resume_replenishes_retry_budget_after_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("cyberkb.hf_source._STREAM_RETRY_DELAYS_S", (0.0,))
    monkeypatch.setattr("cyberkb.hf_source._STREAM_PROGRESS_RESET_BYTES", 3)
    requests: list[httpx.Request] = []
    responses = [
        httpx.Response(200, stream=_CutStream(b"abc")),
        httpx.Response(
            206,
            headers={"Content-Range": "bytes 3-5/9"},
            stream=_CutStream(b"def"),
        ),
        httpx.Response(
            206,
            headers={"Content-Range": "bytes 6-8/9"},
            content=b"ghi",
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response = responses.pop(0)
        response.request = request
        return response

    bucket, http_client = _fresh_bucket(handler)
    try:
        with bucket.open_stream("valid.jsonl") as response:
            received = b"".join(response.iter_bytes())
    finally:
        bucket.close()
        http_client.close()

    assert received == b"abcdefghi"
    assert len(requests) == 3
    assert requests[1].headers["range"] == "bytes=3-"
    assert requests[2].headers["range"] == "bytes=6-"


def test_open_stream_resume_rejects_etag_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cyberkb.hf_source._STREAM_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                headers={"ETag": f'"{HASH_A}"'},
                stream=_CutStream(b"abc"),
            )
        return httpx.Response(
            206,
            headers={
                "ETag": f'"{HASH_B}"',
                "Content-Range": "bytes 3-5/6",
            },
            content=b"def",
        )

    bucket, http_client = _fresh_bucket(handler)
    ref = SourceFileRef(
        source_id="train",
        path="train.jsonl",
        size=6,
        xet_hash=HASH_A,
        uploaded_at=None,
    )
    try:
        with pytest.raises(SnapshotDriftError) as excinfo:
            with bucket.open_stream("train.jsonl", expected=ref) as response:
                b"".join(response.iter_bytes())
    finally:
        bucket.close()
        http_client.close()

    assert calls == 2
    assert excinfo.value.expected_xet_hash == HASH_A
    assert HASH_B in excinfo.value.actual_etag


@pytest.mark.skipif(
    os.environ.get("KB_LIVE_HF") != "1",
    reason="set KB_LIVE_HF=1 to run live Hugging Face bucket tests",
)
def test_live_bucket_tree_and_train_xet_hash():
    client = BucketClient(REPO_ID)
    try:
        entries = client.list_tree()
        used_base = client.active_base
    finally:
        client.close()

    print(f"\nlive bucket base: {used_base}")
    assert used_base in client.bases
    assert len(entries) >= 600
    train_entries = [entry for entry in entries if entry.path == "train.jsonl"]
    assert len(train_entries) == 1
    assert len(train_entries[0].xet_hash) == 64
