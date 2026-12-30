"""Pinned snapshot listing and streaming reader for public Hugging Face buckets."""

from __future__ import annotations

import json
import logging
import re
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import httpx

from .models import SourceFileRef
from .sources import Registry

logger = logging.getLogger(__name__)

DEFAULT_BASES: tuple[str, ...] = (
    "https://huggingface.co",
    "https://hf-mirror.com",
)

_LINK_SEGMENT_RE = re.compile(r"<([^>]*)>([^,<]*)")
_NEXT_REL_RE = re.compile(r'(?:^|;)\s*rel\s*=\s*"?next"?\s*(?:;|$)', re.IGNORECASE)
_CONTENT_RANGE_RE = re.compile(r"\s*bytes\s+(\d+)-(\d+)/(\d+|\*)\s*$", re.IGNORECASE)
# Delays between attempts to reconnect a dropped response body. Range resume
# makes each retry cheap and still yields the exact bytes from the pinned file.
_STREAM_RETRY_DELAYS_S: tuple[float, ...] = (1.0, 3.0, 6.0, 12.0, 24.0)
_STREAM_HEADERS: dict[str, str] = {"Accept-Encoding": "identity"}
# Replenish the retry budget once a stream has delivered this many new bytes.
_STREAM_PROGRESS_RESET_BYTES = 1 << 20


@dataclass(frozen=True)
class TreeEntry:
    path: str
    size: int
    xet_hash: str
    uploaded_at: str | None


class BucketHTTPError(Exception):
    """Non-retryable (4xx) or exhausted (5xx) HTTP failure from a bucket."""

    def __init__(
        self, *, base: str, status_code: int, path: str | None = None
    ) -> None:
        self.base = base
        self.status_code = status_code
        self.path = path
        detail = f"bucket request failed with HTTP {status_code} from {base}"
        if path is not None:
            detail = f"{detail} for {path}"
        super().__init__(detail)


class SnapshotDriftError(Exception):
    """Served object no longer matches the pinned snapshot xet hash."""

    def __init__(
        self, *, path: str, expected_xet_hash: str, actual_etag: str
    ) -> None:
        self.path = path
        self.expected_xet_hash = expected_xet_hash
        self.actual_etag = actual_etag
        super().__init__(
            f"snapshot drift for {path}: expected xet_hash "
            f"{expected_xet_hash!r}, got ETag {actual_etag!r}"
        )


def _normalize_etag(value: str) -> str:
    tag = value.strip()
    if tag.startswith("W/"):
        tag = tag[2:].strip()
    if len(tag) >= 2 and tag.startswith('"') and tag.endswith('"'):
        tag = tag[1:-1]
    return tag


def _parse_content_range_start(header: str | None) -> int | None:
    if not header:
        return None
    match = _CONTENT_RANGE_RE.match(header)
    if match is None:
        return None
    return int(match.group(1))


class _ResumableStream:
    """Response proxy that reconnects mid-body drops with a Range request."""

    def __init__(
        self,
        response: httpx.Response,
        *,
        reopen: Callable[[int], httpx.Response],
        path: str,
    ) -> None:
        self._response = response
        self._reopen = reopen
        self._path = path
        self._offset = 0
        self._closed = False

    def __getattr__(self, name: str):
        return getattr(self._response, name)

    def close(self) -> None:
        self._closed = True
        self._response.close()

    def iter_bytes(self, *args, **kwargs) -> Iterator[bytes]:
        delays = _STREAM_RETRY_DELAYS_S
        failures = 0
        bytes_since_failure = 0
        skip = 0
        while True:
            try:
                for chunk in self._response.iter_bytes(*args, **kwargs):
                    if not chunk:
                        continue
                    if skip:
                        if len(chunk) <= skip:
                            skip -= len(chunk)
                            continue
                        chunk = chunk[skip:]
                        skip = 0
                    bytes_since_failure += len(chunk)
                    if bytes_since_failure >= _STREAM_PROGRESS_RESET_BYTES:
                        failures = 0
                        bytes_since_failure = 0
                    self._offset += len(chunk)
                    yield chunk
                return
            except httpx.TransportError as exc:
                last_error = exc
                self._response.close()
                if self._closed:
                    raise
                while True:
                    if failures >= len(delays):
                        raise last_error
                    delay = delays[failures]
                    failures += 1
                    if delay > 0:
                        time.sleep(delay)
                    try:
                        self._response = self._reopen(self._offset)
                        skip = (
                            self._offset
                            if self._response.status_code == 200
                            else 0
                        )
                        bytes_since_failure = 0
                        break
                    except httpx.TransportError as reopen_error:
                        last_error = reopen_error


def _parse_next_link(header: str | None) -> str | None:
    if not header:
        return None
    for match in _LINK_SEGMENT_RE.finditer(header):
        href, params = match.groups()
        if _NEXT_REL_RE.search(params):
            return href.strip()
    return None


class BucketClient:
    """List and stream files from a public Hugging Face bucket with mirror fallback."""

    def __init__(
        self,
        repo_id: str,
        bases: Sequence[str] = DEFAULT_BASES,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        if not repo_id:
            raise ValueError("repo_id must not be empty")
        normalized_bases = tuple(base.rstrip("/") for base in bases)
        if not normalized_bases or not all(normalized_bases):
            raise ValueError("at least one non-empty base URL is required")
        self.repo_id = repo_id
        self.bases = normalized_bases
        self.active_base: str | None = None
        self._timeout = timeout
        self._owns_client = client is None
        # No auth headers are ever attached: the bucket is public.
        self._client = (
            client
            if client is not None
            else httpx.Client(timeout=timeout, follow_redirects=True)
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def resolve_path(self, path: str, base: str | None = None) -> str:
        chosen = (base if base is not None else self.bases[0]).rstrip("/")
        return f"{chosen}/buckets/{self.repo_id}/resolve/{quote(path)}"

    def _send_with_fallback(
        self,
        build_url: Callable[[str], str],
        *,
        stream: bool,
        label: str,
        headers: Mapping[str, str] | None = None,
        bases: Sequence[str] | None = None,
    ) -> tuple[httpx.Response, str]:
        last_error: Exception | None = None
        for base in bases if bases is not None else self.bases:
            url = build_url(base)
            request = self._client.build_request(
                "GET", url, headers=headers, timeout=self._timeout
            )
            try:
                response = self._client.send(
                    request, stream=stream, follow_redirects=True
                )
            except httpx.TransportError as exc:
                logger.debug(
                    "bucket transport error for %s via %s: %s",
                    label,
                    base,
                    type(exc).__name__,
                )
                last_error = exc
                continue
            if response.status_code >= 500:
                logger.debug(
                    "bucket HTTP %s for %s via %s",
                    response.status_code,
                    label,
                    base,
                )
                last_error = BucketHTTPError(
                    base=base, status_code=response.status_code, path=label
                )
                response.close()
                continue
            if response.status_code >= 400:
                status = response.status_code
                response.close()
                raise BucketHTTPError(base=base, status_code=status, path=label)
            return response, base
        if last_error is not None:
            raise last_error
        raise BucketHTTPError(base="", status_code=0, path=label)

    def list_tree(self) -> list[TreeEntry]:
        tree_path = (
            f"/api/buckets/{self.repo_id}/tree"
            "?limit=1000&recursive=true&sort=path"
        )
        entries: list[TreeEntry] = []
        next_target: str | None = None
        seen: set[str] = set()

        while True:
            if next_target is None:
                target = tree_path
                response, base = self._send_with_fallback(
                    lambda base: f"{base}{tree_path}",
                    stream=False,
                    label=tree_path,
                )
            else:
                target = next_target
                response, base = self._send_with_fallback(
                    lambda base: f"{base}{target}",
                    stream=False,
                    label=target,
                )
            self.active_base = base

            try:
                payload = response.json()
                link_header = response.headers.get("link")
                response_url = str(response.url)
            finally:
                response.close()

            if not isinstance(payload, list):
                raise ValueError(
                    "unexpected bucket tree payload type: "
                    f"{type(payload).__name__}"
                )
            for item in payload:
                if item.get("type") != "file":
                    continue
                entries.append(
                    TreeEntry(
                        path=item["path"],
                        size=int(item["size"]),
                        xet_hash=item["xetHash"],
                        uploaded_at=item.get("uploadedAt"),
                    )
                )

            next_href = _parse_next_link(link_header)
            if next_href is None:
                break
            resolved = urljoin(response_url, next_href)
            parts = urlsplit(resolved)
            next_target = urlunsplit(("", "", parts.path, parts.query, ""))
            if not next_target.startswith("/"):
                next_target = f"/{next_target}"
            if next_target in seen:
                raise ValueError(f"bucket tree pagination loop at {next_target}")
            seen.add(next_target)

        return entries

    @contextmanager
    def open_stream(
        self,
        path: str,
        expected: SourceFileRef | None = None,
    ) -> Iterator[httpx.Response]:
        response, base = self._send_with_fallback(
            lambda base: self.resolve_path(path, base=base),
            stream=True,
            label=path,
            headers=_STREAM_HEADERS,
        )
        pinned_etag = response.headers.get("etag")

        def reopen(offset: int) -> httpx.Response:
            url = self.resolve_path(path, base=base)
            headers = dict(_STREAM_HEADERS)
            headers["Range"] = f"bytes={offset}-"
            resumed, _ = self._send_with_fallback(
                lambda _base: url,
                stream=True,
                label=path,
                headers=headers,
                bases=(base,),
            )
            try:
                if expected is not None:
                    etag = resumed.headers.get("etag")
                    if etag is not None and _normalize_etag(etag) != expected.xet_hash:
                        raise SnapshotDriftError(
                            path=path,
                            expected_xet_hash=expected.xet_hash,
                            actual_etag=etag,
                        )
                elif pinned_etag is not None:
                    etag = resumed.headers.get("etag")
                    if etag is None or _normalize_etag(etag) != _normalize_etag(pinned_etag):
                        raise SnapshotDriftError(
                            path=path,
                            expected_xet_hash=_normalize_etag(pinned_etag),
                            actual_etag=etag or "",
                        )
                if resumed.status_code == 206:
                    start = _parse_content_range_start(
                        resumed.headers.get("content-range")
                    )
                    if start != offset:
                        raise ValueError(
                            f"unexpected Content-Range for {path}: "
                            f"{resumed.headers.get('content-range')!r} "
                            f"(wanted offset {offset})"
                        )
                elif resumed.status_code != 200:
                    raise ValueError(
                        f"unexpected resume status {resumed.status_code} for {path}"
                    )
            except Exception:
                resumed.close()
                raise
            return resumed

        stream = _ResumableStream(response, reopen=reopen, path=path)
        try:
            if expected is not None:
                etag = response.headers.get("etag")
                if etag is not None:
                    normalized = _normalize_etag(etag)
                    # A missing ETag is allowed, but a present header that
                    # normalizes to empty still differs from the pinned hash.
                    if normalized != expected.xet_hash:
                        raise SnapshotDriftError(
                            path=path,
                            expected_xet_hash=expected.xet_hash,
                            actual_etag=etag,
                        )
            self.active_base = base
            yield stream
        finally:
            stream.close()


def build_snapshot(
    client: BucketClient,
    registry: Registry,
    path: str | Path = "snapshot.json",
) -> dict:
    entries = client.list_tree()
    refs = registry.resolve(entries)
    files = [asdict(ref) for ref in refs]
    files.sort(key=lambda item: (item["source_id"], item["path"]))
    snapshot = {
        "repo_id": client.repo_id,
        "listed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return snapshot
