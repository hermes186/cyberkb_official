"""Shared test helpers: a local, network-free ThreadingHTTPServer fixture."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Iterator
from urllib.parse import urlsplit

import pytest


@dataclass(frozen=True)
class RecordedRequest:
    method: str
    target: str
    path: str
    query: str
    headers: dict[str, str]


@dataclass(frozen=True)
class HttpResponse:
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""


RouteResult = HttpResponse | tuple[int, dict[str, str], bytes]
RouteHandler = Callable[[RecordedRequest], RouteResult]


class LocalHTTPServer:
    """In-process HTTP server bound to an ephemeral localhost port."""

    def __init__(self) -> None:
        self._routes: dict[str, RouteHandler] = {}
        self._requests: list[RecordedRequest] = []
        self._lock = threading.Lock()
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def handle_one_request(self) -> None:
                try:
                    super().handle_one_request()
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    ConnectionAbortedError,
                ):
                    # Expected when a client drops a stream early.
                    self.close_connection = True

            def do_GET(self) -> None:  # noqa: N802 - stdlib naming
                parsed = urlsplit(self.path)
                recorded = RecordedRequest(
                    method="GET",
                    target=self.path,
                    path=parsed.path,
                    query=parsed.query,
                    headers={
                        key.lower(): value for key, value in self.headers.items()
                    },
                )
                with owner._lock:
                    owner._requests.append(recorded)
                    handler = owner._routes.get(parsed.path)
                if handler is None:
                    response = HttpResponse(status=404, body=b"not found")
                else:
                    try:
                        result = handler(recorded)
                    except Exception:
                        response = HttpResponse(status=500, body=b"handler error")
                    else:
                        if isinstance(result, HttpResponse):
                            response = result
                        else:
                            status, headers, body = result
                            response = HttpResponse(
                                status=status, headers=dict(headers), body=body
                            )
                try:
                    self.send_response(response.status)
                    for name, value in response.headers.items():
                        self.send_header(name, value)
                    self.send_header("Content-Length", str(len(response.body)))
                    self.end_headers()
                    if response.body and self.command != "HEAD":
                        self.wfile.write(response.body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    # The client intentionally closed the stream early
                    # (for example on ETag drift) without reading the body.
                    return

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self._thread.start()
        host, port = self._httpd.server_address[:2]
        self.base_url = f"http://{host}:{port}"

    @property
    def requests(self) -> list[RecordedRequest]:
        with self._lock:
            return list(self._requests)

    def route(self, path: str, handler: RouteHandler) -> None:
        with self._lock:
            self._routes[path] = handler

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def http_server() -> Iterator[Callable[[], LocalHTTPServer]]:
    """Factory fixture yielding started local HTTP servers, torn down on exit."""

    servers: list[LocalHTTPServer] = []

    def _start() -> LocalHTTPServer:
        server = LocalHTTPServer()
        servers.append(server)
        return server

    yield _start
    for server in servers:
        server.close()
