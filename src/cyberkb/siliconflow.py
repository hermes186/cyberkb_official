"""SiliconFlow embedding/rerank client with free/Pro routing, pacing and billing."""

from __future__ import annotations

import base64
import binascii
import logging
import math
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Literal, Sequence

import httpx
import numpy as np

from cyberkb.config import Settings

logger = logging.getLogger(__name__)

SILICONFLOW_BASE = "https://api.siliconflow.cn/v1"

FREE_EMBED_MODEL = "BAAI/bge-m3"
PRO_EMBED_MODEL = "Pro/BAAI/bge-m3"
FREE_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
PRO_RERANK_MODEL = "Pro/BAAI/bge-reranker-v2-m3"

PRICE_CNY_PER_M: dict[str, float] = {
    "BAAI/bge-m3": 0.0,
    "Pro/BAAI/bge-m3": 0.07,
    "BAAI/bge-reranker-v2-m3": 0.0,
    "Pro/BAAI/bge-reranker-v2-m3": 0.07,
}

_MAX_EMBED_BATCH = 64
_MAX_ERROR_MESSAGE_CHARS = 200
_PRO_QUOTA_SKIP_S = 3600.0
_INGEST_PRO_429_COOLDOWN_S = 65.0
_INGEST_PRO_TRANSIENT_COOLDOWN_S = 15.0
_QUERY_PRO_429_SKIP_S = 60.0
_QUERY_FREE_429_SKIP_S = 60.0
_QUOTA_ERROR_CODES = frozenset({"30001", "30002"})
_QUOTA_ERROR_RE = re.compile(
    r"insufficient|balance|quota|credit|payment|billing|余额|欠费|额度",
    re.IGNORECASE,
)

_SECRET_PATTERNS = (
    (re.compile(r"sk-[A-Za-z0-9_\-]{4,}"), "[REDACTED]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"), "Bearer [REDACTED]"),
    (
        re.compile(
            r"(?i)(api[_-]?key|authorization|access[_-]?token)\s*[:=]\s*[^\s,;]+"
        ),
        r"\1=[REDACTED]",
    ),
)


def _sanitize_message(message: str, secrets: Sequence[str] = ()) -> str:
    """Truncate and redact a provider error message for logs/exceptions."""

    text = str(message)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text[:_MAX_ERROR_MESSAGE_CHARS]


class SiliconFlowError(Exception):
    """Provider error with a sanitized message (never headers or bodies)."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        secrets: Sequence[str] = (),
        retry_after: float | None = None,
    ) -> None:
        self.status = int(status)
        self.code = str(code or "")
        self.message = _sanitize_message(message, secrets)
        self.retry_after = retry_after
        super().__init__(
            f"SiliconFlow error {self.status} ({self.code}): {self.message}"
        )


class ProviderConfigError(Exception):
    """Non-retryable provider configuration or request error."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str = "",
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


class ProviderUnavailable(Exception):
    """Base class for exhausted provider failures."""


class EmbeddingUnavailable(ProviderUnavailable):
    """Embedding request failed after all allowed attempts."""


class RerankUnavailable(ProviderUnavailable):
    """Rerank request failed after all allowed attempts."""


class ProtocolError(Exception):
    """Provider response violated the expected wire protocol."""


class _TransportFailure(Exception):
    """Internal marker for timeout/network failures without leaking details."""

    def __init__(self, kind: Literal["timeout", "network"]) -> None:
        self.kind = kind
        super().__init__(kind)


@dataclass
class Usage:
    model: str
    input_tokens: int
    requests: int
    cost_cny: float


@dataclass(frozen=True)
class LedgerSnapshot:
    by_model: dict[str, Usage]
    total_cost_cny: float
    total_input_tokens: int
    total_requests: int


class CostLedger:
    """Thread-safe per-model token and cost accumulator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._usage: dict[str, Usage] = {}
        self._total_cost = 0.0
        self._total_tokens = 0
        self._total_requests = 0

    def add(self, model: str, tokens: int) -> Usage:
        token_count = max(0, int(tokens))
        price = PRICE_CNY_PER_M.get(model, 0.0)
        cost = token_count / 1_000_000 * price
        with self._lock:
            current = self._usage.get(model)
            if current is None:
                current = Usage(
                    model=model,
                    input_tokens=0,
                    requests=0,
                    cost_cny=0.0,
                )
                self._usage[model] = current
            current.input_tokens += token_count
            current.requests += 1
            current.cost_cny += cost
            self._total_cost += cost
            self._total_tokens += token_count
            self._total_requests += 1
            return Usage(
                model=model,
                input_tokens=token_count,
                requests=1,
                cost_cny=cost,
            )

    def snapshot(self) -> LedgerSnapshot:
        with self._lock:
            by_model = {
                model: Usage(
                    model=usage.model,
                    input_tokens=usage.input_tokens,
                    requests=usage.requests,
                    cost_cny=usage.cost_cny,
                )
                for model, usage in self._usage.items()
            }
            return LedgerSnapshot(
                by_model=by_model,
                total_cost_cny=self._total_cost,
                total_input_tokens=self._total_tokens,
                total_requests=self._total_requests,
            )


class TokenBucket:
    """Token bucket paced in tokens per minute with injectable time functions."""

    def __init__(
        self,
        rate_per_min: float,
        capacity: float = 24_000,
        clock=time.monotonic,
        sleep=time.sleep,
    ) -> None:
        if rate_per_min <= 0:
            raise ValueError("rate_per_min must be positive")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._rate = float(rate_per_min)
        self._capacity = float(capacity)
        self._clock = clock
        self._sleep = sleep
        self._tokens = float(capacity)
        self._last = float(clock())
        self._lock = threading.Lock()

    @property
    def rate_per_min(self) -> float:
        return self._rate

    @property
    def capacity(self) -> float:
        return self._capacity

    def _refill_locked(self) -> None:
        now = float(self._clock())
        elapsed = now - self._last
        if elapsed > 0:
            self._tokens = min(
                self._capacity,
                self._tokens + elapsed * self._rate / 60.0,
            )
            self._last = now

    def acquire(self, est_tokens: float) -> float:
        """Block until est_tokens are available, then deduct them."""

        need = min(max(float(est_tokens), 0.0), self._capacity)
        if need <= 0:
            return 0.0
        slept = 0.0
        while True:
            with self._lock:
                self._refill_locked()
                if self._tokens >= need:
                    self._tokens -= need
                    return slept
                deficit = need - self._tokens
                wait = deficit * 60.0 / self._rate
            self._sleep(wait)
            slept += wait

    def reconcile(self, est_tokens: float, actual_tokens: float) -> None:
        """Adjust the balance by (estimate - actual), clamped to [0, capacity]."""

        with self._lock:
            self._refill_locked()
            delta = float(est_tokens) - float(actual_tokens)
            self._tokens = min(self._capacity, max(0.0, self._tokens + delta))

    def set_rate(self, rate_per_min: float) -> None:
        if rate_per_min <= 0:
            raise ValueError("rate_per_min must be positive")
        with self._lock:
            self._refill_locked()
            self._rate = float(rate_per_min)


@dataclass(frozen=True)
class EmbedResult:
    vectors: np.ndarray
    usage: Usage
    model: str
    fallback_used: bool


@dataclass(frozen=True)
class RerankItem:
    index: int
    score: float


@dataclass(frozen=True)
class RerankResult:
    items: list[RerankItem]
    usage: Usage
    model: str
    fallback_used: bool


def _parse_retry_after(
    value: str | None,
    *,
    now_wall: datetime | None = None,
) -> float | None:
    """Parse Retry-After as integer/float seconds or an HTTP-date."""

    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        pass
    else:
        if not math.isfinite(seconds):
            return None
        return max(0.0, seconds)
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    now = now_wall or datetime.now(timezone.utc)
    return max(0.0, (parsed - now).total_seconds())


def _estimate_tokens(texts: Sequence[str]) -> int:
    chars = sum(len(text) for text in texts)
    return max(1, chars // 4)


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _extract_embed_tokens(payload: dict) -> int:
    usage = payload.get("usage")
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "input_tokens", "total_tokens"):
            value = _as_int(usage.get(key))
            if value is not None:
                return max(0, value)
    return 0


def _extract_rerank_tokens(payload: dict) -> int:
    meta = payload.get("meta")
    if isinstance(meta, dict):
        tokens = meta.get("tokens")
        if isinstance(tokens, dict):
            value = _as_int(tokens.get("input_tokens"))
            if value is not None:
                return max(0, value)
    return 0


def _parse_error_body(response: httpx.Response) -> tuple[str, str]:
    code = ""
    message = ""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            raw_code = error.get("code", error.get("type", ""))
            if raw_code is not None:
                code = str(raw_code)
            raw_message = error.get("message", "")
            if raw_message is not None:
                message = str(raw_message)
        if not message:
            raw_message = payload.get("message", "")
            if raw_message is not None:
                message = str(raw_message)
        if not code:
            raw_code = payload.get("code", "")
            if raw_code is not None:
                code = str(raw_code)
    if not message:
        message = response.reason_phrase or f"HTTP {response.status_code}"
    if not code:
        code = f"http_{response.status_code}"
    return code, message


def _decode_embedding(
    response: httpx.Response,
    expected_count: int,
    dim: int,
) -> tuple[np.ndarray, int]:
    try:
        payload = response.json()
    except ValueError:
        raise ProtocolError("embedding response is not valid JSON") from None
    if not isinstance(payload, dict):
        raise ProtocolError("embedding response must be an object")
    data = payload.get("data")
    if not isinstance(data, list):
        raise ProtocolError("embedding response missing data list")
    if len(data) != expected_count:
        raise ProtocolError(
            f"embedding response returned {len(data)} vectors for "
            f"{expected_count} inputs"
        )

    expected_bytes = dim * 4
    indexed: dict[int, str] = {}
    for item in data:
        if not isinstance(item, dict):
            raise ProtocolError("embedding item must be an object")
        index = item.get("index")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < expected_count
        ):
            raise ProtocolError("embedding item has invalid index")
        if index in indexed:
            raise ProtocolError("embedding response has duplicate index")
        embedding = item.get("embedding")
        if not isinstance(embedding, str):
            raise ProtocolError("embedding item missing base64 string")
        indexed[index] = embedding
    if set(indexed) != set(range(expected_count)):
        raise ProtocolError("embedding response indices are incomplete")

    rows: list[np.ndarray] = []
    for index in range(expected_count):
        try:
            raw = base64.b64decode(indexed[index], validate=True)
        except (binascii.Error, ValueError):
            raise ProtocolError("embedding is not valid base64") from None
        if len(raw) != expected_bytes:
            raise ProtocolError(
                f"embedding must decode to {expected_bytes} bytes, got {len(raw)}"
            )
        vector = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        if vector.shape != (dim,) or not np.isfinite(vector).all():
            raise ProtocolError("embedding contains non-finite values")
        norm = float(np.linalg.norm(vector.astype(np.float64)))
        if not math.isfinite(norm) or norm == 0.0:
            raise ProtocolError("embedding has zero or non-finite norm")
        normalized = (vector.astype(np.float64) / norm).astype(np.float32)
        rows.append(normalized)

    if rows:
        matrix = np.stack(rows).astype(np.float32, copy=False)
    else:
        matrix = np.empty((0, dim), dtype=np.float32)
    return matrix, _extract_embed_tokens(payload)


def _parse_rerank_response(
    response: httpx.Response,
    document_count: int,
    top_n: int,
) -> tuple[list[RerankItem], int]:
    try:
        payload = response.json()
    except ValueError:
        raise ProtocolError("rerank response is not valid JSON") from None
    if not isinstance(payload, dict):
        raise ProtocolError("rerank response must be an object")
    results = payload.get("results")
    if not isinstance(results, list):
        raise ProtocolError("rerank response missing results list")

    items: list[RerankItem] = []
    seen: set[int] = set()
    for item in results:
        if not isinstance(item, dict):
            raise ProtocolError("rerank result must be an object")
        index = item.get("index")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < document_count
        ):
            raise ProtocolError("rerank result index out of range")
        if index in seen:
            raise ProtocolError("rerank response has duplicate index")
        seen.add(index)
        raw_score = item.get("relevance_score", item.get("score"))
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise ProtocolError("rerank result missing numeric score")
        score = float(raw_score)
        if not math.isfinite(score):
            raise ProtocolError("rerank score is not finite")
        items.append(RerankItem(index=index, score=score))
    items.sort(key=lambda entry: entry.score, reverse=True)
    return items[:top_n], _extract_rerank_tokens(payload)


def _is_retryable_status(status: int) -> bool:
    return status in (408, 429) or 500 <= status <= 599


def _is_quota_exhausted(exc: BaseException) -> bool:
    """Detect account-level quota/balance exhaustion on a Pro model call."""

    if not isinstance(exc, SiliconFlowError):
        return False
    if exc.status in (402, 403):
        return True
    if str(exc.code) in _QUOTA_ERROR_CODES:
        return True
    return bool(_QUOTA_ERROR_RE.search(exc.message or ""))


def _describe_error(exc: BaseException | None) -> str:
    if isinstance(exc, SiliconFlowError):
        return f"status={exc.status} code={exc.code} message={exc.message}"
    if isinstance(exc, _TransportFailure):
        return exc.kind
    return type(exc).__name__ if exc is not None else "unknown"


class ModelRouter:
    """Routes embedding/rerank calls: Pro first, free fallback when Pro fails."""

    # Pro is primary; free is the no-cost fallback when Pro rate-limits,
    # errors, or reports exhausted account quota/balance.

    def __init__(
        self,
        api_key: str,
        settings: Settings,
        *,
        mode: Literal["ingest", "query"],
        transport: httpx.BaseTransport | None = None,
        clock=time.monotonic,
        sleep=time.sleep,
        ledger: CostLedger | None = None,
    ) -> None:
        if mode not in ("ingest", "query"):
            raise ValueError(f"unsupported router mode: {mode!r}")
        self._api_key = api_key
        self._settings = settings
        self._mode = mode
        self._clock = clock
        self._sleep = sleep
        self._ledger = ledger if ledger is not None else CostLedger()
        self._pro_skip_until: dict[str, float] = {"embed": 0.0, "rerank": 0.0}
        self._free_skip_until: dict[str, float] = {"embed": 0.0, "rerank": 0.0}
        self._pro_quota_until: float = 0.0
        self._bucket: TokenBucket | None = None
        if mode == "ingest":
            self._bucket = TokenBucket(
                settings.pro_tpm,
                clock=clock,
                sleep=sleep,
            )
        default_timeout = (
            settings.ingest_timeout_s
            if mode == "ingest"
            else max(settings.query_embed_timeout_s, settings.query_rerank_timeout_s)
        )
        self._client = httpx.Client(
            base_url=SILICONFLOW_BASE + "/",
            transport=transport,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(default_timeout),
        )

    @property
    def ledger(self) -> CostLedger:
        return self._ledger

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ModelRouter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _request(
        self,
        stage: str,
        payload: dict,
        timeout: float,
        *,
        model: str,
    ) -> httpx.Response:
        path = "embeddings" if stage == "embed" else "rerank"
        started = self._clock()
        try:
            response = self._client.post(path, json=payload, timeout=timeout)
        except httpx.TimeoutException:
            elapsed = max(0.0, self._clock() - started)
            logger.warning(
                "siliconflow stage=%s model=%s status=timeout elapsed=%.3fs tokens=0",
                stage,
                model,
                elapsed,
            )
            raise _TransportFailure("timeout") from None
        except httpx.HTTPError:
            elapsed = max(0.0, self._clock() - started)
            logger.warning(
                "siliconflow stage=%s model=%s status=network_error elapsed=%.3fs tokens=0",
                stage,
                model,
                elapsed,
            )
            raise _TransportFailure("network") from None
        if not 200 <= response.status_code < 300:
            code, message = _parse_error_body(response)
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            elapsed = max(0.0, self._clock() - started)
            logger.warning(
                "siliconflow stage=%s model=%s status=%d elapsed=%.3fs tokens=0",
                stage,
                model,
                response.status_code,
                elapsed,
            )
            raise SiliconFlowError(
                response.status_code,
                code,
                message,
                secrets=(self._api_key,),
                retry_after=retry_after,
            )
        return response

    def _call_embed_once(
        self,
        model: str,
        texts: list[str],
        *,
        timeout: float,
        rate_per_min: float,
    ) -> EmbedResult:
        payload = {
            "model": model,
            "input": list(texts),
            "encoding_format": "base64",
        }
        estimate = float(_estimate_tokens(texts))
        if self._bucket is not None:
            estimate = min(estimate, self._bucket.capacity)
            self._bucket.set_rate(rate_per_min)
            self._bucket.acquire(estimate)
        started = self._clock()
        response = self._request("embed", payload, timeout, model=model)
        vectors, tokens = _decode_embedding(
            response,
            len(texts),
            self._settings.embed_dim,
        )
        if self._bucket is not None:
            self._bucket.reconcile(estimate, tokens)
        usage = self._ledger.add(model, tokens)
        elapsed = max(0.0, self._clock() - started)
        logger.info(
            "siliconflow stage=embed model=%s status=%d elapsed=%.3fs tokens=%d",
            model,
            response.status_code,
            elapsed,
            tokens,
        )
        return EmbedResult(
            vectors=vectors,
            usage=usage,
            model=model,
            fallback_used=False,
        )

    def _call_rerank_once(
        self,
        model: str,
        query: str,
        documents: list[str],
        top_n: int,
        *,
        timeout: float,
        rate_per_min: float,
    ) -> RerankResult:
        payload = {
            "model": model,
            "query": query,
            "documents": list(documents),
            "top_n": top_n,
            "return_documents": False,
        }
        estimate = float(_estimate_tokens([query, *documents]))
        if self._bucket is not None:
            estimate = min(estimate, self._bucket.capacity)
            self._bucket.set_rate(rate_per_min)
            self._bucket.acquire(estimate)
        started = self._clock()
        response = self._request("rerank", payload, timeout, model=model)
        items, tokens = _parse_rerank_response(
            response,
            len(documents),
            top_n,
        )
        if self._bucket is not None:
            self._bucket.reconcile(estimate, tokens)
        usage = self._ledger.add(model, tokens)
        elapsed = max(0.0, self._clock() - started)
        logger.info(
            "siliconflow stage=rerank model=%s status=%d elapsed=%.3fs tokens=%d",
            model,
            response.status_code,
            elapsed,
            tokens,
        )
        return RerankResult(
            items=items,
            usage=usage,
            model=model,
            fallback_used=False,
        )

    @staticmethod
    def _check_config_error(
        exc: BaseException,
        capability: str,
        *,
        allow_quota: bool = False,
    ) -> None:
        if isinstance(exc, SiliconFlowError) and not _is_retryable_status(exc.status):
            if allow_quota and _is_quota_exhausted(exc):
                return
            raise ProviderConfigError(
                f"SiliconFlow {capability} request failed: "
                f"status={exc.status} code={exc.code} message={exc.message}",
                status=exc.status,
                code=exc.code,
            ) from None

    def _record_pro_quota(self) -> None:
        self._pro_quota_until = max(
            self._pro_quota_until,
            self._clock() + _PRO_QUOTA_SKIP_S,
        )

    def _record_ingest_pro_failure(
        self,
        capability: str,
        exc: BaseException,
    ) -> None:
        if _is_quota_exhausted(exc):
            self._record_pro_quota()
            return
        if isinstance(exc, SiliconFlowError) and exc.status == 429:
            if exc.retry_after is not None:
                cooldown = max(_INGEST_PRO_429_COOLDOWN_S, exc.retry_after)
            else:
                cooldown = _INGEST_PRO_429_COOLDOWN_S
        else:
            cooldown = _INGEST_PRO_TRANSIENT_COOLDOWN_S
        self._pro_skip_until[capability] = max(
            self._pro_skip_until[capability],
            self._clock() + cooldown,
        )

    def _record_query_pro_failure(
        self,
        capability: str,
        exc: BaseException,
    ) -> None:
        if _is_quota_exhausted(exc):
            self._record_pro_quota()
            return
        if isinstance(exc, SiliconFlowError) and exc.status == 429:
            self._pro_skip_until[capability] = max(
                self._pro_skip_until[capability],
                self._clock() + _QUERY_PRO_429_SKIP_S,
            )

    def _ingest_with_fallback(
        self,
        *,
        capability: str,
        call_pro,
        call_free,
        unavailable_cls: type[ProviderUnavailable],
    ):
        now = self._clock()
        if (
            now >= self._pro_quota_until
            and now >= self._pro_skip_until[capability]
        ):
            try:
                return call_pro()
            except (SiliconFlowError, _TransportFailure) as exc:
                self._check_config_error(exc, capability, allow_quota=True)
                self._record_ingest_pro_failure(capability, exc)

        try:
            return call_free()
        except (SiliconFlowError, _TransportFailure) as exc:
            self._check_config_error(exc, capability)
            raise unavailable_cls(
                f"{capability} provider unavailable: {_describe_error(exc)}"
            ) from None

    def _query_with_fallback(
        self,
        *,
        capability: str,
        call_pro,
        call_free,
        unavailable_cls: type[ProviderUnavailable],
    ):
        now = self._clock()
        if (
            now >= self._pro_quota_until
            and now >= self._pro_skip_until[capability]
        ):
            try:
                return call_pro()
            except (SiliconFlowError, _TransportFailure) as exc:
                self._check_config_error(exc, capability, allow_quota=True)
                self._record_query_pro_failure(capability, exc)

        now = self._clock()
        if now >= self._free_skip_until[capability]:
            try:
                return call_free()
            except (SiliconFlowError, _TransportFailure) as exc:
                self._check_config_error(exc, capability)
                if isinstance(exc, SiliconFlowError) and exc.status == 429:
                    self._free_skip_until[capability] = (
                        now + _QUERY_FREE_429_SKIP_S
                    )
                raise unavailable_cls(
                    f"{capability} provider unavailable: {_describe_error(exc)}"
                ) from None
        raise unavailable_cls(f"{capability} provider unavailable: no model left")

    def embed(self, texts: Sequence[str]) -> EmbedResult:
        items = list(texts)
        if not items:
            raise ValueError("texts must not be empty")
        if len(items) > _MAX_EMBED_BATCH:
            raise ValueError(
                f"embed accepts at most {_MAX_EMBED_BATCH} texts per call"
            )
        if self._mode == "ingest":
            return self._embed_ingest(items)
        return self._embed_query(items)

    def _embed_ingest(self, texts: list[str]) -> EmbedResult:
        settings = self._settings

        def call_pro() -> EmbedResult:
            return self._call_embed_once(
                settings.pro_embed_model,
                texts,
                timeout=settings.ingest_timeout_s,
                rate_per_min=settings.pro_tpm,
            )

        def call_free() -> EmbedResult:
            result = self._call_embed_once(
                settings.free_embed_model,
                texts,
                timeout=settings.ingest_timeout_s,
                rate_per_min=settings.free_tpm,
            )
            return EmbedResult(
                vectors=result.vectors,
                usage=result.usage,
                model=result.model,
                fallback_used=True,
            )

        return self._ingest_with_fallback(
            capability="embed",
            call_pro=call_pro,
            call_free=call_free,
            unavailable_cls=EmbeddingUnavailable,
        )

    def _embed_query(self, texts: list[str]) -> EmbedResult:
        settings = self._settings

        def call_pro() -> EmbedResult:
            return self._call_embed_once(
                settings.pro_embed_model,
                texts,
                timeout=settings.query_embed_timeout_s,
                rate_per_min=settings.pro_tpm,
            )

        def call_free() -> EmbedResult:
            result = self._call_embed_once(
                settings.free_embed_model,
                texts,
                timeout=settings.query_embed_timeout_s,
                rate_per_min=settings.free_tpm,
            )
            return EmbedResult(
                vectors=result.vectors,
                usage=result.usage,
                model=result.model,
                fallback_used=True,
            )

        return self._query_with_fallback(
            capability="embed",
            call_pro=call_pro,
            call_free=call_free,
            unavailable_cls=EmbeddingUnavailable,
        )

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> RerankResult:
        docs = list(documents)
        if (
            isinstance(top_n, bool)
            or not isinstance(top_n, int)
            or not 1 <= top_n <= len(docs)
        ):
            raise ValueError(
                f"top_n must be between 1 and len(documents) ({len(docs)})"
            )
        if self._mode == "ingest":
            return self._rerank_ingest(query, docs, top_n)
        return self._rerank_query(query, docs, top_n)

    def _rerank_ingest(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> RerankResult:
        settings = self._settings

        def call_pro() -> RerankResult:
            return self._call_rerank_once(
                settings.pro_rerank_model,
                query,
                documents,
                top_n,
                timeout=settings.ingest_timeout_s,
                rate_per_min=settings.pro_tpm,
            )

        def call_free() -> RerankResult:
            result = self._call_rerank_once(
                settings.free_rerank_model,
                query,
                documents,
                top_n,
                timeout=settings.ingest_timeout_s,
                rate_per_min=settings.free_tpm,
            )
            return RerankResult(
                items=result.items,
                usage=result.usage,
                model=result.model,
                fallback_used=True,
            )

        return self._ingest_with_fallback(
            capability="rerank",
            call_pro=call_pro,
            call_free=call_free,
            unavailable_cls=RerankUnavailable,
        )

    def _rerank_query(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> RerankResult:
        settings = self._settings

        def call_pro() -> RerankResult:
            return self._call_rerank_once(
                settings.pro_rerank_model,
                query,
                documents,
                top_n,
                timeout=settings.query_rerank_timeout_s,
                rate_per_min=settings.pro_tpm,
            )

        def call_free() -> RerankResult:
            result = self._call_rerank_once(
                settings.free_rerank_model,
                query,
                documents,
                top_n,
                timeout=settings.query_rerank_timeout_s,
                rate_per_min=settings.free_tpm,
            )
            return RerankResult(
                items=result.items,
                usage=result.usage,
                model=result.model,
                fallback_used=True,
            )

        return self._query_with_fallback(
            capability="rerank",
            call_pro=call_pro,
            call_free=call_free,
            unavailable_cls=RerankUnavailable,
        )
