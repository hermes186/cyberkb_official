"""Tests for the SiliconFlow Pro/free routing client."""

from __future__ import annotations

import base64
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import numpy as np
import pytest

from cyberkb.config import Settings
from cyberkb.siliconflow import (
    FREE_EMBED_MODEL,
    FREE_RERANK_MODEL,
    PRICE_CNY_PER_M,
    PRO_EMBED_MODEL,
    PRO_RERANK_MODEL,
    SILICONFLOW_BASE,
    CostLedger,
    EmbeddingUnavailable,
    ModelRouter,
    ProtocolError,
    ProviderConfigError,
    RerankItem,
    RerankUnavailable,
    SiliconFlowError,
    TokenBucket,
)

FAKE_KEY = "sk-fake-test-key-0000000000000000000000000001"


class FakeClock:
    """Deterministic monotonic clock whose sleep advances time."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.now += float(seconds)

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def _settings(**overrides) -> Settings:
    return Settings(mode="serve", siliconflow_api_key=FAKE_KEY, **overrides)


def _b64_vector(values) -> str:
    array = np.asarray(values, dtype="<f4")
    return base64.b64encode(array.tobytes()).decode("ascii")


def _embed_payload(
    vectors: list[np.ndarray],
    *,
    tokens: int = 10,
    reverse_data: bool = False,
) -> dict:
    data = [
        {"object": "embedding", "index": index, "embedding": _b64_vector(vector)}
        for index, vector in enumerate(vectors)
    ]
    if reverse_data:
        data.reverse()
    return {
        "object": "list",
        "data": data,
        "model": "ignored",
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }


def _rerank_payload(results: list[dict], *, tokens: int = 20) -> dict:
    return {
        "id": "rerank-1",
        "results": results,
        "meta": {"tokens": {"input_tokens": tokens}},
    }


def _unit_vector(scale: float = 1.0) -> np.ndarray:
    return np.full(1024, scale, dtype=np.float32)


def test_embed_request_shape_no_dimensions_base64_and_l2_norm():
    raw_vectors = [
        np.array([3.0, 4.0] + [0.0] * 1022, dtype=np.float64),
        np.ones(1024, dtype=np.float64),
    ]
    seen: list[tuple[httpx.Request, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request, body))
        return httpx.Response(
            200,
            json=_embed_payload(raw_vectors, tokens=7, reverse_data=True),
        )

    clock = FakeClock()
    ledger = CostLedger()
    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
        ledger=ledger,
    )
    result = router.embed(["alpha", "beta"])

    assert len(seen) == 1
    request, body = seen[0]
    assert request.method == "POST"
    assert str(request.url).startswith(SILICONFLOW_BASE)
    assert request.url.path == "/v1/embeddings"
    assert body == {
        "model": PRO_EMBED_MODEL,
        "input": ["alpha", "beta"],
        "encoding_format": "base64",
    }
    assert "dimensions" not in body

    assert result.vectors.dtype == np.float32
    assert result.vectors.shape == (2, 1024)
    norms = np.linalg.norm(result.vectors.astype(np.float64), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    expected_first = raw_vectors[0] / np.linalg.norm(raw_vectors[0])
    assert np.allclose(result.vectors[0], expected_first, atol=1e-6)
    expected_second = raw_vectors[1] / np.linalg.norm(raw_vectors[1])
    assert np.allclose(result.vectors[1], expected_second, atol=1e-6)

    assert result.usage.model == PRO_EMBED_MODEL
    assert result.usage.input_tokens == 7
    assert result.usage.requests == 1
    assert result.usage.cost_cny == pytest.approx(7 * 0.07 / 1_000_000)
    assert result.model == PRO_EMBED_MODEL
    assert result.fallback_used is False
    assert clock.sleeps == []
    router.close()


def test_embed_rejects_wrong_decoded_length():
    for decoded in (b"\x00" * 100, b"\x00" * 4097, b""):
        encoded = base64.b64encode(decoded).decode("ascii")
        payload = {
            "data": [{"index": 0, "embedding": encoded}],
            "usage": {"prompt_tokens": 1},
        }

        def handler(request: httpx.Request, payload=payload) -> httpx.Response:
            return httpx.Response(200, json=payload)

        router = ModelRouter(
            FAKE_KEY,
            _settings(),
            mode="query",
            transport=httpx.MockTransport(handler),
            clock=FakeClock().time,
            sleep=FakeClock().sleep,
        )
        with pytest.raises(ProtocolError):
            router.embed(["text"])
        router.close()


def test_embed_rejects_non_finite_and_zero_norm_vectors():
    bad_vectors = [
        np.array([float("nan")] + [0.0] * 1023),
        np.array([float("inf")] + [0.0] * 1023),
        np.zeros(1024),
    ]
    for vector in bad_vectors:
        payload = {
            "data": [{"index": 0, "embedding": _b64_vector(vector)}],
            "usage": {"prompt_tokens": 1},
        }

        def handler(request: httpx.Request, payload=payload) -> httpx.Response:
            return httpx.Response(200, json=payload)

        router = ModelRouter(
            FAKE_KEY,
            _settings(),
            mode="query",
            transport=httpx.MockTransport(handler),
            clock=FakeClock().time,
            sleep=FakeClock().sleep,
        )
        with pytest.raises(ProtocolError):
            router.embed(["text"])
        router.close()


def test_embed_rejects_more_than_64_texts_locally():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_embed_payload([_unit_vector()]))

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=FakeClock().time,
        sleep=FakeClock().sleep,
    )
    with pytest.raises(ValueError):
        router.embed(["t"] * 65)
    assert calls == 0
    router.close()


def test_ingest_pro_429_falls_back_to_free_and_cools_pro_65s():
    clock = FakeClock()
    ledger = CostLedger()
    models: list[str] = []
    state = {"pro_ok": False}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            if not state["pro_ok"]:
                return httpx.Response(429, json={"message": "rate limited"})
            return httpx.Response(
                200, json=_embed_payload([_unit_vector(2.0)], tokens=5)
            )
        return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=9))

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="ingest",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
        ledger=ledger,
    )

    first = router.embed(["one"])
    assert first.model == FREE_EMBED_MODEL
    assert first.fallback_used is True
    assert first.usage.input_tokens == 9
    assert first.usage.requests == 1
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL]
    assert clock.sleeps == []

    second = router.embed(["two"])
    assert second.model == FREE_EMBED_MODEL
    assert second.usage.input_tokens == 9
    assert second.usage.requests == 1
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL, FREE_EMBED_MODEL]

    clock.advance(64.9)
    router.embed(["three"])
    assert models[-1] == FREE_EMBED_MODEL

    clock.advance(0.1)  # exactly 65s after the 429: Pro is probed again
    state["pro_ok"] = True
    fourth = router.embed(["four"])
    assert fourth.model == PRO_EMBED_MODEL
    assert fourth.fallback_used is False
    assert models[-1] == PRO_EMBED_MODEL

    snapshot = ledger.snapshot()
    assert snapshot.by_model[PRO_EMBED_MODEL].input_tokens == 5
    assert snapshot.by_model[PRO_EMBED_MODEL].requests == 1
    assert snapshot.by_model[FREE_EMBED_MODEL].input_tokens == 27
    assert snapshot.by_model[FREE_EMBED_MODEL].requests == 3
    assert clock.sleeps == []
    router.close()


def test_ingest_double_failure_raises_sanitized_without_sleep():
    clock = FakeClock()
    models: list[str] = []
    ledger = CostLedger()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            return httpx.Response(
                503,
                json={"message": "pro down " + FAKE_KEY},
            )
        return httpx.Response(
            500,
            json={"message": "free exploded " + FAKE_KEY + " " + "x" * 300},
        )

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="ingest",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
        ledger=ledger,
    )
    with pytest.raises(EmbeddingUnavailable) as excinfo:
        router.embed(["hello"])

    exc = excinfo.value
    text = str(exc) + repr(exc) + repr(exc.args)
    assert FAKE_KEY not in text
    assert "Authorization" not in text
    assert "Bearer" not in text
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL]
    assert clock.sleeps == []
    assert ledger.snapshot().total_requests == 0
    router.close()


def test_ingest_pro_5xx_cools_for_15s_then_uses_free():
    clock = FakeClock()
    models: list[str] = []
    state = {"pro_ok": False}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            if not state["pro_ok"]:
                return httpx.Response(500, json={"message": "boom"})
            return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=3))
        return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=2))

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="ingest",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )

    first = router.embed(["a"])
    assert first.model == FREE_EMBED_MODEL
    assert first.fallback_used is True
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL]
    assert clock.sleeps == []

    clock.advance(14.9)
    second = router.embed(["b"])
    assert second.model == FREE_EMBED_MODEL
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL, FREE_EMBED_MODEL]

    clock.advance(0.1)
    state["pro_ok"] = True
    third = router.embed(["c"])
    assert third.model == PRO_EMBED_MODEL
    assert third.fallback_used is False
    assert models[-1] == PRO_EMBED_MODEL
    assert clock.sleeps == []
    router.close()


@pytest.mark.parametrize("status", [400, 401, 404])
def test_non_retryable_400_does_not_fallback(status: int):
    clock = FakeClock()
    models: list[str] = []
    ledger = CostLedger()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        return httpx.Response(
            status,
            json={"message": f"bad request {FAKE_KEY}", "code": "bad_request"},
        )

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="ingest",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
        ledger=ledger,
    )
    with pytest.raises(ProviderConfigError) as excinfo:
        router.embed(["hello"])

    assert excinfo.value.status == status
    assert FAKE_KEY not in str(excinfo.value)
    assert models == [PRO_EMBED_MODEL]
    assert clock.sleeps == []
    assert ledger.snapshot().total_requests == 0
    router.close()


def test_ingest_pro_quota_exhausted_falls_back_to_free_for_an_hour():
    clock = FakeClock()
    models: list[str] = []
    state = {"pro_ok": False}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            if not state["pro_ok"]:
                return httpx.Response(
                    403,
                    json={"code": 30001, "message": "account balance is insufficient"},
                )
            return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=7))
        return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=2))

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="ingest",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )

    first = router.embed(["a"])
    assert first.model == FREE_EMBED_MODEL
    assert first.fallback_used is True
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL]

    clock.advance(3599.0)
    second = router.embed(["b"])
    assert second.model == FREE_EMBED_MODEL
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL, FREE_EMBED_MODEL]

    clock.advance(1.0)
    state["pro_ok"] = True
    third = router.embed(["c"])
    assert third.model == PRO_EMBED_MODEL
    assert third.fallback_used is False
    assert models[-1] == PRO_EMBED_MODEL
    assert clock.sleeps == []
    router.close()


def test_pro_quota_exhausted_then_free_config_error_raises():
    clock = FakeClock()
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            return httpx.Response(
                403,
                json={"code": 30001, "message": "account balance is insufficient"},
            )
        return httpx.Response(
            400, json={"message": "bad request", "code": "bad_request"}
        )

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )
    with pytest.raises(ProviderConfigError) as excinfo:
        router.embed(["hello"])

    assert excinfo.value.status == 400
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL]
    router.close()


def test_query_fallback_is_fast_no_sleep():
    clock = FakeClock()
    ledger = CostLedger()
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            return httpx.Response(429, json={"message": "busy"})
        return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=11))

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
        ledger=ledger,
    )
    result = router.embed(["q"])

    assert clock.sleeps == []
    assert clock.now == 1000.0
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL]
    assert result.model == FREE_EMBED_MODEL
    assert result.fallback_used is True
    assert result.usage.input_tokens == 11
    snapshot = ledger.snapshot()
    assert list(snapshot.by_model) == [FREE_EMBED_MODEL]
    assert snapshot.total_cost_cny == 0.0
    router.close()


def test_query_timeout_and_network_errors_fall_back_without_sleep():
    clock = FakeClock()
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            raise httpx.ReadTimeout("timed out", request=request)
        if body["model"] == PRO_RERANK_MODEL:
            raise httpx.ConnectError("network down", request=request)
        if body["model"] == FREE_EMBED_MODEL:
            return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=6))
        return httpx.Response(
            200,
            json=_rerank_payload([{"index": 0, "relevance_score": 0.5}], tokens=8),
        )

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )
    embed_result = router.embed(["q"])
    assert embed_result.model == FREE_EMBED_MODEL
    assert embed_result.fallback_used is True
    rerank_result = router.rerank("q", ["a"], 1)
    assert rerank_result.model == FREE_RERANK_MODEL
    assert rerank_result.fallback_used is True
    assert models == [
        PRO_EMBED_MODEL,
        FREE_EMBED_MODEL,
        PRO_RERANK_MODEL,
        FREE_RERANK_MODEL,
    ]
    assert clock.sleeps == []
    router.close()


def test_query_double_failure_raises_typed_unavailable():
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/rerank"):
            if body["model"] == PRO_RERANK_MODEL:
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(500, json={"message": "rerank down " + FAKE_KEY})
        if body["model"] == PRO_EMBED_MODEL:
            return httpx.Response(502, json={"message": "bad gateway " + FAKE_KEY})
        return httpx.Response(503, json={"message": "busy"})

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )
    with pytest.raises(EmbeddingUnavailable) as embed_exc:
        router.embed(["q"])
    assert FAKE_KEY not in str(embed_exc.value)
    with pytest.raises(RerankUnavailable) as rerank_exc:
        router.rerank("q", ["a", "b"], 1)
    assert FAKE_KEY not in str(rerank_exc.value)
    assert clock.sleeps == []
    router.close()


def test_query_pro_429_skips_pro_for_60s():
    clock = FakeClock()
    models: list[str] = []
    state = {"pro_ok": False}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            if not state["pro_ok"]:
                return httpx.Response(429, json={"message": "limit"})
            return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=8))
        return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=4))

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )

    first = router.embed(["a"])
    assert first.model == FREE_EMBED_MODEL
    assert first.fallback_used is True
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL]

    clock.advance(59.9)
    second = router.embed(["b"])
    assert second.model == FREE_EMBED_MODEL
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL, FREE_EMBED_MODEL]

    clock.advance(0.1)
    state["pro_ok"] = True
    third = router.embed(["c"])
    assert third.model == PRO_EMBED_MODEL
    assert third.fallback_used is False
    assert models[-1] == PRO_EMBED_MODEL
    assert clock.sleeps == []
    router.close()


def test_query_pro_429_skip_is_per_capability():
    clock = FakeClock()
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            return httpx.Response(429, json={"message": "limit"})
        if body["model"] == FREE_EMBED_MODEL:
            return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=1))
        if body["model"] == PRO_RERANK_MODEL:
            return httpx.Response(
                200,
                json=_rerank_payload([{"index": 0, "relevance_score": 0.5}], tokens=2),
            )
        raise AssertionError("unexpected model")

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )
    router.embed(["a"])
    result = router.rerank("q", ["doc"], 1)
    assert result.model == PRO_RERANK_MODEL
    assert result.fallback_used is False
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL, PRO_RERANK_MODEL]
    router.close()


def test_query_pro_quota_failure_skips_pro_for_all_capabilities_for_an_hour():
    clock = FakeClock()
    models: list[str] = []
    state = {"pro_ok": False}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] in (PRO_EMBED_MODEL, PRO_RERANK_MODEL):
            if not state["pro_ok"]:
                return httpx.Response(
                    403,
                    json={"code": 30001, "message": "account balance is insufficient"},
                )
        if body["model"] == FREE_EMBED_MODEL:
            return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=1))
        if body["model"] == FREE_RERANK_MODEL:
            return httpx.Response(
                200,
                json=_rerank_payload([{"index": 0, "relevance_score": 0.5}], tokens=2),
            )
        return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=5))

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )
    embed_result = router.embed(["a"])
    assert embed_result.model == FREE_EMBED_MODEL
    rerank_result = router.rerank("q", ["doc"], 1)
    assert rerank_result.model == FREE_RERANK_MODEL
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL, FREE_RERANK_MODEL]

    clock.advance(3599.0)
    router.embed(["b"])
    assert models[-1] == FREE_EMBED_MODEL

    clock.advance(1.0)
    state["pro_ok"] = True
    third = router.embed(["c"])
    assert third.model == PRO_EMBED_MODEL
    assert third.fallback_used is False
    assert clock.sleeps == []
    router.close()


def test_token_bucket_paces_and_reconciles():
    clock = FakeClock(start=0.0)
    bucket = TokenBucket(
        6000.0,
        capacity=1000.0,
        clock=clock.time,
        sleep=clock.sleep,
    )

    assert bucket.acquire(600) == 0.0
    assert clock.sleeps == []

    assert bucket.acquire(600) == pytest.approx(2.0)
    assert clock.sleeps == [pytest.approx(2.0)]
    assert clock.now == pytest.approx(2.0)

    # Reconcile refunds an over-estimate.
    bucket.reconcile(600, 300)
    bucket.acquire(300)  # immediate
    assert clock.sleeps == [pytest.approx(2.0)]

    # Reconcile charges an under-estimate and clamps to [0, capacity].
    bucket.reconcile(300, 100000)
    bucket.reconcile(1_000_000, 0)  # clamps to capacity 1000
    bucket.acquire(1000)  # immediate, full capacity available
    assert clock.sleeps == [pytest.approx(2.0)]

    # set_rate switches the refill pace.
    bucket.set_rate(12000.0)  # 200 tokens/s
    bucket.acquire(1000)  # 5 seconds to refill 1000 tokens
    assert clock.sleeps[-1] == pytest.approx(5.0)
    assert clock.sleeps == [pytest.approx(2.0), pytest.approx(5.0)]


def test_bucket_rate_switches_to_free_tpm_when_pro_falls_back():
    clock = FakeClock(start=0.0)
    settings = _settings(free_tpm=6000, pro_tpm=600000)
    texts = ["x" * 2000] * 64  # estimate 32,000 -> clamped to capacity 24,000
    models: list[str] = []
    state = {"pro_quota": False}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            if state["pro_quota"]:
                return httpx.Response(
                    403,
                    json={"code": 30001, "message": "account balance is insufficient"},
                )
            return httpx.Response(
                200,
                json=_embed_payload([_unit_vector()] * 64, tokens=24000),
            )
        return httpx.Response(
            200,
            json=_embed_payload([_unit_vector()] * 64, tokens=24000),
        )

    router = ModelRouter(
        FAKE_KEY,
        settings,
        mode="ingest",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )

    first = router.embed(texts)
    assert first.model == PRO_EMBED_MODEL
    assert clock.sleeps == []

    # Second Pro batch refills the drained bucket at pro_tpm (600000/min =
    # 10000 tok/s): 24,000 / 10,000 = 2.4s.
    second = router.embed(texts)
    assert second.model == PRO_EMBED_MODEL
    assert clock.sleeps == [pytest.approx(2.4)]

    # Pro quota is exhausted: the failed Pro attempt is paced at pro_tpm,
    # then the free fallback switches the bucket to free_tpm (6000/min =
    # 100 tok/s), so 24,000 tokens wait 240s.
    state["pro_quota"] = True
    third = router.embed(texts)
    assert third.model == FREE_EMBED_MODEL
    assert third.fallback_used is True
    assert clock.sleeps == [
        pytest.approx(2.4),
        pytest.approx(2.4),
        pytest.approx(240.0),
    ]

    # Subsequent batches stay on free at the free rate while Pro is skipped.
    fourth = router.embed(texts)
    assert fourth.model == FREE_EMBED_MODEL
    assert clock.sleeps == [
        pytest.approx(2.4),
        pytest.approx(2.4),
        pytest.approx(240.0),
        pytest.approx(240.0),
    ]
    assert models[-2:] == [FREE_EMBED_MODEL, FREE_EMBED_MODEL]
    router.close()


def test_rerank_order_usage_and_top_n_validation():
    clock = FakeClock()
    ledger = CostLedger()
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        return httpx.Response(
            200,
            json=_rerank_payload(
                [
                    {"index": 2, "relevance_score": 0.2},
                    {"index": 0, "relevance_score": 0.9},
                    {"index": 1, "relevance_score": 0.5},
                ],
                tokens=123,
            ),
        )

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
        ledger=ledger,
    )

    for bad_top_n in (0, -1, 4, 10):
        with pytest.raises(ValueError):
            router.rerank("q", ["a", "b", "c"], bad_top_n)
    with pytest.raises(ValueError):
        router.rerank("q", [], 1)
    with pytest.raises(ValueError):
        router.rerank("q", ["a"], 0)
    assert bodies == []

    result = router.rerank("q", ["a", "b", "c"], 3)
    assert bodies == [
        {
            "model": PRO_RERANK_MODEL,
            "query": "q",
            "documents": ["a", "b", "c"],
            "top_n": 3,
            "return_documents": False,
        }
    ]
    assert result.items == [
        RerankItem(index=0, score=0.9),
        RerankItem(index=1, score=0.5),
        RerankItem(index=2, score=0.2),
    ]
    assert result.usage.model == PRO_RERANK_MODEL
    assert result.usage.input_tokens == 123
    assert result.usage.requests == 1
    assert result.usage.cost_cny == pytest.approx(123 * 0.07 / 1_000_000)
    assert result.model == PRO_RERANK_MODEL
    assert result.fallback_used is False
    snapshot = ledger.snapshot()
    assert snapshot.by_model[PRO_RERANK_MODEL].input_tokens == 123
    assert snapshot.total_cost_cny == pytest.approx(123 * 0.07 / 1_000_000)

    sliced = router.rerank("q", ["a", "b", "c"], 1)
    assert sliced.items == [RerankItem(index=0, score=0.9)]
    assert bodies[-1]["top_n"] == 1
    router.close()


def test_rerank_rejects_out_of_range_index_from_provider():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_rerank_payload([{"index": 2, "relevance_score": 0.9}], tokens=5),
        )

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=FakeClock().time,
        sleep=FakeClock().sleep,
    )
    with pytest.raises(ProtocolError):
        router.rerank("q", ["a", "b"], 1)
    router.close()


def test_ledger_cost_uses_price_table():
    ledger = CostLedger()
    first = ledger.add("Pro/BAAI/bge-m3", 1_000_000)
    second = ledger.add("Pro/BAAI/bge-m3", 500_000)
    ledger.add("BAAI/bge-m3", 2_000_000)
    ledger.add("Pro/BAAI/bge-reranker-v2-m3", 2_000_000)
    ledger.add("BAAI/bge-reranker-v2-m3", 999)

    assert PRICE_CNY_PER_M == {
        "BAAI/bge-m3": 0.0,
        "Pro/BAAI/bge-m3": 0.07,
        "BAAI/bge-reranker-v2-m3": 0.0,
        "Pro/BAAI/bge-reranker-v2-m3": 0.07,
    }
    assert first.cost_cny == pytest.approx(0.07)
    assert second.cost_cny == pytest.approx(0.035)

    snapshot = ledger.snapshot()
    assert snapshot.by_model["Pro/BAAI/bge-m3"].input_tokens == 1_500_000
    assert snapshot.by_model["Pro/BAAI/bge-m3"].requests == 2
    assert snapshot.by_model["Pro/BAAI/bge-m3"].cost_cny == pytest.approx(0.105)
    assert snapshot.by_model["BAAI/bge-m3"].cost_cny == 0.0
    assert snapshot.by_model["BAAI/bge-m3"].input_tokens == 2_000_000
    assert snapshot.by_model["Pro/BAAI/bge-reranker-v2-m3"].cost_cny == pytest.approx(0.14)
    assert snapshot.by_model["BAAI/bge-reranker-v2-m3"].cost_cny == 0.0
    assert snapshot.total_cost_cny == pytest.approx(0.245)
    assert snapshot.total_input_tokens == 5_500_999
    assert snapshot.total_requests == 5
    assert FAKE_KEY not in repr(snapshot)

    # Snapshot is a defensive copy.
    snapshot.by_model["Pro/BAAI/bge-m3"].input_tokens = 0
    assert ledger.snapshot().by_model["Pro/BAAI/bge-m3"].input_tokens == 1_500_000


def test_retry_after_header_respected_when_longer():
    clock = FakeClock()
    models: list[str] = []
    state = {"pro_ok": False}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            if not state["pro_ok"]:
                return httpx.Response(
                    429,
                    json={"message": "limit"},
                    headers={"Retry-After": "120"},
                )
            return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=1))
        return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=1))

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="ingest",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )
    router.embed(["a"])
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL]

    clock.advance(119.0)
    router.embed(["b"])
    assert models[-1] == FREE_EMBED_MODEL

    clock.advance(1.0)
    state["pro_ok"] = True
    result = router.embed(["c"])
    assert result.model == PRO_EMBED_MODEL
    assert models[-1] == PRO_EMBED_MODEL
    assert clock.sleeps == []
    router.close()


def test_retry_after_http_date_parsed():
    clock = FakeClock()
    models: list[str] = []
    state = {"pro_ok": False}
    retry_at = format_datetime(
        datetime.now(timezone.utc) + timedelta(seconds=180),
        usegmt=True,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        models.append(body["model"])
        if body["model"] == PRO_EMBED_MODEL:
            if not state["pro_ok"]:
                return httpx.Response(
                    429,
                    json={"message": "limit"},
                    headers={"Retry-After": retry_at},
                )
            return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=1))
        return httpx.Response(200, json=_embed_payload([_unit_vector()], tokens=1))

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="ingest",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )
    router.embed(["a"])
    assert models == [PRO_EMBED_MODEL, FREE_EMBED_MODEL]

    clock.advance(170.0)
    router.embed(["b"])
    assert models[-1] == FREE_EMBED_MODEL

    clock.advance(20.0)
    state["pro_ok"] = True
    result = router.embed(["c"])
    assert result.model == PRO_EMBED_MODEL
    assert models[-1] == PRO_EMBED_MODEL
    router.close()


def test_siliconflow_error_truncates_and_redacts_message():
    truncated = SiliconFlowError(500, "server_error", "a" * 250)
    assert truncated.status == 500
    assert truncated.code == "server_error"
    assert truncated.message == "a" * 200

    raw = "prefix sk-abcdefghijklmnop and another-secret-value " + "y" * 300
    redacted = SiliconFlowError(
        401,
        "unauthorized",
        raw,
        secrets=("another-secret-value",),
    )
    assert len(redacted.message) <= 200
    assert "sk-abcdefghijklmnop" not in redacted.message
    assert "another-secret-value" not in redacted.message
    assert redacted.message.startswith("prefix [REDACTED] and [REDACTED]")


def test_logs_never_include_key_or_headers(caplog):
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={"message": "server saw " + FAKE_KEY, "headers": {"Authorization": "Bearer " + FAKE_KEY}},
        )

    router = ModelRouter(
        FAKE_KEY,
        _settings(),
        mode="query",
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )
    with caplog.at_level(logging.DEBUG, logger="cyberkb.siliconflow"):
        with pytest.raises(EmbeddingUnavailable):
            router.embed(["q"])
    router.close()

    log_text = caplog.text
    assert FAKE_KEY not in log_text
    assert "Bearer" not in log_text
    assert "Authorization" not in log_text
    assert "server saw" not in log_text


@pytest.mark.skipif(
    os.environ.get("SILICONFLOW_LIVE") != "1",
    reason="live SiliconFlow test requires SILICONFLOW_LIVE=1",
)
def test_live_free_embed_returns_unit_vectors():
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if not api_key:
        pytest.skip("SILICONFLOW_API_KEY is not set")
    router = ModelRouter(
        api_key,
        Settings(mode="serve", siliconflow_api_key=api_key),
        mode="query",
    )
    try:
        result = router.embed(["network security", "vulnerability management"])
    finally:
        router.close()
    assert result.vectors.shape == (2, 1024)
    assert result.vectors.dtype == np.float32
    norms = np.linalg.norm(result.vectors.astype(np.float64), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)
    assert result.model in (FREE_EMBED_MODEL, PRO_EMBED_MODEL)
    assert result.usage.input_tokens > 0
