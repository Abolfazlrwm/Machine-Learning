"""Body-size limit, security headers, rate limiting, probes, batch SMS."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.app.main import create_app
from serving.app.middleware import BodySizeLimitMiddleware
from serving.app.ratelimit import RateLimit, TokenBucketLimiter, client_key, retry_after_header
from serving.app.services import ServiceRegistry


# ------------------------------------------------------------- body limit
def test_declared_oversized_body_is_413_before_reading(fake_registry):
    client = TestClient(create_app(registry=fake_registry, max_body_bytes=100))
    resp = client.post("/v1/sms/classify", json={"text": "x" * 500})
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert resp.headers["X-Request-ID"]  # still observed by the outer middleware


def test_chunked_oversized_body_is_cut_off(fake_registry):
    client = TestClient(create_app(registry=fake_registry, max_body_bytes=100))

    def chunks():
        yield b'{"text": "'
        for _ in range(20):
            yield b"x" * 50
        yield b'"}'

    resp = client.post("/v1/sms/classify", content=chunks(),
                       headers={"content-type": "application/json"})
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_body_within_limit_is_served(fake_registry):
    client = TestClient(create_app(registry=fake_registry, max_body_bytes=1000))
    assert client.post("/v1/sms/classify", json={"text": "hello"}).status_code == 200


def test_zero_disables_the_body_limit(fake_registry):
    client = TestClient(create_app(registry=fake_registry, max_body_bytes=0))
    assert client.post("/v1/sms/classify", json={"text": "x" * 1500}).status_code == 200


def test_invalid_content_length_is_400():
    sent: list[dict] = []

    async def app(scope, receive, send):  # pragma: no cover - must not be reached
        raise AssertionError("request should have been rejected")

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/", "headers": [(b"content-length", b"abc")]}
    asyncio.run(BodySizeLimitMiddleware(app, max_bytes=10)(scope, receive, send))
    assert sent[0]["status"] == 400


def test_invalid_body_limit_env_fails_fast(fake_registry, monkeypatch):
    monkeypatch.setenv("SERVING_MAX_BODY_BYTES", "lots")
    with pytest.raises(ValueError, match="SERVING_MAX_BODY_BYTES"):
        create_app(registry=fake_registry)


# ------------------------------------------------------- security headers
@pytest.mark.parametrize("path", ["/v1/health", "/does-not-exist", "/"])
def test_security_headers_on_every_response(client, path):
    headers = client.get(path).headers
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Referrer-Policy"] == "no-referrer"


def test_api_responses_are_not_cacheable_but_sse_keeps_its_policy(client):
    assert client.get("/v1/health").headers["Cache-Control"] == "no-store"
    with client.stream("POST", "/v1/rag/ask", json={"question": "سلام", "stream": True}) as resp:
        assert resp.headers["Cache-Control"] == "no-cache"


# ----------------------------------------------------------- rate limiting
@pytest.mark.parametrize("spec, expected", [
    ("60/minute", RateLimit(60, 60.0)),
    ("5/second", RateLimit(5, 1.0)),
    (" 1000 / hours ", RateLimit(1000, 3600.0)),
    ("10/DAY", RateLimit(10, 86400.0)),
])
def test_rate_limit_spec_parsing(spec, expected):
    assert RateLimit.parse(spec) == expected


@pytest.mark.parametrize("spec", ["", "60", "0/minute", "-1/minute", "10/fortnight", "ten/minute"])
def test_invalid_rate_limit_specs_are_rejected(spec):
    with pytest.raises(ValueError, match="rate limit"):
        RateLimit.parse(spec)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_token_bucket_spends_and_refills():
    clock = FakeClock()
    limiter = TokenBucketLimiter(RateLimit(3, 1.0), clock=clock)
    assert [limiter.acquire("a")[0] for _ in range(3)] == [True, True, True]
    allowed, retry_after = limiter.acquire("a")
    assert not allowed and retry_after == pytest.approx(1 / 3)
    assert limiter.acquire("b")[0]          # buckets are per client
    clock.now += 0.34
    assert limiter.acquire("a")[0]          # one token refilled


def test_bucket_memory_is_bounded():
    limiter = TokenBucketLimiter(RateLimit(1, 60.0), max_clients=2, clock=FakeClock())
    for key in ("a", "b", "c"):
        limiter.acquire(key)
    assert len(limiter) == 2


def test_client_key_never_stores_the_raw_api_key():
    key = client_key("super-secret-key", "1.2.3.4")
    assert "super-secret-key" not in key and key.startswith("key:")
    assert client_key(None, "1.2.3.4") == "ip:1.2.3.4"


def test_retry_after_header_is_whole_positive_seconds():
    assert retry_after_header(0.2) == "1"
    assert retry_after_header(2.01) == "3"


def _limited_client(fake_registry, **kwargs):
    clock = FakeClock()
    app = create_app(registry=fake_registry, rate_limit="2/minute", rate_limit_clock=clock, **kwargs)
    return TestClient(app), clock


def test_api_answers_429_with_retry_after_when_exhausted(fake_registry):
    client, _ = _limited_client(fake_registry)
    for _ in range(2):
        assert client.post("/v1/sms/classify", json={"text": "hi"}).status_code == 200
    resp = client.post("/v1/sms/classify", json={"text": "hi"})
    assert resp.status_code == 429
    assert resp.json()["error"]["code"] == "RATE_LIMITED"
    assert int(resp.headers["Retry-After"]) >= 1


def test_probes_and_metrics_are_never_rate_limited(fake_registry):
    client, _ = _limited_client(fake_registry)
    for _ in range(5):
        assert client.get("/v1/health").status_code == 200
        assert client.get("/v1/health/live").status_code == 200
        assert client.get("/v1/metrics").status_code == 200


def test_rotating_fake_api_keys_does_not_bypass_the_limit_without_auth(fake_registry):
    client, _ = _limited_client(fake_registry)
    codes = [
        client.post("/v1/sms/classify", json={"text": "hi"}, headers={"X-API-Key": f"k{i}"}).status_code
        for i in range(3)
    ]
    assert codes == [200, 200, 429]


def test_unauthenticated_requests_do_not_spend_the_quota(fake_registry):
    client, _ = _limited_client(fake_registry, api_key="topsecret")
    for _ in range(5):
        assert client.post("/v1/sms/classify", json={"text": "hi"}).status_code == 401
    ok = client.post("/v1/sms/classify", json={"text": "hi"}, headers={"X-API-Key": "topsecret"})
    assert ok.status_code == 200


def test_rate_limit_hits_are_counted_in_metrics(fake_registry):
    import importlib.util

    obs = Path(__file__).resolve().parents[2] / "rag-farsi-assistant" / "src" / "observability.py"
    spec = importlib.util.spec_from_file_location("obs_rl", obs)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metrics = module.MetricsRegistry()
    client = TestClient(create_app(registry=fake_registry, rate_limit="1/minute",
                                   rate_limit_clock=FakeClock(), metrics=metrics))
    client.post("/v1/sms/classify", json={"text": "hi"})
    client.post("/v1/sms/classify", json={"text": "hi"})
    assert 'rate_limited_requests_total{path="/v1/sms/classify"} 1' in metrics.render()


def test_invalid_rate_limit_env_fails_fast(fake_registry, monkeypatch):
    monkeypatch.setenv("SERVING_RATE_LIMIT", "lots/minute")
    with pytest.raises(ValueError):
        create_app(registry=fake_registry)


# --------------------------------------------------------------- probes
def test_liveness_is_always_ok(tmp_path):
    client = TestClient(create_app(registry=ServiceRegistry(root=tmp_path)))
    assert client.get("/v1/health/live").json() == {"status": "alive"}


def test_readiness_ok_when_any_service_available(client):
    resp = client.get("/v1/health/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready" and resp.json()["required"] == ["any"]


def test_readiness_503_when_nothing_is_available(tmp_path):
    client = TestClient(create_app(registry=ServiceRegistry(root=tmp_path)))
    resp = client.get("/v1/health/ready")
    assert resp.status_code == 503
    assert resp.json()["status"] == "not_ready"


def test_readiness_honours_required_services(fake_registry):
    class PartialRegistry:
        rag, sms, stock = fake_registry.rag, fake_registry.sms, fake_registry.stock

        def statuses(self):
            return {"rag": "available", "sms": "unavailable", "stock": "available"}

    ready = TestClient(create_app(registry=PartialRegistry(), required_services="rag, stock"))
    assert ready.get("/v1/health/ready").status_code == 200
    not_ready = TestClient(create_app(registry=PartialRegistry(), required_services="rag,sms"))
    resp = not_ready.get("/v1/health/ready")
    assert resp.status_code == 503 and resp.json()["required"] == ["rag", "sms"]


def test_unknown_required_service_fails_fast(fake_registry):
    with pytest.raises(ValueError, match="unknown service"):
        create_app(registry=fake_registry, required_services="rag,llm")


# ------------------------------------------------------------ batch SMS
def test_batch_classification_keeps_input_order(client):
    texts = ["WIN a free prize now!", "lunch tomorrow?", "claim your FREE reward"]
    resp = client.post("/v1/sms/classify/batch", json={"texts": texts})
    assert resp.status_code == 200
    body = resp.json()
    assert [r["label"] for r in body["results"]] == ["spam", "ham", "spam"]
    assert body["model_version"] and isinstance(body["took_ms"], int)


@pytest.mark.parametrize("payload", [
    {"texts": []},
    {"texts": ["ok"] * 101},
    {"texts": ["ok", ""]},
    {"texts": ["x" * 2001]},
    {},
])
def test_batch_validation(client, payload):
    resp = client.post("/v1/sms/classify/batch", json=payload)
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "VALIDATION_ERROR"


def test_real_batch_matches_single_classification():
    for module in ("joblib", "sklearn", "nltk"):
        pytest.importorskip(module)
    from serving.app.services import SmsService

    service = SmsService(Path(__file__).resolve().parents[2])
    texts = ["WINNER! claim your 1000 cash prize now", "are we still meeting at 6?", "ok"]
    try:
        batch = service.classify_batch(texts)
    except Exception as exc:  # corpora missing in a lean environment
        pytest.skip(f"SMS runtime unavailable: {exc}")
    singles = [service.classify(t) for t in texts]
    assert [r["probability_spam"] for r in batch["results"]] == [s["probability_spam"] for s in singles]
