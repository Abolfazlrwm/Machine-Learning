"""Every error response shares one machine-readable shape.

``{"error": {"code": ..., "message": ..., ...}}`` was documented for all
errors, but routing errors (404/405), request validation (422) and
unhandled exceptions (500) used FastAPI's ``{"detail": ...}`` or plain text.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

from fastapi.testclient import TestClient

from serving.app.main import create_app

_OBS = Path(__file__).resolve().parents[2] / "rag-farsi-assistant" / "src" / "observability.py"


def _assert_envelope(resp, status: int, code: str) -> dict:
    assert resp.status_code == status
    body = resp.json()
    assert set(body) == {"error"}, body
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str)
    return body["error"]


def test_unknown_path_is_404_envelope(client):
    _assert_envelope(client.get("/definitely/not/here"), 404, "NOT_FOUND")


def test_wrong_method_is_405_envelope_with_allow_header(client):
    resp = client.delete("/v1/health")
    _assert_envelope(resp, 405, "METHOD_NOT_ALLOWED")
    assert "GET" in resp.headers.get("allow", "")


def test_validation_error_is_422_envelope_without_echoing_input(client):
    secret_like = "x" * 2001
    resp = client.post("/v1/sms/classify", json={"text": secret_like})
    error = _assert_envelope(resp, 422, "VALIDATION_ERROR")
    assert error["details"] and error["details"][0]["loc"] == ["body", "text"]
    assert secret_like not in resp.text


def test_missing_field_lists_its_location(client):
    error = _assert_envelope(client.post("/v1/sms/classify", json={}), 422, "VALIDATION_ERROR")
    assert {"loc": ["body", "text"], "msg": "Field required", "type": "missing"} in error["details"]


def test_malformed_json_is_422_envelope(client):
    resp = client.post(
        "/v1/sms/classify", content=b"{not json", headers={"content-type": "application/json"}
    )
    _assert_envelope(resp, 422, "VALIDATION_ERROR")


def test_auth_errors_keep_their_code(secure_client):
    _assert_envelope(secure_client.post("/v1/sms/classify", json={"text": "hi"}), 401, "UNAUTHORIZED")


class _ExplodingSMS:
    name = "sms"

    def classify(self, text: str) -> dict:
        raise RuntimeError("database password is hunter2")  # must never leak


class _Registry:
    def __init__(self) -> None:
        self.sms = _ExplodingSMS()

    def statuses(self) -> dict[str, str]:
        return {"rag": "available", "sms": "available", "stock": "available"}


def test_unhandled_exception_is_500_envelope_with_request_id_and_metrics():
    spec = importlib.util.spec_from_file_location("obs_envelope", _OBS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metrics = module.MetricsRegistry()
    client = TestClient(create_app(registry=_Registry(), metrics=metrics))

    resp = client.post("/v1/sms/classify", json={"text": "hello"})
    error = _assert_envelope(resp, 500, "INTERNAL_ERROR")
    assert "hunter2" not in resp.text
    assert error["request_id"] == resp.headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f]{32}", error["request_id"])
    assert 'status="500"' in metrics.render()
