"""Metric-label cardinality and request-ID hygiene.

Before the fix every unmatched URL became its own ``path`` label value and
any HTTP verb became a ``method`` label: 200 random URLs minted 201 series
and grew ``/v1/metrics`` to ~330 KB — an unauthenticated memory leak.
"""
from __future__ import annotations

import importlib.util
import logging
import re
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.app.main import UNMATCHED_ROUTE, _loggable, create_app

_OBS = Path(__file__).resolve().parents[2] / "rag-farsi-assistant" / "src" / "observability.py"


def _fresh_metrics():
    spec = importlib.util.spec_from_file_location("obs_hardening", _OBS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MetricsRegistry()


@pytest.fixture()
def instrumented(fake_registry):
    metrics = _fresh_metrics()
    return TestClient(create_app(registry=fake_registry, metrics=metrics)), metrics


def _label_values(rendered: str, label: str) -> set[str]:
    return set(re.findall(rf'^http_requests_total{{.*?{label}="([^"]*)"', rendered, re.M))


def test_unmatched_paths_share_one_label(instrumented):
    client, metrics = instrumented
    for _ in range(50):
        assert client.get(f"/probe-{uuid.uuid4().hex}").status_code == 404
    paths = _label_values(metrics.render(), "path")
    assert paths == {UNMATCHED_ROUTE}


def test_unknown_methods_share_one_label(instrumented):
    client, metrics = instrumented
    for verb in ("FOO", "BAR", "PROPFIND", "X" * 40):
        client.request(verb, "/v1/health")
    client.get("/v1/health")
    methods = _label_values(metrics.render(), "method")
    assert methods == {"OTHER", "GET"}


def test_matched_routes_keep_their_template(instrumented):
    client, metrics = instrumented
    client.get("/v1/health")
    client.post("/v1/sms/classify", json={"text": "hello there"})
    paths = _label_values(metrics.render(), "path")
    assert {"/v1/health", "/v1/sms/classify"} <= paths


@pytest.mark.parametrize("supplied", [
    "a" * 129,                      # too long
    "id with spaces",
    "<script>alert(1)</script>",
    b"caf\xe9",                      # non-ASCII byte (latin-1 on the wire)
    "",
])
def test_malformed_request_ids_are_replaced(client, supplied):
    resp = client.get("/v1/health", headers={"X-Request-ID": supplied})
    assert re.fullmatch(r"[0-9a-f]{32}", resp.headers["X-Request-ID"])


@pytest.mark.parametrize("supplied", ["my-trace-id-1234", "0f8a.b:c_d-E", "a" * 128])
def test_well_formed_request_ids_are_echoed(client, supplied):
    resp = client.get("/v1/health", headers={"X-Request-ID": supplied})
    assert resp.headers["X-Request-ID"] == supplied


@pytest.mark.parametrize("raw, expected", [
    ("/v1/health\nINFO:serving:forged", "/v1/health\\nINFO:serving:forged"),
    ("/x\r\ny", "/x\\r\\ny"),
    ("/x\x1b[31m", "/x\\x1b[31m"),
    ("/v1/rag/ask", "/v1/rag/ask"),
    ("/پرسش", "/پرسش"),  # printable non-ASCII stays readable
])
def test_loggable_escapes_control_characters(raw, expected):
    assert _loggable(raw) == expected


def test_access_log_lines_are_single_line(client, caplog):
    with caplog.at_level(logging.INFO, logger="serving"):
        client.get("/v1/health%0AINFO:serving:forged")
    lines = [r.getMessage() for r in caplog.records if r.name == "serving"]
    assert lines and all("\n" not in line for line in lines)
