"""RAG service failure contract: real statuses, no leaks, no state growth."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.app.exceptions import ServiceUnavailable, UpstreamError
from serving.app.main import create_app
from serving.app.services import RAGService, ServiceRegistry


def test_stream_request_on_unavailable_rag_is_503_not_200(tmp_path: Path):
    client = TestClient(create_app(registry=ServiceRegistry(root=tmp_path)))
    resp = client.post("/v1/rag/ask", json={"question": "سلام", "stream": True})
    assert resp.status_code == 503
    assert resp.headers["content-type"].startswith("application/json")
    error = resp.json()["error"]
    assert error["code"] == "SERVICE_UNAVAILABLE"
    assert error["hint"]


@pytest.fixture()
def isolated_import_state(monkeypatch):
    """Undo any sys.path / `src` package side effects of a failed build."""
    saved_path = list(sys.path)
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        monkeypatch.delitem(sys.modules, name)
    yield
    sys.path[:] = saved_path
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[name]


def test_failed_builds_do_not_grow_sys_path(tmp_path: Path, monkeypatch, isolated_import_state):
    # Source + corpus present and the fake backend selected -> available()
    # is True, but the stub package cannot provide the pipeline -> every
    # request fails in _build. It used to prepend sys.path on each attempt.
    project = tmp_path / "rag-farsi-assistant"
    (project / "src").mkdir(parents=True)
    (project / "src" / "config.py").write_text("# stub without RAGConfig\n", encoding="utf-8")
    (project / "data").mkdir()
    (project / "data" / "doc.txt").write_text("متن", encoding="utf-8")
    monkeypatch.setenv("RAG_EMBEDDING_BACKEND", "fake")

    service = RAGService(tmp_path)
    before = sys.path.count(str(project))
    for _ in range(20):
        with pytest.raises(ServiceUnavailable):
            service.ask("سلام")
    assert sys.path.count(str(project)) <= before + 1


class _ExplodingPipeline:
    def answer(self, question, top_k=None):
        raise ConnectionError(
            "HTTPConnectionPool(host='ollama.internal.corp', port=11434): Max retries exceeded"
        )

    def answer_stream(self, question, top_k=None):
        yield from ()
        raise ConnectionError("HTTPConnectionPool(host='ollama.internal.corp', port=11434)")


def _ready_service(tmp_path: Path) -> RAGService:
    service = RAGService(tmp_path)
    service._pipeline = _ExplodingPipeline()
    service._ready = True
    return service


def test_upstream_errors_do_not_leak_provider_details(tmp_path: Path, caplog):
    service = _ready_service(tmp_path)
    with pytest.raises(UpstreamError) as excinfo:
        service.ask("سلام")
    assert excinfo.value.message == "generation failed (ConnectionError)"
    assert "internal.corp" not in excinfo.value.message
    assert "internal.corp" in caplog.text  # ...but operators still get it


def test_stream_upstream_errors_do_not_leak_provider_details(tmp_path: Path):
    service = _ready_service(tmp_path)
    with pytest.raises(UpstreamError) as excinfo:
        list(service.ask_stream("سلام"))
    assert "internal.corp" not in excinfo.value.message


def test_upstream_error_over_http_is_502_envelope(tmp_path: Path):
    class _Registry:
        rag = _ready_service(tmp_path)

        def statuses(self):
            return {"rag": "available", "sms": "available", "stock": "available"}

    client = TestClient(create_app(registry=_Registry()))
    resp = client.post("/v1/rag/ask", json={"question": "سلام"})
    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "UPSTREAM_ERROR"
    assert "internal.corp" not in resp.text


def test_invalid_rag_configuration_is_503_with_hint(monkeypatch, isolated_import_state):
    # needs the RAG package importable (numpy/requests); the lean job skips
    pytest.importorskip("numpy")
    pytest.importorskip("requests")
    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("RAG_EMBEDDING_BACKEND", "fake")
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "hybird")  # typo
    with pytest.raises(ServiceUnavailable) as excinfo:
        RAGService(repo_root).ask("سلام")
    assert "invalid RAG configuration" in excinfo.value.message
    assert "retrieval_mode" in excinfo.value.message
    assert "RAG_" in (excinfo.value.hint or "")
