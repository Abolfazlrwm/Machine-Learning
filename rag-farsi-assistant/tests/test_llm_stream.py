"""Streaming contract of the LLM layer (src/llm/base.py + providers).

``LLMProvider.stream`` must be available on *every* provider: the default
buffers ``generate()`` into one delta, and real backends (OpenAI SSE,
Ollama NDJSON) override it with genuine incremental deltas. Concatenating
the yielded deltas always reproduces the ``generate()`` reply — that is
the invariant the pipeline cache relies on.
"""
from __future__ import annotations

import json

import pytest
import requests
from src.llm.base import LLMProvider, ProviderError
from src.llm.ollama_provider import OllamaProvider
from src.llm.openai_provider import OpenAIProvider

SYSTEM = "sys"
USER = "usr"


class BufferingProvider(LLMProvider):
    """Provider that only implements ``generate`` — inherits the default."""

    name = "buffering"

    def generate(self, system: str, user: str, temperature: float = 0.2) -> str:
        return "پاسخ کامل و یک‌تکه."


class StreamingProvider(LLMProvider):
    """Provider with a real multi-delta stream override."""

    name = "streaming"

    def generate(self, system: str, user: str, temperature: float = 0.2) -> str:
        return "دلتا یکدلتا دو"

    def stream(self, system: str, user: str, temperature: float = 0.2):
        yield "دلتا "
        yield "یک"
        yield "دلتا دو"


class FakeStreamResponse:
    """Minimal stand-in for ``requests`` streaming responses."""

    def __init__(self, lines: list[str]):
        self._lines = lines
        self.closed = False

    def raise_for_status(self) -> None:
        pass

    def iter_lines(self, decode_unicode: bool = True):
        return iter(self._lines)

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def patch_post(monkeypatch, fake_post) -> None:
    """Providers post through a pooled ``requests.Session``; intercept there."""
    monkeypatch.setattr(requests.Session, "post", lambda self, url, **kw: fake_post(url, **kw))


class FailingResponse(FakeStreamResponse):
    def raise_for_status(self) -> None:
        raise requests.HTTPError("500 Server Error")


def test_default_stream_buffers_generate_into_one_delta():
    provider = BufferingProvider()
    deltas = list(provider.stream(SYSTEM, USER))
    assert deltas == ["پاسخ کامل و یک‌تکه."]
    assert "".join(deltas) == provider.generate(SYSTEM, USER)


def test_stream_override_yields_real_deltas():
    provider = StreamingProvider()
    deltas = list(provider.stream(SYSTEM, USER))
    assert deltas == ["دلتا ", "یک", "دلتا دو"]
    assert "".join(deltas) == provider.generate(SYSTEM, USER)


def test_openai_stream_parses_sse_deltas(monkeypatch):
    sse_lines = [
        'data: {"choices": [{"delta": {"role": "assistant"}}]}',
        'data: {"choices": [{"delta": {"content": "بیش‌"}}]}',
        ":",  # SSE keep-alive comment
        'data: {"choices": [{"delta": {"content": "برازش"}}]}',
        'data: {"choices": [{"delta": {"content": " چیست"}}]}',
        "data: [DONE]",
        'data: {"choices": [{"delta": {"content": "IGNORED"}}]}',
    ]
    seen: dict = {}

    def fake_post(url, **kwargs):
        seen["url"] = url
        seen["payload"] = kwargs["json"]
        return FakeStreamResponse(sse_lines)

    patch_post(monkeypatch, fake_post)
    provider = OpenAIProvider(api_key="test-key", base_url="http://fake/v1")

    deltas = list(provider.stream(SYSTEM, USER))
    assert deltas == ["بیش‌", "برازش", " چیست"]
    assert "".join(deltas) == "بیش‌برازش چیست"
    assert seen["url"] == "http://fake/v1/chat/completions"
    assert seen["payload"]["stream"] is True
    assert seen["payload"]["messages"][0]["role"] == "system"


def test_openai_stream_surfaces_http_errors(monkeypatch):
    patch_post(monkeypatch, lambda url, **kw: FailingResponse([]))
    provider = OpenAIProvider(api_key="test-key", base_url="http://fake/v1")
    with pytest.raises(requests.HTTPError):
        list(provider.stream(SYSTEM, USER))


def test_ollama_stream_parses_ndjson_deltas(monkeypatch):
    ndjson_lines = [
        json.dumps({"message": {"role": "assistant", "content": "پاسخ"}, "done": False}),
        json.dumps({"message": {"content": " آزمایشی"}, "done": False}),
        "",  # blank line between records
        json.dumps({"done": True, "total_duration": 123}),
    ]

    def fake_post(url, **kwargs):
        assert kwargs["json"]["stream"] is True
        return FakeStreamResponse(ndjson_lines)

    patch_post(monkeypatch, fake_post)
    provider = OllamaProvider(base_url="http://localhost:11434", model="llama3.1")

    deltas = list(provider.stream(SYSTEM, USER))
    assert deltas == ["پاسخ", " آزمایشی"]
    assert "".join(deltas) == "پاسخ آزمایشی"


def test_ollama_stream_surfaces_http_errors(monkeypatch):
    patch_post(monkeypatch, lambda url, **kw: FailingResponse([]))
    provider = OllamaProvider(base_url="http://localhost:11434", model="llama3.1")
    with pytest.raises(requests.HTTPError):
        list(provider.stream(SYSTEM, USER))


# ------------------------------------------------------ robustness (2026-12 audit)
def test_openai_stream_skips_chunks_without_choices(monkeypatch):
    # Azure OpenAI opens with a content-filter chunk whose `choices` is []
    # and include_usage ends with a usage-only chunk: both used to raise
    # IndexError mid-stream.
    lines = [
        'data: {"choices": [], "prompt_filter_results": [{"prompt_index": 0}]}',
        'data: {"choices": [{"delta": {"content": "سلام"}}]}',
        'data: {"choices": [], "usage": {"total_tokens": 9}}',
        "data: [DONE]",
    ]
    patch_post(monkeypatch, lambda url, **kw: FakeStreamResponse(lines))
    provider = OpenAIProvider(api_key="k", base_url="http://fake/v1")
    assert list(provider.stream(SYSTEM, USER)) == ["سلام"]


def test_openai_stream_error_event_raises(monkeypatch):
    lines = [
        'data: {"choices": [{"delta": {"content": "part"}}]}',
        'data: {"error": {"message": "overloaded", "type": "server_error"}}',
    ]
    patch_post(monkeypatch, lambda url, **kw: FakeStreamResponse(lines))
    stream = OpenAIProvider(api_key="k", base_url="http://fake/v1").stream(SYSTEM, USER)
    assert next(stream) == "part"
    with pytest.raises(ProviderError, match="overloaded"):
        next(stream)


def test_ollama_error_record_raises_instead_of_truncating(monkeypatch):
    lines = [
        json.dumps({"message": {"content": "part"}, "done": False}),
        json.dumps({"error": "model runner has unexpectedly stopped"}),
    ]
    patch_post(monkeypatch, lambda url, **kw: FakeStreamResponse(lines))
    stream = OllamaProvider().stream(SYSTEM, USER)
    assert next(stream) == "part"
    with pytest.raises(ProviderError, match="unexpectedly stopped"):
        next(stream)


@pytest.mark.parametrize("make_provider, lines", [
    (lambda: OpenAIProvider(api_key="k", base_url="http://fake/v1"),
     ['data: {"choices": [{"delta": {"content": "a"}}]}',
      'data: {"choices": [{"delta": {"content": "b"}}]}']),
    (lambda: OllamaProvider(),
     [json.dumps({"message": {"content": "a"}}), json.dumps({"message": {"content": "b"}})]),
], ids=["openai", "ollama"])
def test_stream_closes_the_response_when_the_consumer_stops(monkeypatch, make_provider, lines):
    response = FakeStreamResponse(lines)
    patch_post(monkeypatch, lambda url, **kw: response)
    stream = make_provider().stream(SYSTEM, USER)
    next(stream)
    stream.close()  # e.g. the HTTP client disconnected mid-answer
    assert response.closed


class _JSONResponse(FakeStreamResponse):
    def __init__(self, body: dict):
        super().__init__([])
        self._body = body

    def json(self):
        return self._body


def test_openai_generate_rejects_empty_completion(monkeypatch):
    body = {"choices": [{"message": {"content": None}, "finish_reason": "content_filter"}]}
    patch_post(monkeypatch, lambda url, **kw: _JSONResponse(body))
    with pytest.raises(ProviderError, match="content_filter"):
        OpenAIProvider(api_key="k", base_url="http://fake/v1").generate(SYSTEM, USER)


def test_ollama_generate_surfaces_error_body(monkeypatch):
    patch_post(monkeypatch, lambda url, **kw: _JSONResponse({"error": "model not found"}))
    with pytest.raises(ProviderError, match="model not found"):
        OllamaProvider().generate(SYSTEM, USER)


def test_providers_reuse_keep_alive_connections():
    """N calls through one provider open one TCP connection, not N."""
    import http.server
    import threading

    connections = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive

        def setup(self):
            connections.append(self.client_address)
            super().setup()

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = json.dumps({"message": {"content": "ok"}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep test output quiet
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = OllamaProvider(base_url=f"http://127.0.0.1:{server.server_port}")
        for _ in range(5):
            assert provider.generate(SYSTEM, USER) == "ok"
    finally:
        server.shutdown()
        server.server_close()
    assert len(connections) == 1


def test_ollama_is_available_requires_a_successful_status(monkeypatch):
    class _Status(FakeStreamResponse):
        def __init__(self, ok: bool):
            super().__init__([])
            self.ok = ok

    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: _Status(False))
    assert OllamaProvider().is_available() is False
    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: _Status(True))
    assert OllamaProvider().is_available() is True
