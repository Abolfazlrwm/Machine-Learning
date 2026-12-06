"""Ollama provider — local, free, no API key required.

Prerequisites: install Ollama (https://ollama.com), then
    ollama pull llama3.1
    ollama serve
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import requests

from .base import LLMProvider, ProviderError
from .http import SessionPool


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1",
                 timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._sessions = SessionPool()  # keep-alive connections, one Session per thread

    def generate(self, system: str, user: str, temperature: float = 0.2) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        }
        with self._sessions.get().post(
            f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
        ) as response:
            response.raise_for_status()
            body = response.json()
        if body.get("error"):
            raise ProviderError(f"ollama error: {body['error']}")
        content = (body.get("message") or {}).get("content")
        if not content:
            raise ProviderError("empty completion from ollama")
        return content.strip()

    def stream(self, system: str, user: str, temperature: float = 0.2) -> Iterator[str]:
        """Yield deltas from Ollama's NDJSON chat stream.

        Each response line is one JSON object: ``{"message": {"content":
        "..."}, "done": false}`` while generating, then a final ``done:
        true`` record that carries only token stats. Every non-empty
        ``message.content`` is yielded as one delta; concatenating the
        yielded deltas reproduces the full reply byte-for-byte. An
        ``{"error": ...}`` record (e.g. the model runner crashed mid-answer)
        raises :class:`ProviderError` — it used to be ignored, so a truncated
        answer looked complete and was cached. The response is closed when
        the consumer stops early.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": True,
            "options": {"temperature": temperature},
        }
        with self._sessions.get().post(
            f"{self.base_url}/api/chat", json=payload, timeout=self.timeout, stream=True
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                record = json.loads(line)
                if record.get("error"):
                    raise ProviderError(f"ollama error: {record['error']}")
                content = (record.get("message") or {}).get("content")
                if content:
                    yield content

    def is_available(self) -> bool:
        """True when the server answers its model-list endpoint successfully."""
        try:
            with self._sessions.get().get(f"{self.base_url}/api/tags", timeout=3) as response:
                return response.ok  # a 404 means a wrong base URL, not "available"
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        with self._sessions.get().get(f"{self.base_url}/api/tags", timeout=5) as response:
            response.raise_for_status()
            return [m["name"] for m in response.json().get("models", [])]
