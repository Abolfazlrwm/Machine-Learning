"""OpenAI-compatible chat provider.

Works with OpenAI itself *and* any OpenAI-compatible endpoint
(OpenRouter, Groq, Together, local llama.cpp server, ...):

    export OPENAI_API_KEY=...            # required
    export OPENAI_BASE_URL=https://openrouter.ai/api/v1   # optional
    export OPENAI_MODEL=meta-llama/llama-3.1-8b-instruct  # optional
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

from .base import LLMProvider, ProviderError
from .http import SessionPool


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 120,
    ):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )).rstrip("/")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        self._sessions = SessionPool()  # keep-alive connections, one Session per thread
        if not self.api_key:
            raise ValueError(
                "OpenAI provider needs an API key. Set OPENAI_API_KEY "
                "(or pass api_key=...) — works with OpenAI/OpenRouter/Groq keys."
            )

    def generate(self, system: str, user: str, temperature: float = 0.2) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        }
        with self._sessions.get().post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        ) as response:
            response.raise_for_status()
            body = response.json()
        choices = body.get("choices") or []
        content = (choices[0].get("message") or {}).get("content") if choices else None
        if not content:
            reason = choices[0].get("finish_reason") if choices else "no choices"
            raise ProviderError(f"empty completion from the provider (finish_reason={reason})")
        return content.strip()

    def stream(self, system: str, user: str, temperature: float = 0.2) -> Iterator[str]:
        """Yield first-token-fast deltas from the OpenAI-compatible SSE API.

        Parses ``chat/completions`` with ``stream=True``: each ``data:`` line
        carries one JSON chunk whose ``choices[0].delta.content`` holds the
        next text fragment; the sentinel ``data: [DONE]`` ends the stream.
        Empty deltas (role-only first chunks, keep-alives) are skipped, and so
        are chunks without ``choices`` (Azure's content-filter preamble, the
        usage chunk of ``stream_options.include_usage``) — indexing into them
        used to crash the stream. An in-band ``{"error": ...}`` event raises
        :class:`ProviderError`. HTTP failures surface as
        :class:`requests.HTTPError` exactly like :meth:`generate`; a
        mid-stream failure propagates after the deltas already yielded, which
        the caller must treat as a truncated answer. The HTTP response is
        closed when the consumer stops early (client disconnect), returning
        the connection to the pool.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "stream": True,
        }
        with self._sessions.get().post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
            stream=True,
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(decode_unicode=True):
                line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                if not line or not line.startswith("data:"):
                    continue  # keep-alives / SSE comments
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise ProviderError(f"provider stream error: {chunk['error']}")
                choices = chunk.get("choices") or []
                if not choices:
                    continue  # content-filter preamble / usage-only chunk
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    yield content
