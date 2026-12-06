"""Pure-ASGI middleware for the serving layer."""
from __future__ import annotations

from fastapi import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

TOO_LARGE_CODE = "PAYLOAD_TOO_LARGE"


def _too_large_message(max_bytes: int) -> str:
    return f"request body exceeds the {max_bytes}-byte limit"


class BodySizeLimitMiddleware:
    """Reject request bodies larger than ``max_bytes`` with **413**.

    Without a limit the server buffers any body a client sends before
    validation runs — a cheap memory-exhaustion lever. A declared
    ``Content-Length`` above the limit is refused before reading a byte;
    bodies without one (chunked transfer) are counted as they arrive and cut
    off as soon as the limit is crossed. ``max_bytes <= 0`` disables the check.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return

        declared = None
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                declared = value
                break
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                length = -1
            if length < 0:
                await self._reject(scope, receive, send, 400, "BAD_REQUEST",
                                   "invalid Content-Length header")
                return
            if length > self.max_bytes:
                await self._reject(scope, receive, send, 413, TOO_LARGE_CODE,
                                   _too_large_message(self.max_bytes))
                return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # An HTTPException survives FastAPI's body parsing (other
                    # errors there become a generic 400) and reaches the
                    # app's error handler -> 413 with the shared envelope.
                    raise HTTPException(
                        status_code=413,
                        detail={"code": TOO_LARGE_CODE, "message": _too_large_message(self.max_bytes)},
                    )
            return message

        await self.app(scope, limited_receive, send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send,
                      status: int, code: str, message: str) -> None:
        response = JSONResponse(
            status_code=status,
            content={"error": {"code": code, "message": message}},
            headers={"Connection": "close"},
        )
        await response(scope, receive, send)
