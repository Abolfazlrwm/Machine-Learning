"""FastAPI application factory: routing, auth, CORS, error model, health."""
from __future__ import annotations

import hmac
import logging
import os
import re
import time
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .exceptions import APIError
from .metrics import metrics as default_metrics
from .routers import rag, sms, stock
from .schemas import HealthResponse
from .services import ServiceRegistry

logger = logging.getLogger("serving")
logging.basicConfig(level=os.environ.get("SERVING_LOG_LEVEL", "INFO"))

# Metric label values must come from a *bounded* set — every distinct label
# combination is a new time series held in memory forever. Request paths
# that match no route and non-standard methods are client-controlled, so
# they collapse into one sentinel value each instead of minting series.
UNMATCHED_ROUTE = "<unmatched>"
_KNOWN_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
# Client-supplied X-Request-ID values are echoed in headers, logs and JSON
# bodies; only accept a conservative token grammar, otherwise mint our own.
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")
# Stable machine-readable codes for framework-raised HTTP errors, so *every*
# error body has the documented {"error": {"code", "message"}} shape.
_HTTP_ERROR_CODES = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    429: "RATE_LIMITED",
}


def _error_body(code: str, message: str, **extra) -> dict:
    return {"error": {"code": code, "message": message, **extra}}


def _request_id(request: Request) -> str:
    """The caller's X-Request-ID when well-formed, else a fresh UUID4 hex."""
    supplied = request.headers.get("x-request-id", "")
    return supplied if _REQUEST_ID_RE.fullmatch(supplied) else uuid.uuid4().hex


def _method_label(method: str) -> str:
    return method if method in _KNOWN_METHODS else "OTHER"


def _loggable(value: str) -> str:
    """Escape control characters (CR/LF/ESC...) in client-controlled log values.

    ``scope["path"]`` is percent-decoded, so ``%0A`` in a URL arrives as a real
    newline that could otherwise forge extra log lines.
    """
    return value.encode("unicode_escape").decode("ascii") if not value.isprintable() else value


def _verify_api_key(api_key: str | None):
    """Build the X-API-Key dependency (only when a key is configured)."""

    async def verify(x_api_key: str | None = Header(default=None)) -> None:
        # Constant-time comparison so a caller cannot measure how many key
        # bytes matched and reconstruct the value byte by byte.
        if api_key and (x_api_key is None or not hmac.compare_digest(x_api_key, api_key)):
            raise HTTPException(
                status_code=401,
                detail={"code": "UNAUTHORIZED",
                        "message": "missing or invalid X-API-Key header"},
            )

    return verify


def _route_template(request: Request) -> str:
    """Version-stable route template for metric labels.

    FastAPI >= 0.13x exposes the *router-relative* path on
    ``scope["route"]`` (``/rag/ask``) while older versions expose the
    mounted one (``/v1/rag/ask``). Re-attach the URL prefix so metric
    labels do not depend on the installed FastAPI version.

    Requests that matched no route get :data:`UNMATCHED_ROUTE` — never the
    raw URL, which would let any client create unbounded label values.
    """
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    if not route_path:
        return UNMATCHED_ROUTE
    url_path = request.url.path
    if url_path != route_path and url_path.endswith(route_path):
        return url_path[: len(url_path) - len(route_path)] + route_path
    return route_path


def create_app(
    registry: ServiceRegistry | None = None,
    *,
    api_key: str | None = None,
    metrics=None,
) -> FastAPI:
    """Build the app. ``registry``/``api_key``/``metrics`` are injectable."""
    registry = registry or ServiceRegistry()
    api_key = api_key if api_key is not None else os.environ.get("SERVING_API_KEY") or None
    metrics_reg = metrics if metrics is not None else default_metrics

    app = FastAPI(
        title="ML Portfolio API",
        version=__version__,
        summary="One serving layer for the Persian RAG assistant, the SMS "
                "spam classifier and the stock movement models.",
        description=(
            "Endpoints under `/v1` expose the three model families of this "
            "portfolio. Services whose local artifacts are missing answer "
            "`503` with a machine-readable error code and a fix-it hint."
        ),
        contact={
            "name": "Abolfazl Ranjbaran",
            "url": "https://github.com/Abolfazlrwm/Machine-Learning",
        },
        license_info={
            "name": "MIT",
            "url": "https://github.com/Abolfazlrwm/Machine-Learning/blob/main/LICENSE",
        },
    )
    app.state.registry = registry
    app.state.metrics = metrics_reg
    app.state.started_at = time.monotonic()

    # ---- middleware -----------------------------------------------------
    # The default used to be "*" which allows any website to call the
    # serving endpoints from a browser. The deployment is meant for a known
    # front-end, so the safe default is no cross-origin access at all;
    # operators opt in via CORS_ORIGINS (comma-separated exact origins).
    cors_origins = [
        o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def observe_request(request: Request, call_next):
        """Request ID + latency header + Prometheus metrics in one place."""
        request_id = _request_id(request)
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 - last line of defence, logged below
            # Unhandled errors still get the error envelope, the request id
            # and a metrics sample; the traceback goes to the log only.
            logger.exception(
                "[%s] unhandled error on %s %s",
                request_id[:8], request.method, _loggable(request.url.path),
            )
            response = JSONResponse(
                status_code=500,
                content=_error_body(
                    "INTERNAL_ERROR",
                    "internal server error",
                    request_id=request_id,
                ),
            )
        took_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{took_ms:.1f}"
        # Route template ("/v1/rag/ask") keeps label cardinality bounded;
        # unmatched paths and unknown methods map to fixed sentinels.
        route = _route_template(request)
        method = _method_label(request.method)
        if metrics_reg is not None:
            metrics_reg.inc(
                "http_requests",
                method=method,
                path=route,
                status=str(response.status_code),
            )
            metrics_reg.observe(
                "http_request_duration_seconds",
                took_ms / 1000.0,
                method=method,
                path=route,
            )
        logger.info(
            "[%s] %s %s -> %s (%.1f ms)",
            request_id[:8], method, _loggable(request.url.path),
            response.status_code, took_ms,
        )
        return response

    # ---- error model ----------------------------------------------------
    @app.exception_handler(APIError)
    async def api_error_handler(_request: Request, exc: APIError) -> JSONResponse:
        payload = {"error": {"code": exc.code, "message": exc.message}}
        if exc.hint:
            payload["error"]["hint"] = exc.hint
        return JSONResponse(status_code=exc.status_code, content=payload)

    # Registered on Starlette's base class so routing errors (404 unknown
    # path, 405 wrong method) share the envelope with FastAPI HTTPExceptions.
    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        default_code = _HTTP_ERROR_CODES.get(exc.status_code, "HTTP_ERROR")
        detail: dict[str, object]
        if isinstance(exc.detail, dict):
            detail = dict(exc.detail)
            code = str(detail.pop("code", default_code))
            message = str(detail.pop("message", ""))
        else:
            detail, code, message = {}, default_code, str(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(code, message, **detail),
            headers=getattr(exc, "headers", None),  # e.g. Allow on 405
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Field-level details without echoing the offending input back
        # (it can be large or sensitive); loc/msg/type are what clients need.
        details = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=_error_body("VALIDATION_ERROR", "request validation failed", details=details),
        )

    # ---- routes ---------------------------------------------------------
    # RFC 9116 security.txt: one CRLF-terminated record pointing at the
    # private reporting channel (GitHub security advisories), surfaced where
    # scanners expect it.
    security_txt_body = "\r\n".join([
        "Contact: https://github.com/Abolfazlrwm/Machine-Learning/security/advisories/new",
        "Expires: 2027-06-30T00:00:00.000Z",
        "Preferred-Languages: en, fa",
        "Policy: https://github.com/Abolfazlrwm/Machine-Learning/blob/main/SECURITY.md",
    ]) + "\r\n"
    guard = [Depends(_verify_api_key(api_key))] if api_key else None
    app.include_router(rag.router, prefix="/v1", dependencies=guard)
    app.include_router(sms.router, prefix="/v1", dependencies=guard)
    app.include_router(stock.router, prefix="/v1", dependencies=guard)

    @app.get("/", tags=["meta"])
    async def root() -> dict:
        return {
            "name": "ML Portfolio API",
            "version": __version__,
            "docs": "/docs",
            "health": "/v1/health",
            "endpoints": [
                "/v1/rag/ask", "/v1/sms/classify", "/v1/stock/signal",
                "/v1/metrics",
            ],
        }

    @app.get("/v1/metrics", tags=["meta"])
    async def prometheus_metrics() -> Response:
        """Prometheus text exposition (v0.0.4) — rendered from scratch."""
        return Response(
            content=metrics_reg.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/v1/health", response_model=HealthResponse, tags=["meta"])
    async def health() -> HealthResponse:
        services = registry.statuses()
        return HealthResponse(
            status="ok" if "unavailable" not in services.values() else "degraded",
            version=__version__,
            services=services,  # type: ignore[arg-type]
            uptime_seconds=round(time.monotonic() - app.state.started_at, 3),
        )

    @app.get("/.well-known/security.txt", include_in_schema=False)
    async def security_txt() -> Response:
        """RFC 9116 security.txt — the private reporting channel, surfaced."""
        return Response(content=security_txt_body, media_type="text/plain; charset=utf-8")

    return app


app = create_app()
