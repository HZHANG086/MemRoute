"""Local HTTP adapter for the workshop archive and the offline merchant agent."""

import hashlib
import json
import math
import os
from contextlib import asynccontextmanager, nullcontext
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .serve_store import ArchiveFull, Archives, EventConflict, active_at, lexical_rank

Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Day = Annotated[int, Field(ge=0, le=1_000_000)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Event(StrictBody):
    id: Name
    key: Name
    day: Day
    value: Text | None
    source: Literal["owner", "guest"] = "owner"


class Append(StrictBody):
    scope: Name
    events: list[Event] = Field(min_length=1, max_length=64)


class Search(StrictBody):
    scope: Name
    query: Text
    as_of_day: Day = 1_000_000
    k: int = Field(default=5, ge=1, le=20)


class Replay(StrictBody):
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    policy: Literal["adaptive", "recent", "full", "no_retry", "no_authority", "arrival"] = (
        "adaptive"
    )
    scenario: Literal["late", "paused", "revoked", "correction", "clutter", "resume"] = "late"


def _trace_provider():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    return provider


def _cache_client(url):
    from redis import Redis
    from redis.backoff import NoBackoff
    from redis.retry import Retry

    return Redis.from_url(
        url, socket_connect_timeout=0.2, socket_timeout=0.2, retry=Retry(NoBackoff(), 0)
    )


def cached_ranks(cache, body, revision, active):
    """Redis only stores ranks, never texts. Every read uses an atomic SQL snapshot."""
    if cache is None or not active:
        return lexical_rank(body.query, active, body.k), "bypass"
    from redis.exceptions import RedisError

    digest = hashlib.sha256(body.model_dump_json().encode()).hexdigest()
    key = f"memroute:v2:{revision}:{digest}"
    try:
        raw = cache.get(key)
        if raw is not None:
            rows = json.loads(raw)
            if (
                isinstance(rows, list)
                and len(rows) <= body.k
                and all(
                    type(i) is int
                    and 0 <= i < len(active)
                    and type(score) in (float, int)
                    and math.isfinite(score)
                    and score > 0
                    for i, score in rows
                )
            ):
                return rows, "hit"
    except (RedisError, ValueError, TypeError, OverflowError):
        return lexical_rank(body.query, active, body.k), "fallback"
    rows = lexical_rank(body.query, active, body.k)
    try:
        cache.setex(key, 60, json.dumps(rows))
    except RedisError:
        return rows, "fallback"
    return rows, "miss"


def create_app(path=None, *, postgres=None, redis_url=None, trace=None):
    @asynccontextmanager
    async def lifespan(app):
        use_pg = (
            os.getenv("MR_STORE", "sqlite")
            if postgres is None
            else ("postgres" if postgres else "sqlite")
        )
        if use_pg not in {"sqlite", "postgres"}:
            raise ValueError("MR_STORE must be sqlite or postgres")
        app.state.store = Archives(
            path or os.getenv("MR_DB", "runs/serve.sqlite"), use_pg == "postgres"
        )
        url = os.getenv("MR_REDIS_URL") if redis_url is None else redis_url
        app.state.cache = _cache_client(url) if url else None
        enabled = os.getenv("MR_TRACE") == "1" if trace is None else trace
        provider = _trace_provider() if enabled else None
        app.state.tracer = provider.get_tracer("memroute") if provider else None
        try:
            yield
        finally:
            if app.state.cache is not None:
                app.state.cache.close()
            if provider:
                provider.shutdown()

    app = FastAPI(
        title="MemRoute local lab",
        version="2.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def bound_requests(request: Request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and origin != "http://" + request.headers.get("host", ""):
                return Response(status_code=403)
            if (
                request.headers.get("content-type", "").split(";")[0].strip().lower()
                != "application/json"
            ):
                return Response(status_code=415)
            length = request.headers.get("content-length", "")
            if (
                not length.isascii()
                or not length.isdigit()
                or "transfer-encoding" in request.headers
            ):
                return Response(status_code=411)
            if len(length) > 6 or int(length) > 131072:
                return Response(status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, error):
        return JSONResponse(
            status_code=422, content={"detail": "Invalid request. See /openapi.json."}
        )

    def span(operation):
        tracer = app.state.tracer
        return (
            tracer.start_as_current_span(
                operation, record_exception=False, set_status_on_exception=False
            )
            if tracer
            else nullcontext()
        )

    @app.get("/health")
    def health():
        try:
            app.state.store.healthy()
        except Exception as exc:
            raise HTTPException(503, "Archive unavailable") from exc
        return {
            "status": "ok",
            "store": "postgres" if app.state.store.postgres else "sqlite",
            "redis_configured": app.state.cache is not None,
        }

    @app.post("/v2/memories")
    def append(body: Append):
        with span("memory.append"):
            try:
                return app.state.store.append(body.scope, [e.model_dump() for e in body.events])
            except EventConflict:
                raise HTTPException(409, "Conflicting event ID") from None
            except ArchiveFull:
                raise HTTPException(409, "512 events per scope") from None

    @app.post("/v2/search")
    def search(body: Search):
        with span("memory.search") as current:
            revision, events = app.state.store.read(body.scope)
            active = active_at(events, body.as_of_day)
            ranks, cache_status = cached_ranks(app.state.cache, body, revision, active)
            if current:
                current.set_attribute("memory.active_count", len(active))
                current.set_attribute("memory.cache", cache_status)
            return {
                "revision": revision,
                "cache": cache_status,
                "hits": [dict(active[i], score=score) for i, score in ranks],
            }

    @app.post("/v2/simulate")
    def simulate(body: Replay):
        from .merchant import replay

        with span("merchant.replay") as current:
            result = replay(**body.model_dump())
            if current:
                current.set_attribute("merchant.steps", len(result["trace"]))
                current.set_attribute("merchant.success", result["success"])
            return result

    return app


app = create_app()
