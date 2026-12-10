"""FastAPI app entrypoint."""

import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from app.api import ask, health, ingest
from app.config import get_settings
from app.observability.logging import get_logger, request_id_var, setup_logging

log = get_logger("http")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from openai import AsyncOpenAI
    from app.rag.pipeline import RagPipeline
    from app.rag.vectorstore import VectorStore
    from app.services.llm_client import LLMClient

    settings = get_settings()
    setup_logging()

    app.state.settings = settings
    app.state.llm_client = AsyncOpenAI(
        api_key=settings.openai_api_key,
        timeout=settings.llm_timeout_seconds,
    )
    app.state.llm = LLMClient(app.state.llm_client, settings)
    app.state.vector_store = VectorStore(settings.chroma_path)
    app.state.pipeline = RagPipeline(
        llm=app.state.llm,
        vector_store=app.state.vector_store,
        settings=settings,
    )
    yield
    await app.state.llm_client.close()


app = FastAPI(title="FindDoc Assistant", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    rid = uuid.uuid4().hex[:12]
    request.state.request_id = rid
    token = request_id_var.set(rid)
    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        log.info(
            "http_request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": status_code,
                "latency_ms": latency_ms,
            },
        )
        request_id_var.reset(token)


def _error(status_code: int, error_type: str, message) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"type": error_type, "message": message}},
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return _error(exc.status_code, "http_error", exc.detail)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return _error(422, "validation_error", str(exc.errors()))


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return _error(500, "internal_error", str(exc))


app.include_router(health.router)
app.include_router(ask.router)
app.include_router(ingest.router)
