"""Index v2 application factory (the modular enterprise API).

The legacy single-file app in ./main.py remains runnable; endpoints migrate
here under /api/v1 incrementally.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api.errors import register_error_handlers
from app.api.v1.routes import auth, chat, documents, evaluations, organizations
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.responses import ok

WEB_UI = Path(__file__).parent / "web" / "index.html"


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging("DEBUG" if settings.debug else "INFO")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if settings.reranker == "cross-encoder":
            # Load the model before serving, so no request pays the download/load cost.
            from starlette.concurrency import run_in_threadpool

            from app.api.v1.providers import get_pipeline
            await run_in_threadpool(get_pipeline().reranker.warmup)
        worker_task, stop = None, None
        if settings.worker_enabled:
            import asyncio

            from app.worker.runner import from_settings
            stop = asyncio.Event()
            worker_task = asyncio.create_task(from_settings().run(stop))
        yield
        if worker_task is not None:
            stop.set()
            try:
                await asyncio.wait_for(worker_task, timeout=30)
            except asyncio.TimeoutError:
                # Mid-job: its lease expires and another worker picks the job up.
                worker_task.cancel()

    app = FastAPI(title="Index — Knowledge Intelligence Platform", version="2.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )
    register_error_handlers(app)

    app.include_router(auth.router, prefix="/api/v1")
    app.include_router(organizations.router, prefix="/api/v1")
    app.include_router(chat.router, prefix="/api/v1")
    app.include_router(documents.router, prefix="/api/v1")
    app.include_router(evaluations.router, prefix="/api/v1")

    @app.get("/api/v1/health")
    async def health():
        return ok({"status": "ok", "service": settings.app_name})

    @app.get("/", include_in_schema=False)
    async def web_ui():
        # One static page; it talks to /api/v1 with the user's bearer token.
        return FileResponse(WEB_UI, headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
