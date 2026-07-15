
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from app.api.routes import router
from app.logging_config import get_logger, log_with_context

logger = get_logger(__name__)


from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from app.graph.workflow import build_support_graph
from pathlib import Path
from app.config import settings

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure data directory exists
    directory = Path("data")
    if not directory.is_absolute():
        directory = Path.cwd() / directory
    directory.mkdir(parents=True, exist_ok=True)
    
    async with AsyncSqliteSaver.from_conn_string("data/checkpoints.db") as checkpointer:
        app.state.support_graph = build_support_graph(checkpointer)
        log_with_context(logger, "INFO", "APP-LIFECYCLE: Backend starting up (main.py lifespan)")
        yield
    log_with_context(logger, "INFO", "APP-LIFECYCLE: Backend shutting down (main.py lifespan)")


app = FastAPI(
    title="TaskFlow AI Support Ticket System",
    description="LangGraph + LiteLLM (Z.ai) powered support ticket resolution backend.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next) -> Response:
    """Logs every request's method, path, status code, and latency."""
    start_time = time.monotonic()
    response = await call_next(request)
    elapsed_seconds = time.monotonic() - start_time

    log_with_context(
        logger,
        "INFO",
        "HTTP-REQUEST: Request completed (main.py log_requests)",
        context={
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "latency_seconds": round(elapsed_seconds, 3),
        },
    )
    return response


app.include_router(router)
