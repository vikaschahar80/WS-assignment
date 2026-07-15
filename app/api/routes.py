from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.llm.provider import LLMProviderError
from app.logging_config import get_logger, log_with_context
from app.models.schemas import TicketRequest, TicketResponse
from app.storage.crud import get_session
from app.services.ticket_service import process_ticket_service

logger = get_logger(__name__)

router = APIRouter()


@router.get("/health")
async def check_health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/api/v1/support/tickets/process", response_model=TicketResponse)
async def process_ticket(request: TicketRequest, req: Request) -> TicketResponse:
    try:
        return await process_ticket_service(request, req)
    except LLMProviderError as exc:
        log_with_context(
            logger,
            "ERROR",
            "TICKET-API: LLM provider error while processing ticket (routes.py process_ticket)",
            context={"session_id": request.session_id, "ticket_id": request.ticket_id, "error": str(exc)},
        )
        raise HTTPException(status_code=502, detail="Upstream LLM provider error.") from exc
    except Exception as exc:  # noqa: BLE001 - translated into a generic 500, details stay server-side
        log_with_context(
            logger,
            "ERROR",
            "TICKET-API: Unhandled error while processing ticket (routes.py process_ticket)",
            context={"session_id": request.session_id, "ticket_id": request.ticket_id, "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail="Internal error processing ticket.") from exc


@router.get("/api/v1/support/sessions/{session_id}")
async def get_session_history(session_id: str) -> dict[str, Any]:
    session = await get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session
