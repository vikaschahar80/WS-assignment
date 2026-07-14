
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException

from app.graph.workflow import run_support_workflow
from app.llm.provider import LLMProviderError
from app.logging_config import get_logger, log_with_context
from app.models.schemas import TicketRequest, TicketResponse
from app.models.state import SupportState
from app.storage.session_store import append_turn_to_session, get_session

logger = get_logger(__name__)

router = APIRouter()


@router.get("/health")
async def check_health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/api/v1/support/tickets/process", response_model=TicketResponse)
async def process_ticket(request: TicketRequest) -> TicketResponse:
    log_with_context(
        logger,
        "INFO",
        "TICKET-API: Received ticket processing request (routes.py process_ticket)",
        context={"session_id": request.session_id, "ticket_id": request.ticket_id},
    )

    existing_session = await get_session(request.session_id)
    history = existing_session.get("turns", []) if existing_session else []

    initial_state: SupportState = {
        "session_id": request.session_id,
        "ticket_id": request.ticket_id,
        "message": request.message,
        "history": history,
        "selected_faq_ids": [],
        "selected_faqs": [],
        "retry_count": 0,
        "best_score": -1,
        "best_response": None,
        "human_review_required": False,
    }

    try:
        result = await run_support_workflow(initial_state)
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

    await append_turn_to_session(request.session_id, _build_session_turn(request, result))

    return TicketResponse(
        session_id=request.session_id,
        ticket_id=request.ticket_id,
        category=result.get("category"),
        urgency=result.get("urgency"),
        sentiment=result.get("sentiment"),
        selected_faq_ids=result.get("selected_faq_ids", []),
        judge_score=result.get("judge_score"),
        retry_count=result.get("retry_count", 0),
        status=result.get("status"),
        human_review_required=result.get("human_review_required", False),
        response=result.get("final_response", ""),
    )


@router.get("/api/v1/support/sessions/{session_id}")
async def get_session_history(session_id: str) -> dict[str, Any]:
    session = await get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


def _build_session_turn(request: TicketRequest, result: SupportState) -> dict[str, Any]:
    """Builds the persisted-turn dict from the request and the completed workflow result."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_id": request.ticket_id,
        "customer_message": request.message,
        "category": result.get("category"),
        "urgency": result.get("urgency"),
        "sentiment": result.get("sentiment"),
        "selected_faq_ids": result.get("selected_faq_ids", []),
        "assistant_response": result.get("final_response"),
        "judge_score": result.get("judge_score"),
        "judge_feedback": result.get("judge_feedback"),
        "retry_count": result.get("retry_count", 0),
        "status": result.get("status"),
        "human_review_required": result.get("human_review_required", False),
    }
