import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import Request

from app.graph.workflow import run_support_workflow
from app.logging_config import get_logger, log_with_context
from app.models.schemas import TicketRequest, TicketResponse
from app.models.state import SupportState
from app.storage.crud import append_turn_to_session, get_session

logger = get_logger(__name__)


async def _should_resume_thread(ticket_id: str, request: Request, history: list[dict]) -> tuple[bool, str]:
    """Determines whether to resume an existing thread or start a new one, returning (is_resuming, thread_id)."""
    terminal_statuses = {"approved", "revised_approved", "human_review"}
    has_terminal = any(
        turn.get("ticket_id") == ticket_id and turn.get("status") in terminal_statuses
        for turn in history
    )
    
    if has_terminal:
        # Already finished in the past. Must be a completely new run for the same ID.
        new_thread_id = f"{ticket_id}:{uuid.uuid4().hex[:8]}"
        log_with_context(logger, "INFO", "ROUTING: Ticket has terminal status, starting fresh thread (ticket_service.py _should_resume_thread)")
        return False, new_thread_id

    # Check if a checkpoint exists for the base ticket_id
    checkpointer = request.app.state.support_graph.checkpointer
    config = {"configurable": {"thread_id": ticket_id}}
    checkpoint_tuple = await checkpointer.aget_tuple(config)
    
    if checkpoint_tuple is not None:
        log_with_context(logger, "INFO", "ROUTING: Prior checkpoint exists without terminal status, resuming (ticket_service.py _should_resume_thread)")
        return True, ticket_id
        
    log_with_context(logger, "INFO", "ROUTING: No checkpoint and no terminal status, starting new thread (ticket_service.py _should_resume_thread)")
    return False, ticket_id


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


async def process_ticket_service(request: TicketRequest, req: Request) -> TicketResponse:
    log_with_context(
        logger,
        "INFO",
        "TICKET-API: Received ticket processing request (ticket_service.py process_ticket_service)",
        context={"session_id": request.session_id, "ticket_id": request.ticket_id},
    )

    existing_session = await get_session(request.session_id)
    history = existing_session.get("turns", []) if existing_session else []

    is_resuming, thread_id = await _should_resume_thread(request.ticket_id, req, history)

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
        "reasoning_trace": [],
        "is_grounded": True,
    }

    compiled_graph = req.app.state.support_graph

    input_data = None if is_resuming else initial_state
    result = await run_support_workflow(compiled_graph, input_data, thread_id)

    turn = _build_session_turn(request, result)
    turn["reasoning_trace"] = result.get("reasoning_trace", [])
    await append_turn_to_session(request.session_id, turn)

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
