
from app.logging_config import get_logger, log_with_context
from app.models.state import SupportState

logger = get_logger(__name__)


async def finalize(state: SupportState) -> SupportState:
    """Sets the approved final status/response once the judge has approved a draft."""
    retry_count = state.get("retry_count", 1)
    status = "approved" if retry_count <= 1 else "revised_approved"

    log_with_context(
        logger,
        "INFO",
        f"TICKET-FINALIZE: Finalized with status {status} (finalize.py finalize)",
        context={
            "session_id": state["session_id"],
            "ticket_id": state["ticket_id"],
            "retry_count": retry_count,
            "judge_score": state.get("judge_score"),
        },
    )

    return {
        **state,
        "status": status,
        "human_review_required": False,
        "final_response": state.get("draft_response"),
    }
