
from app.logging_config import get_logger, log_with_context
from app.models.state import SupportState

logger = get_logger(__name__)

_FALLBACK_HUMAN_REVIEW_MESSAGE = (
    "Thank you for contacting TaskFlow support. Your request requires review by "
    "a member of our support team before we can respond further. We appreciate "
    "your patience and will follow up as soon as possible."
)


async def escalate(state: SupportState) -> SupportState:
    """Marks the ticket for human review, logs the reason, and returns the best available draft response."""
    reason = _determine_escalation_reason(state)

    log_with_context(
        logger,
        "ERROR",
        "TICKET-ESCALATE: Human review required (escalate.py escalate)",
        context={
            "session_id": state["session_id"],
            "ticket_id": state["ticket_id"],
            "category": state.get("category"),
            "reason": reason,
        },
    )
    print(f"\n[HUMAN REVIEW] session={state['session_id']} ticket={state['ticket_id']} reason={reason}\n")

    best_response = state.get("best_response") or state.get("draft_response")

    return {
        **state,
        "status": "human_review",
        "human_review_required": True,
        "human_review_reason": reason,
        "final_response": best_response if best_response else _FALLBACK_HUMAN_REVIEW_MESSAGE,
    }


def _determine_escalation_reason(state: SupportState) -> str:
    """Derives a human-readable reason for the escalation from the current state."""
    if state.get("category") == "security":
        return "Security-related ticket — routed directly to human review."
    if not state.get("selected_faq_ids"):
        return "No relevant FAQ entry found — escalated rather than generating an unsupported answer."
    return (
        f"Judge requested revision {state.get('retry_count', 0)} time(s); "
        f"retry limit reached without approval."
    )
