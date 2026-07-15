
from datetime import datetime, timezone

from app.constants import MAX_HISTORY_TURNS_IN_PROMPT
from app.llm.provider import llm_provider
from app.logging_config import get_logger, log_with_context
from app.models.schemas import ClassificationResult, ReasoningRecord
from app.models.state import SupportState
from app.prompts.prompts import CLASSIFY_SYSTEM_PROMPT, CLASSIFY_USER_TEMPLATE

logger = get_logger(__name__)


async def classify_ticket(state: SupportState) -> SupportState:
    """Classifies the ticket's category, urgency, and sentiment, and writes a short summary into state."""
    log_with_context(
        logger,
        "INFO",
        "TICKET-CLASSIFY: Starting classification (classify.py classify_ticket)",
        context={"session_id": state["session_id"], "ticket_id": state["ticket_id"]},
    )

    history_text = _format_history_for_prompt(state.get("history", []))
    user_prompt = CLASSIFY_USER_TEMPLATE.format(
        history_text=history_text,
        message=state["message"],
    )
    messages = [
        {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    result: ClassificationResult = await llm_provider.complete_structured(
        messages, ClassificationResult
    )

    log_with_context(
        logger,
        "INFO",
        "TICKET-CLASSIFY: Classification complete (classify.py classify_ticket)",
        context={
            "session_id": state["session_id"],
            "ticket_id": state["ticket_id"],
            "category": result.category,
            "urgency": result.urgency,
            "sentiment": result.sentiment,
        },
    )

    reasoning_trace = state.get("reasoning_trace", [])
    reasoning_trace.append(
        ReasoningRecord(
            node_name="classify",
            response_type="classification",
            reasoning_summary=result.reasoning,
            timestamp=datetime.now(timezone.utc).isoformat(),
        ).model_dump()
    )

    return {
        **state,
        "category": result.category,
        "urgency": result.urgency,
        "sentiment": result.sentiment,
        "summary": result.summary,
        "reasoning_trace": reasoning_trace,
    }


def _format_history_for_prompt(history: list[dict]) -> str:
    """Renders the last MAX_HISTORY_TURNS_IN_PROMPT session turns as plain text for prompt context."""
    if not history:
        return "(no prior turns)"
    recent_turns = history[-MAX_HISTORY_TURNS_IN_PROMPT:]
    lines: list[str] = []
    for turn in recent_turns:
        lines.append(f"Customer: {turn.get('customer_message', '')}")
        if turn.get("assistant_response"):
            lines.append(f"Assistant: {turn.get('assistant_response')}")
    return "\n".join(lines)
