
from datetime import datetime, timezone

from app.constants import MAX_HISTORY_TURNS_IN_PROMPT
from app.data.faqs import get_faqs_as_prompt_block
from app.llm.provider import llm_provider
from app.logging_config import get_logger, log_with_context
from app.models.schemas import GenerationResult, ReasoningRecord
from app.models.state import SupportState
from app.prompts.prompts import (
    GENERATE_REVISION_NOTE_TEMPLATE,
    GENERATE_SYSTEM_PROMPT,
    GENERATE_USER_TEMPLATE,
)

logger = get_logger(__name__)


async def generate_response(state: SupportState) -> SupportState:
    """Generates (or regenerates, on retry) the draft customer-facing response and increments retry_count."""
    retry_count = state.get("retry_count", 0) + 1

    log_with_context(
        logger,
        "INFO",
        f"RESPONSE-GENERATE: Starting generation attempt {retry_count} (generate.py generate_response)",
        context={
            "session_id": state["session_id"],
            "ticket_id": state["ticket_id"],
            "category": state.get("category"),
            "retry_count": retry_count,
        },
    )

    faq_text = await get_faqs_as_prompt_block()
    history_text = _format_history_for_prompt(state.get("history", []))
    revision_note = _build_revision_note(state, retry_count)

    user_prompt = GENERATE_USER_TEMPLATE.format(
        history_text=history_text,
        message=state["message"],
        category=state.get("category"),
        summary=state.get("summary"),
        category_instructions=state.get("category_instructions", ""),
        faq_text=faq_text,
        revision_note=revision_note,
    )
    messages = [
        {"role": "system", "content": GENERATE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    result: GenerationResult = await llm_provider.complete_structured(
        messages, GenerationResult
    )

    log_with_context(
        logger,
        "INFO",
        f"RESPONSE-GENERATE: Draft produced on attempt {retry_count} (generate.py generate_response)",
        context={"session_id": state["session_id"], "retry_count": retry_count, "draft_length": len(result.response)},
    )

    reasoning_trace = state.get("reasoning_trace", [])
    reasoning_trace.append(
        ReasoningRecord(
            node_name="generate",
            response_type="generation",
            reasoning_summary=result.reasoning,
            timestamp=datetime.now(timezone.utc).isoformat(),
        ).model_dump()
    )

    return {
        **state,
        "draft_response": result.response,
        "selected_faq_ids": result.used_faq_ids,
        "is_grounded": result.is_grounded,
        "retry_count": retry_count,
        "reasoning_trace": reasoning_trace,
    }


def _build_revision_note(state: SupportState, retry_count: int) -> str:
    """Builds the revision context block when regenerating after judge feedback; empty string on the first attempt."""
    if not state.get("judge_feedback"):
        return ""
    return GENERATE_REVISION_NOTE_TEMPLATE.format(
        previous_draft=state.get("draft_response", ""),
        judge_feedback=state["judge_feedback"],
        retry_count=retry_count,
    )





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
