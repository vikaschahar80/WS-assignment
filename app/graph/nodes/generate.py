
from app.constants import MAX_HISTORY_TURNS_IN_PROMPT
from app.llm.provider import llm_provider
from app.logging_config import get_logger, log_with_context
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

    faq_text = _format_faqs_for_prompt(state.get("selected_faqs", []))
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

    draft_response = (await llm_provider.complete(messages)).strip()

    log_with_context(
        logger,
        "INFO",
        f"RESPONSE-GENERATE: Draft produced on attempt {retry_count} (generate.py generate_response)",
        context={"session_id": state["session_id"], "retry_count": retry_count, "draft_length": len(draft_response)},
    )

    return {
        **state,
        "draft_response": draft_response,
        "retry_count": retry_count,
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


def _format_faqs_for_prompt(selected_faqs: list[dict]) -> str:
    """Renders the selected FAQ entries as plain text for prompt context; '(none)' if empty."""
    if not selected_faqs:
        return "(none)"
    return "\n\n".join(
        f"[{faq['id']}] Q: {faq['question']}\nA: {faq['answer']}" for faq in selected_faqs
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
