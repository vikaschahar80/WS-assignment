
from app.data.faqs import get_faqs_as_prompt_block, get_faqs_by_ids
from app.llm.provider import llm_provider
from app.logging_config import get_logger, log_with_context
from app.models.schemas import FaqSelectionResult
from app.models.state import SupportState
from app.prompts.prompts import SELECT_FAQ_SYSTEM_PROMPT, SELECT_FAQ_USER_TEMPLATE

logger = get_logger(__name__)


async def select_faq(state: SupportState) -> SupportState:
    """Selects the FAQ entries (by ID) relevant to this ticket, using the full FAQ set as LLM context."""
    log_with_context(
        logger,
        "INFO",
        "FAQ-SELECT: Starting FAQ selection (select_faq.py select_faq)",
        context={"session_id": state["session_id"], "category": state.get("category")},
    )

    faq_block = await get_faqs_as_prompt_block()
    user_prompt = SELECT_FAQ_USER_TEMPLATE.format(
        faq_block=faq_block,
        summary=state.get("summary"),
        category=state.get("category"),
        message=state["message"],
    )
    messages = [
        {"role": "system", "content": SELECT_FAQ_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    result: FaqSelectionResult = await llm_provider.complete_structured(
        messages, FaqSelectionResult
    )
    selected_faqs = await get_faqs_by_ids(result.faq_ids)

    if not selected_faqs:
        log_with_context(
            logger,
            "WARNING",
            "FAQ-SELECT: No relevant FAQ found, will escalate (select_faq.py select_faq)",
            context={"session_id": state["session_id"], "ticket_id": state["ticket_id"]},
        )
    else:
        log_with_context(
            logger,
            "INFO",
            "FAQ-SELECT: FAQ entries selected (select_faq.py select_faq)",
            context={
                "session_id": state["session_id"],
                "selected_faq_ids": [faq["id"] for faq in selected_faqs],
            },
        )

    return {
        **state,
        "selected_faq_ids": [faq["id"] for faq in selected_faqs],
        "selected_faqs": selected_faqs,
    }


def determine_faq_route(state: SupportState) -> str:
    """Conditional edge: routes to escalate if no FAQ matched, otherwise to generate."""
    if not state.get("selected_faq_ids"):
        return "escalate"
    return "generate"
