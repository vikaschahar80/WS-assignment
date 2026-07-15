
from datetime import datetime, timezone
from typing import Optional

from app.config import settings
from app.data.faqs import get_faqs_by_ids
from app.llm.provider import llm_provider
from app.logging_config import get_logger, log_with_context
from app.models.schemas import JudgeResult, ReasoningRecord
from app.models.state import SupportState
from app.prompts.prompts import JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEMPLATE

logger = get_logger(__name__)


async def judge_response(state: SupportState) -> SupportState:
    """Evaluates the current draft_response and records score/decision/feedback, tracking the best draft seen so far."""
    log_with_context(
        logger,
        "INFO",
        f"RESPONSE-JUDGE: Evaluating draft on attempt {state.get('retry_count', 0)} (judge.py judge_response)",
        context={"session_id": state["session_id"], "ticket_id": state["ticket_id"]},
    )

    cited_faqs = await get_faqs_by_ids(state.get("selected_faq_ids", []))
    faq_text = _format_faqs_for_prompt(cited_faqs)
    user_prompt = JUDGE_USER_TEMPLATE.format(
        message=state["message"],
        category=state.get("category"),
        category_instructions=state.get("category_instructions", ""),
        faq_text=faq_text,
        draft_response=state.get("draft_response", ""),
    )
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    result: JudgeResult = await llm_provider.complete_structured(messages, JudgeResult)

    log_with_context(
        logger,
        "INFO",
        f"RESPONSE-JUDGE: Judge decision is {result.decision} (judge.py judge_response)",
        context={"session_id": state["session_id"], "score": result.score, "decision": result.decision},
    )

    best_score, best_response = _track_best_draft(state, result.score)

    reasoning_trace = state.get("reasoning_trace", [])
    reasoning_trace.append(
        ReasoningRecord(
            node_name="judge",
            response_type="judge_evaluation",
            reasoning_summary=result.reasoning,
            timestamp=datetime.now(timezone.utc).isoformat(),
        ).model_dump()
    )

    return {
        **state,
        "judge_score": result.score,
        "judge_decision": result.decision,
        "judge_feedback": result.feedback,
        "best_score": best_score,
        "best_response": best_response,
        "reasoning_trace": reasoning_trace,
    }


def _track_best_draft(state: SupportState, latest_score: int) -> tuple[int, Optional[str]]:
    """Compares the latest judge score against the best seen so far and returns the winning (score, draft) pair."""
    best_score = state.get("best_score", -1)
    best_response = state.get("best_response")
    if latest_score > best_score:
        return latest_score, state.get("draft_response")
    return best_score, best_response


def _format_faqs_for_prompt(selected_faqs: list[dict]) -> str:
    """Renders the selected FAQ entries as plain text for prompt context; '(none)' if empty."""
    if not selected_faqs:
        return "(none)"
    return "\n\n".join(
        f"[{faq['id']}] Q: {faq['question']}\nA: {faq['answer']}" for faq in selected_faqs
    )


def determine_judge_route(state: SupportState) -> str:
    """
    Conditional edge after judge evaluation. Approve -> finalize. Revise with
    retries remaining -> generate again. Revise with the retry limit reached
    -> escalate to human review, carrying forward the best draft seen so far.
    """
    if state.get("judge_decision") == "approve":
        return "end"

    retry_count = state.get("retry_count", 0)
    if retry_count >= settings.MAX_JUDGE_RETRIES:
        log_with_context(
            logger,
            "INFO",
            f"RESPONSE-JUDGE: Retry limit {settings.MAX_JUDGE_RETRIES} reached, escalating (judge.py determine_judge_route)",
            context={"session_id": state["session_id"], "retry_count": retry_count},
        )
        return "escalate"

    log_with_context(
        logger,
        "INFO",
        "RESPONSE-JUDGE: Revision requested, regenerating (judge.py determine_judge_route)",
        context={"session_id": state["session_id"], "retry_count": retry_count},
    )
    return "generate"
