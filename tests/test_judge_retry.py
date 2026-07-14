"""
Tests: judge approval, revision flow, and retry-limit escalation.
"""
from unittest.mock import AsyncMock

import pytest

from app.llm.provider import llm_provider
from app.models.schemas import ClassificationResult, FaqSelectionResult, JudgeResult
from app.graph.workflow import run_support_workflow


def _base_state(message="test message"):
    return {
        "session_id": "SESSION-JUDGE-TEST",
        "ticket_id": "TICKET-JUDGE-1",
        "message": message,
        "history": [],
        "selected_faq_ids": [],
        "selected_faqs": [],
        "retry_count": 0,
        "best_score": -1,
        "best_response": None,
        "human_review_required": False,
    }


def _classify_and_faq_mocks(classify_result, faq_result, judge_sequence):
    """
    judge_sequence: list of JudgeResult objects returned in order across
    successive judge calls.
    """
    judge_iter = iter(judge_sequence)

    async def fake_structured(messages, schema_model, max_parse_retries=1):
        if schema_model is ClassificationResult:
            return classify_result
        if schema_model is FaqSelectionResult:
            return faq_result
        if schema_model is JudgeResult:
            return next(judge_iter)
        raise AssertionError("unexpected schema")

    return fake_structured


@pytest.mark.asyncio
async def test_judge_approval_first_try(monkeypatch):
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="How to create a project."
    )
    faq_result = FaqSelectionResult(faq_ids=["FAQ-027"])
    judges = [JudgeResult(score=9, decision="approve", feedback="Good.")]

    monkeypatch.setattr(
        llm_provider,
        "complete_structured",
        AsyncMock(side_effect=_classify_and_faq_mocks(classify_result, faq_result, judges)),
    )
    monkeypatch.setattr(llm_provider, "complete", AsyncMock(return_value="Here's how to create a project..."))

    result = await run_support_workflow(_base_state(message="How do I create a new project?"))

    assert result["status"] == "approved"
    assert result["retry_count"] == 1
    assert result["human_review_required"] is False


@pytest.mark.asyncio
async def test_judge_revision_then_approval(monkeypatch):
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="Export project data."
    )
    faq_result = FaqSelectionResult(faq_ids=["FAQ-028"])
    judges = [
        JudgeResult(score=4, decision="revise", feedback="Too vague, mention export formats."),
        JudgeResult(score=9, decision="approve", feedback="Better now."),
    ]

    monkeypatch.setattr(
        llm_provider,
        "complete_structured",
        AsyncMock(side_effect=_classify_and_faq_mocks(classify_result, faq_result, judges)),
    )
    monkeypatch.setattr(
        llm_provider,
        "complete",
        AsyncMock(side_effect=["Draft 1", "Draft 2 - improved"]),
    )

    result = await run_support_workflow(_base_state(message="How do I export my project data?"))

    assert result["status"] == "revised_approved"
    assert result["retry_count"] == 2
    assert result["human_review_required"] is False
    assert result["final_response"] == "Draft 2 - improved"


@pytest.mark.asyncio
async def test_retry_limit_reached_escalates(monkeypatch):
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="Ambiguous request."
    )
    faq_result = FaqSelectionResult(faq_ids=["FAQ-027"])
    # 3 revise decisions in a row -> should hit MAX_JUDGE_RETRIES=3 and escalate
    judges = [
        JudgeResult(score=3, decision="revise", feedback="Needs work 1"),
        JudgeResult(score=5, decision="revise", feedback="Needs work 2"),
        JudgeResult(score=6, decision="revise", feedback="Needs work 3"),
    ]

    monkeypatch.setattr(
        llm_provider,
        "complete_structured",
        AsyncMock(side_effect=_classify_and_faq_mocks(classify_result, faq_result, judges)),
    )
    monkeypatch.setattr(
        llm_provider,
        "complete",
        AsyncMock(side_effect=["Draft A", "Draft B", "Draft C"]),
    )

    result = await run_support_workflow(_base_state(message="Something vague."))

    assert result["status"] == "human_review"
    assert result["human_review_required"] is True
    assert result["retry_count"] == 3
    # Best response should be "Draft C" since it had the highest judge score (6)
    assert result["final_response"] == "Draft C"
