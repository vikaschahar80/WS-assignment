"""
Tests: category routing for billing / technical / security tickets.
"""
from unittest.mock import AsyncMock

import pytest

from app.llm.provider import llm_provider
from app.models.schemas import ClassificationResult, FaqSelectionResult, JudgeResult
from app.graph.workflow import run_support_workflow


def _base_state(session_id="SESSION-TEST-1", message="test message"):
    return {
        "session_id": session_id,
        "ticket_id": "TICKET-1",
        "message": message,
        "history": [],
        "selected_faq_ids": [],
        "selected_faqs": [],
        "retry_count": 0,
        "best_score": -1,
        "best_response": None,
        "human_review_required": False,
    }


@pytest.mark.asyncio
async def test_billing_ticket_routes_and_approves(monkeypatch):
    classify_result = ClassificationResult(
        category="billing", urgency="medium", sentiment="neutral", summary="Duplicate charge."
    )
    faq_result = FaqSelectionResult(faq_ids=["FAQ-016"])
    judge_result = JudgeResult(score=9, decision="approve", feedback="Looks good.")

    async def fake_structured(messages, schema_model, max_parse_retries=1):
        if schema_model is ClassificationResult:
            return classify_result
        if schema_model is FaqSelectionResult:
            return faq_result
        if schema_model is JudgeResult:
            return judge_result
        raise AssertionError("unexpected schema")

    monkeypatch.setattr(llm_provider, "complete_structured", AsyncMock(side_effect=fake_structured))
    monkeypatch.setattr(llm_provider, "complete", AsyncMock(return_value="We're looking into your duplicate charge."))

    result = await run_support_workflow(_base_state(message="I was charged twice for my plan."))

    assert result["category"] == "billing"
    assert result["status"] == "approved"
    assert result["human_review_required"] is False
    assert "FAQ-016" in result["selected_faq_ids"]


@pytest.mark.asyncio
async def test_technical_ticket_routes_and_approves(monkeypatch):
    classify_result = ClassificationResult(
        category="technical", urgency="high", sentiment="negative", summary="App not loading."
    )
    faq_result = FaqSelectionResult(faq_ids=["FAQ-022"])
    judge_result = JudgeResult(score=8, decision="approve", feedback="Fine.")

    async def fake_structured(messages, schema_model, max_parse_retries=1):
        if schema_model is ClassificationResult:
            return classify_result
        if schema_model is FaqSelectionResult:
            return faq_result
        if schema_model is JudgeResult:
            return judge_result
        raise AssertionError("unexpected schema")

    monkeypatch.setattr(llm_provider, "complete_structured", AsyncMock(side_effect=fake_structured))
    monkeypatch.setattr(llm_provider, "complete", AsyncMock(return_value="Please try refreshing the page."))

    result = await run_support_workflow(_base_state(message="TaskFlow won't load at all."))

    assert result["category"] == "technical"
    assert result["status"] == "approved"
    assert "fixed" not in result["final_response"].lower() or "confirm" in result["final_response"].lower()


@pytest.mark.asyncio
async def test_security_ticket_escalates_directly(monkeypatch):
    classify_result = ClassificationResult(
        category="security",
        urgency="critical",
        sentiment="highly_negative",
        summary="Possible unauthorized account access.",
    )

    structured_mock = AsyncMock(return_value=classify_result)
    monkeypatch.setattr(llm_provider, "complete_structured", structured_mock)
    monkeypatch.setattr(llm_provider, "complete", AsyncMock())

    result = await run_support_workflow(
        _base_state(message="Someone logged into my account and changed my email!")
    )

    assert result["category"] == "security"
    assert result["status"] == "human_review"
    assert result["human_review_required"] is True
    # Only classification should have been called — no FAQ selection, generation, or judge
    assert structured_mock.await_count == 1
