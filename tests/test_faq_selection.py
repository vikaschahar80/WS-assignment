"""
Tests: FAQ selection, including the "no relevant FAQ found -> escalate" path.
"""
from unittest.mock import AsyncMock

import pytest

from app.llm.provider import llm_provider
from app.models.schemas import ClassificationResult, FaqSelectionResult
from app.graph.workflow import run_support_workflow


def _base_state(message="test message"):
    return {
        "session_id": "SESSION-FAQ-TEST",
        "ticket_id": "TICKET-FAQ-1",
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
async def test_no_relevant_faq_escalates(monkeypatch):
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="Unrelated question."
    )
    empty_faq_result = FaqSelectionResult(faq_ids=[])

    async def fake_structured(messages, schema_model, max_parse_retries=1):
        if schema_model is ClassificationResult:
            return classify_result
        if schema_model is FaqSelectionResult:
            return empty_faq_result
        raise AssertionError("Judge should not be called when no FAQ matches")

    monkeypatch.setattr(llm_provider, "complete_structured", AsyncMock(side_effect=fake_structured))
    monkeypatch.setattr(llm_provider, "complete", AsyncMock())

    result = await run_support_workflow(_base_state(message="Do you support quantum computing integrations?"))

    assert result["selected_faq_ids"] == []
    assert result["status"] == "human_review"
    assert result["human_review_required"] is True
