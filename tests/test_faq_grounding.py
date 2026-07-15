"""
Tests: FAQ grounding, including the "no relevant FAQ found -> escalate" path.
"""
from unittest.mock import AsyncMock

import pytest

from app.llm.provider import llm_provider
from app.models.schemas import ClassificationResult, GenerationResult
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
        "reasoning_trace": [],
        "is_grounded": True,
    }


@pytest.mark.asyncio
async def test_no_relevant_faq_escalates(monkeypatch, test_graph):
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="Unrelated question.", reasoning="reason"
    )
    un_grounded_gen_result = GenerationResult(response="I don't know.", used_faq_ids=[], is_grounded=False, reasoning="reason")

    async def fake_structured(messages, schema_model, max_parse_retries=1):
        if schema_model is ClassificationResult:
            return classify_result
        if schema_model is GenerationResult:
            return un_grounded_gen_result
        raise AssertionError("Judge should not be called when model is not grounded on first attempt")

    monkeypatch.setattr(llm_provider, "complete_structured", AsyncMock(side_effect=fake_structured))
    monkeypatch.setattr(llm_provider, "complete", AsyncMock())

    result = await run_support_workflow(test_graph, _base_state(message="Do you support quantum computing integrations?"), thread_id="TICKET-FAQ-1")

    assert result["selected_faq_ids"] == []
    assert result["status"] == "human_review"
    assert result["human_review_required"] is True
    assert result["human_review_reason"] == "Model could not ground an answer in the FAQ content"
