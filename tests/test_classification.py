"""
Test: classify_ticket node in isolation, and the FastAPI endpoint end-to-end
with the LLM layer mocked.
"""
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.llm.provider import llm_provider
from app.models.schemas import ClassificationResult, GenerationResult, JudgeResult
from app.graph.nodes.classify import classify_ticket


@pytest.mark.asyncio
async def test_classify_node_returns_expected_fields(monkeypatch):
    expected = ClassificationResult(
        category="account", urgency="medium", sentiment="neutral", summary="Password reset issue.", reasoning="reason"
    )
    monkeypatch.setattr(llm_provider, "complete_structured", AsyncMock(return_value=expected))

    state = {
        "session_id": "SESSION-CLASSIFY-1",
        "ticket_id": "TICKET-CLASSIFY-1",
        "message": "I can't reset my password, the link doesn't work.",
        "history": [],
    }

    result = await classify_ticket(state)

    assert result["category"] == "account"
    assert result["urgency"] == "medium"
    assert result["sentiment"] == "neutral"
    assert result["summary"] == "Password reset issue."
    assert len(result["reasoning_trace"]) == 1
    assert result["reasoning_trace"][0]["node_name"] == "classify"


def test_health_endpoint():
    from app.main import app

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


def test_process_ticket_endpoint_end_to_end(monkeypatch):
    from app.main import app

    classify_result = ClassificationResult(
        category="subscription", urgency="medium", sentiment="neutral", summary="Plan not upgraded.", reasoning="reason"
    )
    gen_result = GenerationResult(response="We'll check your billing record.", used_faq_ids=["FAQ-011"], is_grounded=True, reasoning="reason")
    judge_result = JudgeResult(score=9, decision="approve", feedback="Good.", reasoning="reason")

    async def fake_structured(messages, schema_model, max_parse_retries=1):
        if schema_model is ClassificationResult:
            return classify_result
        if schema_model is GenerationResult:
            return gen_result
        if schema_model is JudgeResult:
            return judge_result
        raise AssertionError(f"unexpected schema {schema_model}")

    monkeypatch.setattr(llm_provider, "complete_structured", AsyncMock(side_effect=fake_structured))

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/support/tickets/process",
            json={
                "session_id": "SESSION-E2E-1",
                "ticket_id": "TICKET-E2E-1",
                "message": "I upgraded but still see the Free plan.",
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["category"] == "subscription"
        assert data["status"] == "approved"
        assert data["human_review_required"] is False
        assert "FAQ-011" in data["selected_faq_ids"]

        # session history should now be retrievable
        hist_resp = client.get("/api/v1/support/sessions/SESSION-E2E-1")
        assert hist_resp.status_code == 200
        hist_data = hist_resp.json()
        assert len(hist_data["turns"]) == 1
        assert len(hist_data["turns"][0]["reasoning_trace"]) == 3

