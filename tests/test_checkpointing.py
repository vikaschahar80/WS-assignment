import pytest
import uuid
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock

from app.llm.provider import llm_provider
from app.models.schemas import ClassificationResult, GenerationResult, JudgeResult

@pytest.mark.asyncio
async def test_checkpointing_resume_after_crash(monkeypatch):
    from app.main import app
    
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="Summary", reasoning="reason"
    )
    gen_result = GenerationResult(response="Response", used_faq_ids=["FAQ-001"], is_grounded=True, reasoning="reason")
    judge_result = JudgeResult(score=10, decision="approve", feedback="Good", reasoning="reason")
    
    call_counts = {"classify": 0, "generate": 0, "judge": 0}
    
    async def fake_structured(messages, schema_model, max_parse_retries=1):
        if schema_model is ClassificationResult:
            call_counts["classify"] += 1
            return classify_result
        if schema_model is GenerationResult:
            call_counts["generate"] += 1
            if call_counts["generate"] == 1:
                raise Exception("Simulated crash during generation!")
            return gen_result
        if schema_model is JudgeResult:
            call_counts["judge"] += 1
            return judge_result
        raise AssertionError("unexpected schema")
        
    monkeypatch.setattr(llm_provider, "complete_structured", AsyncMock(side_effect=fake_structured))

    unique_ticket = f"TICKET-CP-{uuid.uuid4().hex[:8]}"
    
    with TestClient(app) as client:
        # First attempt: will crash during generation
        resp = client.post(
            "/api/v1/support/tickets/process",
            json={
                "session_id": "SESSION-CP-1",
                "ticket_id": unique_ticket,
                "message": "Hello",
            },
        )
        assert resp.status_code == 500
        assert call_counts["classify"] == 1
        assert call_counts["generate"] == 1
        
        # Second attempt: same ticket_id, should resume
        resp2 = client.post(
            "/api/v1/support/tickets/process",
            json={
                "session_id": "SESSION-CP-1",
                "ticket_id": unique_ticket,
                "message": "Hello",
            },
        )
        assert resp2.status_code == 200
        
        # Classify should not have been called again! It resumes from generation.
        assert call_counts["classify"] == 1
        assert call_counts["generate"] == 2
        assert call_counts["judge"] == 1

@pytest.mark.asyncio
async def test_fresh_thread_after_terminal_status(monkeypatch):
    from app.main import app
    
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="Summary", reasoning="reason"
    )
    gen_result = GenerationResult(response="Response", used_faq_ids=["FAQ-001"], is_grounded=True, reasoning="reason")
    judge_result = JudgeResult(score=10, decision="approve", feedback="Good", reasoning="reason")
    
    call_counts = {"classify": 0, "generate": 0, "judge": 0}
    
    async def fake_structured(messages, schema_model, max_parse_retries=1):
        if schema_model is ClassificationResult:
            call_counts["classify"] += 1
            return classify_result
        if schema_model is GenerationResult:
            call_counts["generate"] += 1
            return gen_result
        if schema_model is JudgeResult:
            call_counts["judge"] += 1
            return judge_result
        raise AssertionError("unexpected schema")
        
    monkeypatch.setattr(llm_provider, "complete_structured", AsyncMock(side_effect=fake_structured))

    unique_ticket = f"TICKET-CP-{uuid.uuid4().hex[:8]}"

    with TestClient(app) as client:
        # First attempt: succeeds entirely
        resp = client.post(
            "/api/v1/support/tickets/process",
            json={
                "session_id": "SESSION-CP-2",
                "ticket_id": unique_ticket,
                "message": "Hello",
            },
        )
        assert resp.status_code == 200
        assert call_counts["classify"] == 1
        assert call_counts["generate"] == 1
        
        # Second attempt: same ticket_id, but it reached terminal status 'approved'
        resp2 = client.post(
            "/api/v1/support/tickets/process",
            json={
                "session_id": "SESSION-CP-2",
                "ticket_id": unique_ticket,
                "message": "Hello again",
            },
        )
        assert resp2.status_code == 200
        
        # Because it started a fresh thread, it must have called classify again
        assert call_counts["classify"] == 2
        assert call_counts["generate"] == 2
        assert call_counts["judge"] == 2
