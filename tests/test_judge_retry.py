"""
Tests: judge approval, revision flow, and retry-limit escalation.
"""
from unittest.mock import AsyncMock

import pytest

from app.llm.provider import llm_provider
from app.models.schemas import ClassificationResult, GenerationResult, JudgeResult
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
        "reasoning_trace": [],
        "is_grounded": True,
    }


def _classify_generate_judge_mocks(classify_result, generate_sequence, judge_sequence):
    """
    generate_sequence: list of GenerationResult
    judge_sequence: list of JudgeResult
    """
    gen_iter = iter(generate_sequence)
    judge_iter = iter(judge_sequence)

    async def fake_structured(messages, schema_model, max_parse_retries=1):
        if schema_model is ClassificationResult:
            return classify_result
        if schema_model is GenerationResult:
            return next(gen_iter)
        if schema_model is JudgeResult:
            return next(judge_iter)
        raise AssertionError(f"unexpected schema {schema_model}")

    return fake_structured


@pytest.mark.asyncio
async def test_judge_approval_first_try(monkeypatch, test_graph):
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="How to create a project.", reasoning="reason"
    )
    generations = [GenerationResult(response="Here's how to create a project...", used_faq_ids=["FAQ-027"], is_grounded=True, reasoning="reason")]
    judges = [JudgeResult(score=9, decision="approve", feedback="Good.", reasoning="reason")]

    monkeypatch.setattr(
        llm_provider,
        "complete_structured",
        AsyncMock(side_effect=_classify_generate_judge_mocks(classify_result, generations, judges)),
    )

    result = await run_support_workflow(test_graph, _base_state(message="How do I create a new project?"), thread_id="TICKET-JUDGE-1")

    assert result["status"] == "approved"
    assert result["retry_count"] == 1
    assert result["human_review_required"] is False


@pytest.mark.asyncio
async def test_judge_revision_then_approval(monkeypatch, test_graph):
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="Export project data.", reasoning="reason"
    )
    generations = [
        GenerationResult(response="Draft 1", used_faq_ids=["FAQ-028"], is_grounded=True, reasoning="reason"),
        GenerationResult(response="Draft 2 - improved", used_faq_ids=["FAQ-028"], is_grounded=True, reasoning="reason")
    ]
    judges = [
        JudgeResult(score=4, decision="revise", feedback="Too vague, mention export formats.", reasoning="reason"),
        JudgeResult(score=9, decision="approve", feedback="Better now.", reasoning="reason"),
    ]

    monkeypatch.setattr(
        llm_provider,
        "complete_structured",
        AsyncMock(side_effect=_classify_generate_judge_mocks(classify_result, generations, judges)),
    )

    result = await run_support_workflow(test_graph, _base_state(message="How do I export my project data?"), thread_id="TICKET-JUDGE-2")

    assert result["status"] == "revised_approved"
    assert result["retry_count"] == 2
    assert result["human_review_required"] is False
    assert result["final_response"] == "Draft 2 - improved"


@pytest.mark.asyncio
async def test_retry_limit_reached_escalates(monkeypatch, test_graph):
    classify_result = ClassificationResult(
        category="general", urgency="low", sentiment="neutral", summary="Ambiguous request.", reasoning="reason"
    )
    generations = [
        GenerationResult(response="Draft A", used_faq_ids=["FAQ-027"], is_grounded=True, reasoning="reason"),
        GenerationResult(response="Draft B", used_faq_ids=["FAQ-027"], is_grounded=True, reasoning="reason"),
        GenerationResult(response="Draft C", used_faq_ids=["FAQ-027"], is_grounded=True, reasoning="reason"),
    ]
    judges = [
        JudgeResult(score=3, decision="revise", feedback="Needs work 1", reasoning="reason"),
        JudgeResult(score=5, decision="revise", feedback="Needs work 2", reasoning="reason"),
        JudgeResult(score=6, decision="revise", feedback="Needs work 3", reasoning="reason"),
    ]

    monkeypatch.setattr(
        llm_provider,
        "complete_structured",
        AsyncMock(side_effect=_classify_generate_judge_mocks(classify_result, generations, judges)),
    )

    result = await run_support_workflow(test_graph, _base_state(message="Something vague."), thread_id="TICKET-JUDGE-3")

    assert result["status"] == "human_review"
    assert result["human_review_required"] is True
    assert result["retry_count"] == 3
    assert result["final_response"] == "Draft C"
