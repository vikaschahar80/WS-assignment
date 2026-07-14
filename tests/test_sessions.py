"""
Tests: new session creation, existing session continuation, and history persistence,
against the async CRUD layer in app/storage/session_store.py.
"""
import pytest

from app.config import settings
from app.storage.session_store import (
    append_turn_to_session,
    get_or_create_session,
    get_session,
    update_session,
)


@pytest.mark.asyncio
async def test_new_session_creation():
    session_id = "SESSION-NEW-1"
    assert await get_session(session_id) is None

    session = await get_or_create_session(session_id)
    assert session["session_id"] == session_id
    assert session["turns"] == []

    await update_session(session_id, session)
    reloaded = await get_session(session_id)
    assert reloaded is not None
    assert reloaded["session_id"] == session_id


@pytest.mark.asyncio
async def test_existing_session_continuation():
    session_id = "SESSION-CONTINUE-1"
    turn_1 = {"customer_message": "first message", "assistant_response": "first reply"}
    await append_turn_to_session(session_id, turn_1)

    session = await get_session(session_id)
    assert len(session["turns"]) == 1

    turn_2 = {"customer_message": "second message", "assistant_response": "second reply"}
    await append_turn_to_session(session_id, turn_2)

    session = await get_session(session_id)
    assert len(session["turns"]) == 2
    assert session["turns"][0]["customer_message"] == "first message"
    assert session["turns"][1]["customer_message"] == "second message"


@pytest.mark.asyncio
async def test_session_history_persistence_ordering():
    session_id = "SESSION-ORDER-1"
    for i in range(5):
        await append_turn_to_session(session_id, {"customer_message": f"msg-{i}"})

    session = await get_session(session_id)
    messages = [turn["customer_message"] for turn in session["turns"]]
    assert messages == [f"msg-{i}" for i in range(5)]


@pytest.mark.asyncio
async def test_corrupted_session_file_handled_safely(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "SESSION_STORAGE_DIR", str(tmp_path))
    bad_path = tmp_path / "SESSION-CORRUPT.json"
    bad_path.write_text("{not valid json::", encoding="utf-8")

    result = await get_session("SESSION-CORRUPT")
    assert result is None  # handled gracefully, not raised


@pytest.mark.asyncio
async def test_missing_session_file_returns_none():
    assert await get_session("SESSION-DOES-NOT-EXIST-XYZ") is None
