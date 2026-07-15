"""
Shared pytest fixtures. All LLM calls are mocked so tests never hit Z.ai.
"""
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def isolated_session_dir(monkeypatch):
    """Redirect session storage to a temp dir for every test."""
    tmp_dir = tempfile.mkdtemp()
    monkeypatch.setattr(settings, "SESSION_STORAGE_DIR", tmp_dir)
    yield tmp_dir
    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture(autouse=True)
def reset_faq_cache():
    """Ensure FAQ cache doesn't leak state across tests."""
    import app.data.faqs as faqs_module
    faqs_module._faq_cache = None
    faqs_module._faq_cache = None
    yield
    faqs_module._faq_cache = None

import pytest_asyncio
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from app.graph.workflow import build_support_graph

@pytest_asyncio.fixture
async def test_graph():
    """Builds a fresh graph with an in-memory checkpointer for each test."""
    async with AsyncSqliteSaver.from_conn_string(":memory:") as checkpointer:
        yield build_support_graph(checkpointer)
