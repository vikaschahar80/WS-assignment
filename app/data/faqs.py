
import asyncio
import json
from pathlib import Path
from typing import Optional

from app.config import settings
from app.logging_config import get_logger, log_with_context

logger = get_logger(__name__)

_faq_cache: Optional[list[dict]] = None


# Synchronous file read, run inside asyncio.to_thread by get_all_faqs().
def _read_faq_file() -> list[dict]:
    path = Path(settings.FAQ_FILE_PATH)
    if not path.is_absolute():
        path = Path.cwd() / path

    try:
        with open(path, "r", encoding="utf-8") as faq_file:
            return json.load(faq_file)
    except (OSError, json.JSONDecodeError) as exc:
        log_with_context(
            logger,
            "ERROR",
            "FAQ-LOAD: Failed to read FAQ data file (faqs.py _read_faq_file)",
            context={"path": str(path), "error": str(exc)},
        )
        raise


# Returns the full FAQ list, loading and caching it from disk on first call.
async def get_all_faqs() -> list[dict]:
    global _faq_cache
    if _faq_cache is None:
        _faq_cache = await asyncio.to_thread(_read_faq_file)
        log_with_context(
            logger,
            "INFO",
            "FAQ-LOAD: Loaded FAQ entries into memory (faqs.py get_all_faqs)",
            context={"faq_count": len(_faq_cache)},
        )
    return _faq_cache

# Returns the FAQ entries matching the given IDs, preserving the input order and skipping unknown IDs.
async def get_faqs_by_ids(faq_ids: list[str]) -> list[dict]:
    all_faqs = await get_all_faqs()
    faqs_by_id = {faq["id"]: faq for faq in all_faqs}
    return [faqs_by_id[faq_id] for faq_id in faq_ids if faq_id in faqs_by_id]

# Renders the full FAQ list as compact text suitable for inclusion in an LLM prompt.
async def get_faqs_as_prompt_block() -> str:
    all_faqs = await get_all_faqs()
    lines = [
        f"[{faq['id']}] (category: {faq['category']}) Q: {faq['question']}\nA: {faq['answer']}"
        for faq in all_faqs
    ]
    return "\n\n".join(lines)
