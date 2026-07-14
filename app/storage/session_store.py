
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.logging_config import get_logger, log_with_context

logger = get_logger(__name__)


def _get_session_directory() -> Path:
    """Returns the session storage directory, creating it if it doesn't exist yet."""
    directory = Path(settings.SESSION_STORAGE_DIR)
    if not directory.is_absolute():
        directory = Path.cwd() / directory
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _get_session_file_path(session_id: str) -> Path:
    """Builds a safe file path for a session_id, stripping any characters that aren't filename-safe."""
    safe_id = "".join(char for char in session_id if char.isalnum() or char in ("-", "_"))
    return _get_session_directory() / f"{safe_id}.json"


def _read_session_file(session_id: str) -> Optional[dict[str, Any]]:
    """Synchronous read, run inside asyncio.to_thread by get_session(). Returns None on any recoverable failure."""
    path = _get_session_file_path(session_id)
    if not path.exists():
        return None

    try:
        raw_content = path.read_text(encoding="utf-8").strip()
        if not raw_content:
            log_with_context(
                logger,
                "WARNING",
                "SESSION-STORE: Session file is empty, treating as new session (session_store.py _read_session_file)",
                context={"session_id": session_id},
            )
            return None
        return json.loads(raw_content)
    except json.JSONDecodeError as exc:
        log_with_context(
            logger,
            "WARNING",
            "SESSION-STORE: Session file is corrupted, treating as new session (session_store.py _read_session_file)",
            context={"session_id": session_id, "error": str(exc)},
        )
        return None
    except OSError as exc:
        log_with_context(
            logger,
            "ERROR",
            "SESSION-STORE: Failed to read session file (session_store.py _read_session_file)",
            context={"session_id": session_id, "error": str(exc)},
        )
        return None


def _write_session_file(session_id: str, session_data: dict[str, Any]) -> None:
    """Synchronous atomic write, run inside asyncio.to_thread by update_session()."""
    path = _get_session_file_path(session_id)
    session_data["updated_at"] = datetime.now(timezone.utc).isoformat()
    tmp_path = path.with_suffix(".tmp")
    try:
        tmp_path.write_text(json.dumps(session_data, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError as exc:
        log_with_context(
            logger,
            "ERROR",
            "SESSION-STORE: Failed to write session file (session_store.py _write_session_file)",
            context={"session_id": session_id, "error": str(exc)},
        )
        raise


def _build_new_session(session_id: str) -> dict[str, Any]:
    """Builds an empty session record shell for a session_id that has no existing file."""
    now = datetime.now(timezone.utc).isoformat()
    return {
        "session_id": session_id,
        "created_at": now,
        "updated_at": now,
        "turns": [],
    }


async def get_session(session_id: str) -> Optional[dict[str, Any]]:
    """Reads a session record by ID. Returns None if it doesn't exist, is empty, or is corrupted."""
    session_data = await asyncio.to_thread(_read_session_file, session_id)
    if session_data is None:
        log_with_context(
            logger,
            "INFO",
            "SESSION-STORE: No existing session found (session_store.py get_session)",
            context={"session_id": session_id},
        )
    return session_data


async def create_session(session_id: str) -> dict[str, Any]:
    """Creates and persists a brand-new, empty session record for session_id."""
    session_data = _build_new_session(session_id)
    await update_session(session_id, session_data)
    log_with_context(
        logger,
        "INFO",
        "SESSION-STORE: Created new session (session_store.py create_session)",
        context={"session_id": session_id},
    )
    return session_data


async def get_or_create_session(session_id: str) -> dict[str, Any]:
    """Returns the existing session record for session_id, or creates and returns a new one."""
    existing_session = await get_session(session_id)
    if existing_session is not None:
        return existing_session
    return await create_session(session_id)


async def update_session(session_id: str, session_data: dict[str, Any]) -> None:
    """Persists (overwrites) the full session record for session_id via an atomic write."""
    await asyncio.to_thread(_write_session_file, session_id, session_data)
    log_with_context(
        logger,
        "INFO",
        "SESSION-STORE: Session saved (session_store.py update_session)",
        context={"session_id": session_id, "turn_count": len(session_data.get("turns", []))},
    )


async def append_turn_to_session(session_id: str, turn: dict[str, Any]) -> dict[str, Any]:
    """Loads (or creates) the session for session_id, appends one turn, and persists it. Returns the updated record."""
    session_data = await get_or_create_session(session_id)
    session_data.setdefault("turns", []).append(turn)
    await update_session(session_id, session_data)
    return session_data
