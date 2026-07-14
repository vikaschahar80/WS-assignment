
import json
import logging
import sys
from typing import Any, Literal, Optional

from app.config import settings

LogLevel = Literal["INFO", "WARNING", "ERROR"]

_configured = False


def setup_logging() -> None:
    """
    Configures the root logger once (stdout handler + consistent format).
    Safe to call multiple times — only the first call takes effect.
    """
    global _configured
    if _configured:
        return

    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [handler]  # avoid duplicate handlers on reload

    if level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("LiteLLM").setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Returns a module-scoped logger. Call once per file: logger = get_logger(__name__)."""
    setup_logging()
    return logging.getLogger(name)


def log_with_context(
    logger: logging.Logger,
    level: LogLevel,
    message: str,
    context: Optional[dict[str, Any]] = None,
) -> None:
  
    context = context or {}
    context_str = json.dumps(context, default=str)
    full_message = f"{message} | context={context_str}"

    if level == "INFO":
        logger.info(full_message)
    elif level == "WARNING":
        logger.warning(full_message)
    elif level == "ERROR":
        logger.error(full_message)
    else:  # pragma: no cover - guarded by the LogLevel type, kept as a safety net
        logger.info(full_message)
