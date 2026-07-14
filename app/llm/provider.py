
import json
import time
from typing import Any, Optional, Type, TypeVar

from litellm import acompletion
from pydantic import BaseModel, ValidationError

from app.config import settings
from app.constants import DEFAULT_JSON_PARSE_RETRIES
from app.logging_config import get_logger, log_with_context
from app.prompts.prompts import JSON_RETRY_CORRECTION_PROMPT

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMProviderError(Exception):
    """Raised when the LLM call fails, or structured output can't be parsed, after all retries."""


class LLMProvider:
    """Thin wrapper around LiteLLM's acompletion, adding JSON-mode structured output support."""

    def __init__(self) -> None:
        self.model: str = settings.LLM_MODEL
        self.api_key: str = settings.ZAI_API_KEY
        self.api_base: str = settings.ZAI_API_BASE
        self.temperature: float = settings.LLM_TEMPERATURE

    async def _call(self, messages: list[dict[str, str]], json_mode: bool = False) -> str:
        """Performs one raw completion call and returns the response text. Raises LLMProviderError on failure."""
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            api_key=self.api_key,
            temperature=self.temperature,
        )
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        start = time.monotonic()
        try:
            response = await acompletion(**kwargs)
        except Exception as exc:  
            log_with_context(
                logger,
                "ERROR",
                "LLM-CALL: Completion request failed (provider.py _call)",
                context={"model": self.model, "error": str(exc)},
            )
            raise LLMProviderError(str(exc)) from exc

        elapsed_seconds = time.monotonic() - start
        content: str = response["choices"][0]["message"]["content"]
        usage = getattr(response, "usage", None)

        log_with_context(
            logger,
            "INFO",
            "LLM-CALL: Completion request succeeded (provider.py _call)",
            context={"model": self.model, "latency_seconds": round(elapsed_seconds, 2), "usage": usage},
        )
        return content

    async def complete(self, messages: list[dict[str, str]]) -> str:
        """Free-form text completion. Returns the raw response text."""
        return await self._call(messages, json_mode=False)

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema_model: Type[T],
        max_parse_retries: int = DEFAULT_JSON_PARSE_RETRIES,
    ) -> T:
        """
        Forces JSON-mode output and parses/validates it into `schema_model`.
        On malformed JSON or a schema mismatch, appends a correction message
        and retries up to `max_parse_retries` times before raising LLMProviderError.
        """
        attempt_messages = list(messages)
        last_error: Optional[Exception] = None

        for attempt_number in range(max_parse_retries + 1):
            raw_response = await self._call(attempt_messages, json_mode=True)
            try:
                parsed_data = _parse_json_object(raw_response)
                return schema_model.model_validate(parsed_data)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                log_with_context(
                    logger,
                    "WARNING",
                    "LLM-CALL: Structured output parse failed (provider.py complete_structured)",
                    context={
                        "schema": schema_model.__name__,
                        "attempt": attempt_number + 1,
                        "max_attempts": max_parse_retries + 1,
                        "error": str(exc),
                    },
                )
                attempt_messages = messages + [
                    {"role": "user", "content": JSON_RETRY_CORRECTION_PROMPT}
                ]

        log_with_context(
            logger,
            "ERROR",
            "LLM-CALL: Structured output parsing exhausted all retries (provider.py complete_structured)",
            context={"schema": schema_model.__name__, "error": str(last_error)},
        )
        raise LLMProviderError(f"Failed to parse structured output: {last_error}")


def _parse_json_object(raw_response: str) -> dict[str, Any]:
    """Strips markdown code fences if present, then parses the remaining text as JSON."""
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else cleaned
    return json.loads(cleaned)


# Singleton instance — import this everywhere instead of constructing LLMProvider() per node.
llm_provider = LLMProvider()
