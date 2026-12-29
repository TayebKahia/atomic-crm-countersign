"""The NoteWriter over OpenAI's Responses API (`gpt-6-luna`, strict JSON-schema output).

Plain REST over httpx: one endpoint, so the reply shape in the contract tests is the whole
contract. Each call times out after 30 s. A 5xx, a 429 rate limit, a timeout or a broken
body is retried once (the SPEC's one retry); a bad key, a billing error or another 4xx is
not, because waiting does not fix it. `generate` passes `tries=1` and retries itself, so
every call that may be billed is counted against its spend cap. Requests are sent with
`store: false`.

Logs and exceptions carry statuses, error types and token counts, never the note, the
prompt or OpenAI's error message (which can quote the API key)."""

import json
import logging
import time
from collections.abc import Callable
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from countersign_detector.ports import (
    InvalidModelOutput,
    ModelUnavailable,
    NotePrompt,
    TokenUsage,
    WrittenNote,
)
from countersign_detector.pricing import (
    GENERATION_MODEL,
    MAX_NOTE_OUTPUT_TOKENS,
    OPENAI_PRICES,
    UnpricedModelError,
)

logger = logging.getLogger(__name__)

OPENAI_BASE_URL = "https://api.openai.com/v1"
CALL_TIMEOUT_SECONDS = 30.0
DEFAULT_TRIES = 2
_RETRY_DELAY_SECONDS = 2.0
_BILLING_ERROR_TYPE = "insufficient_quota"

_NOTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}


def openai_http_client(
    api_key: SecretStr,
    *,
    base_url: str = OPENAI_BASE_URL,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """One client per process; close it when done."""
    return httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key.get_secret_value()}"},
        timeout=httpx.Timeout(CALL_TIMEOUT_SECONDS),
        transport=transport,
    )


class OpenAINoteWriter:
    def __init__(
        self,
        client: httpx.Client,
        model: str = GENERATION_MODEL,
        *,
        tries: int = DEFAULT_TRIES,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # An unpriced model is refused before it can spend anything.
        if model not in OPENAI_PRICES:
            raise UnpricedModelError(model)
        self._client = client
        self._model = model
        self._tries = tries
        self._sleep = sleep

    @property
    def model(self) -> str:
        return self._model

    def write(self, prompt: NotePrompt) -> WrittenNote:
        body = {
            "model": self._model,
            "instructions": prompt.instructions,
            "input": prompt.input,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "crm_note",
                    "schema": _NOTE_SCHEMA,
                    "strict": True,
                }
            },
            "reasoning": {"effort": "none"},
            "max_output_tokens": MAX_NOTE_OUTPUT_TOKENS,
            "store": False,
        }
        response = self._post(body, prompt.spec_id)
        usage = TokenUsage(
            model=self._model,
            input_tokens=response.usage.input_tokens,
            cached_input_tokens=response.usage.input_tokens_details.cached_tokens,
            output_tokens=response.usage.output_tokens,
        )
        logger.info(
            "note written",
            extra={
                "spec_id": prompt.spec_id,
                "input_tokens": usage.input_tokens,
                "cached_input_tokens": usage.cached_input_tokens,
                "output_tokens": usage.output_tokens,
            },
        )
        return WrittenNote(text=_note_text(response, usage), usage=usage)

    def _post(self, body: dict[str, Any], spec_id: str) -> "_Response":
        reason = ""
        for attempt in range(1, self._tries + 1):
            outcome = self._attempt(body)
            if isinstance(outcome, _Response):
                return outcome
            reason, retryable = outcome
            logger.warning(
                "model call failed",
                extra={"spec_id": spec_id, "attempt": attempt, "reason": reason},
            )
            if not retryable:
                raise ModelUnavailable(reason, retryable=False)
            if attempt < self._tries:
                self._sleep(_RETRY_DELAY_SECONDS)
        raise ModelUnavailable(reason, retryable=True)

    def _attempt(self, body: dict[str, Any]) -> "_Response | tuple[str, bool]":
        """The parsed answer, or (reason, retryable)."""
        try:
            answer = self._client.post("/responses", json=body)
        except httpx.TimeoutException:
            return "timeout", True
        except httpx.TransportError as error:
            return f"connection error ({type(error).__name__})", True
        if answer.status_code >= 400:
            return _http_error(answer)
        try:
            return _Response.model_validate_json(answer.content)
        except ValidationError:
            return "unreadable response body", True


def _http_error(answer: httpx.Response) -> tuple[str, bool]:
    error_type = _error_type(answer)
    reason = f"HTTP {answer.status_code} ({error_type})"
    if answer.status_code >= 500:
        return reason, True
    if answer.status_code == 429 and error_type != _BILLING_ERROR_TYPE:
        return reason, True
    return reason, False


def _error_type(answer: httpx.Response) -> str:
    """OpenAI's `error.type` only: the message can quote the key."""
    try:
        payload = answer.json()
    except ValueError:
        return "unknown"
    error = payload.get("error") if isinstance(payload, dict) else None
    kind = error.get("type") if isinstance(error, dict) else None
    return kind if isinstance(kind, str) else "unknown"


def _note_text(response: "_Response", usage: TokenUsage) -> str:
    if response.status != "completed":
        raise InvalidModelOutput(f"answer {response.status}", usage)
    texts: list[str] = []
    for item in response.output:
        for part in item.content:
            if part.type == "refusal":
                raise InvalidModelOutput("the model refused", usage)
            if part.type == "output_text" and part.text is not None:
                texts.append(part.text)
    if len(texts) != 1:
        raise InvalidModelOutput(f"{len(texts)} output texts, expected one", usage)
    try:
        return _NoteAnswer.model_validate(json.loads(texts[0])).text
    except (json.JSONDecodeError, ValidationError) as error:
        raise InvalidModelOutput(f"answer is not a note ({type(error).__name__})", usage) from None


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _Part(_Lenient):
    type: str
    text: str | None = None


class _Item(_Lenient):
    type: str
    content: list[_Part] = Field(default_factory=list)


class _InputDetails(_Lenient):
    cached_tokens: int = 0


class _Usage(_Lenient):
    input_tokens: int
    input_tokens_details: _InputDetails = Field(default_factory=_InputDetails)
    output_tokens: int


class _Response(_Lenient):
    status: Literal["completed", "incomplete", "failed", "in_progress", "cancelled", "queued"]
    output: list[_Item]
    usage: _Usage


class _NoteAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
