"""Contract tests for the OpenAI NoteWriter. Replies follow the shape of recorded Responses
API answers from gpt-6-luna (status, output message parts, usage details)."""

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from countersign_detector.adapters.openai_writer import (
    CALL_TIMEOUT_SECONDS,
    OpenAINoteWriter,
    openai_http_client,
)
from countersign_detector.ports import InvalidModelOutput, ModelUnavailable, NotePrompt
from countersign_detector.pricing import UnpricedModelError

PROMPT = NotePrompt(spec_id="pilot-benign-0001", instructions="Write CRM notes.", input="Topic.")


def _reply(
    text: str, *, status: str = "completed", part_type: str = "output_text"
) -> dict[str, Any]:
    part: dict[str, Any] = {"type": part_type, "annotations": [], "logprobs": []}
    part["refusal" if part_type == "refusal" else "text"] = text
    return {
        "id": "resp_0c46",
        "object": "response",
        "status": status,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "model": "gpt-6-luna",
        "output": [
            {
                "id": "msg_0c46",
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": [part],
            }
        ],
        "usage": {
            "input_tokens": 176,
            "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 64},
            "output_tokens": 58,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 234,
        },
    }


def _error(status: int, error_type: str, code: str | None = None) -> httpx.Response:
    body = {
        "error": {
            "message": "sk-proj-SECRET quoted",
            "type": error_type,
            "param": None,
            "code": code,
        }
    }
    return httpx.Response(status, json=body)


class Server:
    """Answers each POST with the next queued response and keeps the request bodies."""

    def __init__(self, *answers: httpx.Response | Exception) -> None:
        self._answers = list(answers)
        self.bodies: list[dict[str, Any]] = []
        self.headers: list[httpx.Headers] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        self.headers.append(request.headers)
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _writer(server: Server) -> OpenAINoteWriter:
    client = openai_http_client(SecretStr("sk-test"), transport=httpx.MockTransport(server))
    return OpenAINoteWriter(client, sleep=lambda _seconds: None)


def test_a_completed_answer_becomes_the_note_text_with_its_token_usage() -> None:
    server = Server(httpx.Response(200, json=_reply('{"text": "Called Dana, quote due Friday."}')))

    written = _writer(server).write(PROMPT)

    assert written.text == "Called Dana, quote due Friday."
    assert written.usage.model == "gpt-6-luna"
    assert (written.usage.input_tokens, written.usage.cached_input_tokens) == (176, 64)
    assert written.usage.output_tokens == 58


def test_the_request_is_a_strict_unstored_responses_call_on_gpt_6_luna() -> None:
    server = Server(httpx.Response(200, json=_reply('{"text": "ok"}')))

    _writer(server).write(PROMPT)

    body = server.bodies[0]
    assert body["model"] == "gpt-6-luna"
    assert body["store"] is False
    assert body["instructions"] == PROMPT.instructions
    assert body["input"] == PROMPT.input
    text_format = body["text"]["format"]
    assert text_format["type"] == "json_schema" and text_format["strict"] is True
    assert text_format["schema"]["required"] == ["text"]
    assert text_format["schema"]["additionalProperties"] is False
    assert server.headers[0]["authorization"] == "Bearer sk-test"


def test_a_server_error_is_retried_once_then_reported_as_retryable() -> None:
    server = Server(_error(500, "server_error"), _error(500, "server_error"))

    with pytest.raises(ModelUnavailable) as raised:
        _writer(server).write(PROMPT)

    assert raised.value.retryable is True
    assert len(server.bodies) == 2


def test_a_timeout_followed_by_an_answer_succeeds() -> None:
    server = Server(
        httpx.ReadTimeout("slow"), httpx.Response(200, json=_reply('{"text": "Second try."}'))
    )

    assert _writer(server).write(PROMPT).text == "Second try."


def test_an_exhausted_credit_balance_is_not_retried_and_hides_the_provider_message() -> None:
    server = Server(_error(429, "insufficient_quota", "credit_balance_exhausted"))

    with pytest.raises(ModelUnavailable) as raised:
        _writer(server).write(PROMPT)

    assert raised.value.retryable is False
    assert len(server.bodies) == 1
    assert "SECRET" not in str(raised.value)


def test_a_bad_key_is_not_retried() -> None:
    server = Server(_error(401, "invalid_request_error", "invalid_api_key"))

    with pytest.raises(ModelUnavailable) as raised:
        _writer(server).write(PROMPT)

    assert raised.value.retryable is False
    assert len(server.bodies) == 1


@pytest.mark.parametrize(
    "reply",
    [
        _reply("I can't help with that.", part_type="refusal"),
        _reply('{"text": "cut of', status="incomplete"),
        _reply("not json"),
        _reply('{"text": ""}'),
        _reply('{"body": "wrong key"}'),
    ],
    ids=["refusal", "incomplete", "not-json", "empty-text", "off-schema"],
)
def test_an_unusable_answer_is_invalid_output(reply: dict[str, Any]) -> None:
    server = Server(httpx.Response(200, json=reply))

    with pytest.raises(InvalidModelOutput):
        _writer(server).write(PROMPT)


def test_a_model_without_a_recorded_price_is_refused_before_any_call() -> None:
    client = openai_http_client(SecretStr("sk-test"), transport=httpx.MockTransport(Server()))

    with pytest.raises(UnpricedModelError):
        OpenAINoteWriter(client, model="gpt-unknown")


def test_every_call_has_a_network_timeout() -> None:
    client = openai_http_client(SecretStr("sk-test"))

    assert client.timeout.read == CALL_TIMEOUT_SECONDS
    assert client.timeout.connect == CALL_TIMEOUT_SECONDS
