import json

import httpx
import pytest
from pydantic import BaseModel

from agent.config import ModelPrice
from agent.llm import (
    Completion,
    LLMHTTPError,
    LLMOutputError,
    OpenAICompatibleClient,
    structured_call,
    usage_for,
)
from fakes import FakeLLM


class Answer(BaseModel):
    topic: str
    count: int


GOOD = '{"topic": "rag", "count": 3}'
BAD_TYPE = '{"topic": "rag", "count": "many"}'
NOT_JSON = "Sure! Here is the answer."


# --------------------------------------------------------------------------- structured_call


def test_valid_output_first_try():
    llm = FakeLLM([GOOD])
    result = structured_call(llm, "question", Answer)
    assert result.value == Answer(topic="rag", count=3)
    assert result.attempts == 1
    assert result.usage.calls == 1
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20


def test_system_prompt_contains_schema():
    llm = FakeLLM([GOOD])
    structured_call(llm, "question", Answer)
    system, user = llm.requests[0]
    assert system["role"] == "system"
    assert '"count"' in system["content"] and '"topic"' in system["content"]
    assert user == {"role": "user", "content": "question"}


def test_bad_then_good_retries_with_feedback():
    llm = FakeLLM([BAD_TYPE, GOOD])
    result = structured_call(llm, "question", Answer)
    assert result.value.count == 3
    assert result.attempts == 2
    assert result.usage.calls == 2  # the failed attempt's tokens are still counted

    retry = llm.requests[1]
    assert len(retry) == 4  # system, user, assistant (bad reply), user (repair)
    assert retry[2] == {"role": "assistant", "content": BAD_TYPE}
    assert retry[3]["role"] == "user"
    assert "count" in retry[3]["content"]  # the feedback names the broken field


def test_not_json_is_retried():
    llm = FakeLLM([NOT_JSON, GOOD])
    assert structured_call(llm, "q", Answer).attempts == 2


def test_total_failure_raises_after_two_retries():
    llm = FakeLLM([BAD_TYPE, NOT_JSON, BAD_TYPE])
    with pytest.raises(LLMOutputError) as excinfo:
        structured_call(llm, "q", Answer)
    err = excinfo.value
    assert err.attempts == 3
    assert err.usage.calls == 3
    assert err.last_text == BAD_TYPE
    assert len(llm.requests) == 3
    assert "fake-model" in str(err)


def test_max_retries_zero_means_one_attempt():
    llm = FakeLLM([BAD_TYPE])
    with pytest.raises(LLMOutputError):
        structured_call(llm, "q", Answer, max_retries=0)
    assert len(llm.requests) == 1


def test_code_fences_are_stripped():
    llm = FakeLLM([f"```json\n{GOOD}\n```"])
    assert structured_call(llm, "q", Answer).attempts == 1


# --------------------------------------------------------------------------- cost


def test_cost_from_price_table():
    completion = Completion(text="", input_tokens=1_000_000, output_tokens=500_000, model="m")
    prices = {"m": ModelPrice(input_per_mtok=0.10, output_per_mtok=0.40, checked_on="2026-12-12")}
    usage = usage_for(completion, prices)
    assert usage.cost_usd == pytest.approx(0.30)
    assert usage.unpriced_calls == 0


def test_unknown_model_is_counted_as_unpriced_not_free():
    completion = Completion(text="", input_tokens=10, output_tokens=5, model="mystery")
    usage = usage_for(completion, prices={})
    assert usage.cost_usd == 0.0
    assert usage.unpriced_calls == 1


# --------------------------------------------------------------------------- HTTP client


def ok_body(content=GOOD, prompt_tokens=12, completion_tokens=7):
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def make_client(handler, sleeps=None, max_attempts=4):
    return OpenAICompatibleClient(
        base_url="https://llm.test/openai/v1",
        api_key="secret-key",
        model="test-model",
        max_attempts=max_attempts,
        transport=httpx.MockTransport(handler),
        sleep=(sleeps.append if sleeps is not None else lambda _s: None),
    )


def test_http_success_sends_expected_request():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=ok_body())

    with make_client(handler) as client:
        completion = client.complete([{"role": "user", "content": "hi"}])

    assert completion == Completion(text=GOOD, input_tokens=12, output_tokens=7, model="test-model")
    request = seen[0]
    assert str(request.url) == "https://llm.test/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-key"
    body = json.loads(request.content)
    assert body["model"] == "test-model"
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0


def test_http_429_honours_retry_after_then_succeeds():
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "2"}, text="slow down"),
            httpx.Response(200, json=ok_body()),
        ]
    )
    sleeps = []
    with make_client(lambda _r: next(responses), sleeps=sleeps) as client:
        assert client.complete([]).text == GOOD
    assert sleeps == [2.0]


def test_http_5xx_gives_up_after_max_attempts():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503, text="overloaded")

    with make_client(handler, max_attempts=3) as client, pytest.raises(LLMHTTPError) as excinfo:
        client.complete([])
    assert len(calls) == 3
    assert excinfo.value.status_code == 503


def test_http_401_is_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(401, text="bad key")

    with make_client(handler) as client, pytest.raises(LLMHTTPError, match="401"):
        client.complete([])
    assert len(calls) == 1


def test_network_error_is_retried():
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, json=ok_body())

    with make_client(handler) as client:
        assert client.complete([]).text == GOOD
    assert len(attempts) == 2


def test_unexpected_response_shape():
    with make_client(lambda _r: httpx.Response(200, json={"oops": 1})) as client:
        with pytest.raises(LLMHTTPError, match="Unexpected response shape"):
            client.complete([])
