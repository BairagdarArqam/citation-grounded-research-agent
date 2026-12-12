"""LLM provider wrapper: one small interface, structured output, retries, usage tracking.

Layers, bottom to top:

1. ``LLMClient`` - a Protocol with one method, ``complete(messages) -> Completion``.
   ``OpenAICompatibleClient`` implements it over HTTP for Groq and Gemini (both expose an
   OpenAI-compatible endpoint). Tests use a fake instead, so they never touch the network.
2. HTTP retries (inside the client): 429 / 5xx / timeouts are retried with exponential
   backoff via tenacity, honouring ``Retry-After``. The request is resent unchanged
   because the model did nothing wrong.
3. ``structured_call`` - asks for JSON, validates it with a Pydantic model and, if it is
   invalid, asks again *with the validation errors* (max 2 retries). Here the model did
   something wrong, so it needs feedback, not just a resend.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from agent.config import MODEL_PRICES, ModelPrice, ProviderSettings
from agent.prompts import render_prompt
from agent.schemas import Usage

T = TypeVar("T", bound=BaseModel)
Message = dict[str, str]

RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_S = 60.0


# --------------------------------------------------------------------------- errors


class LLMError(Exception):
    """Base class for all LLM wrapper errors."""


class LLMHTTPError(LLMError):
    """The provider could not be reached or returned an error we cannot fix by retrying."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMOutputError(LLMError):
    """The model kept returning output that does not match the requested schema."""

    def __init__(
        self,
        *,
        model: str,
        attempts: int,
        last_error: ValidationError,
        last_text: str,
        usage: Usage,
    ) -> None:
        super().__init__(
            f"{model} returned invalid output {attempts} time(s) in a row. "
            f"Last validation error:\n{last_error}"
        )
        self.model = model
        self.attempts = attempts
        self.last_error = last_error
        self.last_text = last_text
        self.usage = usage  # tokens were still spent; callers should record them


# --------------------------------------------------------------------------- client


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMClient(Protocol):
    model: str

    def complete(self, messages: list[Message], *, json_mode: bool = True) -> Completion: ...


class _RetryableStatusError(Exception):
    """Internal: an HTTP status worth retrying (429 / 5xx)."""

    def __init__(self, status_code: int, retry_after: float | None, body: str) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.retry_after = retry_after
        self.body = body


def _parse_retry_after(value: str | None) -> float | None:
    """Seconds from a ``Retry-After`` header, capped; None if absent or an HTTP date."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None  # HTTP-date form: fall back to exponential backoff
    return max(0.0, min(seconds, MAX_RETRY_AFTER_S))


_exponential_backoff = wait_exponential_jitter(initial=1, max=30)


def _wait(retry_state: RetryCallState) -> float:
    """Wait what the server asked for (Retry-After) if it said; otherwise back off."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, _RetryableStatusError) and exc.retry_after is not None:
        return exc.retry_after
    return _exponential_backoff(retry_state)


class OpenAICompatibleClient:
    """Chat-completions client for any OpenAI-compatible endpoint (Groq, Gemini, ...)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 60.0,
        max_attempts: int = 4,
        transport: httpx.BaseTransport | None = None,  # tests pass httpx.MockTransport
        sleep: Callable[[float], None] = time.sleep,  # tests pass a no-op
    ) -> None:
        self.model = model
        self._max_attempts = max_attempts
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def complete(self, messages: list[Message], *, json_mode: bool = True) -> Completion:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,  # as deterministic as the provider allows
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        response = self._post_with_retries(payload)
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMHTTPError(
                f"Unexpected response shape from {self.model}: {response.text[:300]}"
            ) from exc

        usage = data.get("usage") or {}
        return Completion(
            text=text or "",
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            model=self.model,
        )

    def _post_once(self, payload: dict[str, object]) -> httpx.Response:
        response = self._http.post("chat/completions", json=payload)
        if response.status_code in RETRYABLE_STATUS:
            raise _RetryableStatusError(
                response.status_code,
                _parse_retry_after(response.headers.get("retry-after")),
                response.text[:300],
            )
        if response.is_error:  # e.g. 400 bad request, 401 bad key: retrying will not help
            raise LLMHTTPError(
                f"HTTP {response.status_code} from {self.model}: {response.text[:300]}",
                status_code=response.status_code,
            )
        return response

    def _post_with_retries(self, payload: dict[str, object]) -> httpx.Response:
        retrying = Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=_wait,
            retry=retry_if_exception_type((_RetryableStatusError, httpx.TransportError)),
            sleep=self._sleep,
            reraise=True,
        )
        try:
            return retrying(self._post_once, payload)
        except _RetryableStatusError as exc:
            raise LLMHTTPError(
                f"HTTP {exc.status_code} from {self.model} after "
                f"{self._max_attempts} attempts: {exc.body}",
                status_code=exc.status_code,
            ) from exc
        except httpx.TransportError as exc:
            raise LLMHTTPError(
                f"Network error calling {self.model} after {self._max_attempts} attempts: {exc!r}"
            ) from exc


def make_client(settings: ProviderSettings, *, timeout_s: float = 60.0) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model=settings.model,
        timeout_s=timeout_s,
    )


# --------------------------------------------------------------------------- cost


def usage_for(completion: Completion, prices: Mapping[str, ModelPrice] | None = None) -> Usage:
    """Usage for one call. A model missing from the price table counts as unpriced."""
    prices = MODEL_PRICES if prices is None else prices
    price = prices.get(completion.model)
    if price is None:
        return Usage(
            calls=1,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            unpriced_calls=1,
        )
    cost = (
        completion.input_tokens * price.input_per_mtok
        + completion.output_tokens * price.output_per_mtok
    ) / 1_000_000
    return Usage(
        calls=1,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=cost,
    )


# --------------------------------------------------------------------------- structured output


@dataclass(frozen=True)
class StructuredResult(Generic[T]):
    value: T
    usage: Usage  # summed over all attempts, including the failed ones
    attempts: int


def format_validation_feedback(error: ValidationError) -> str:
    """Turn a Pydantic ValidationError into short feedback an LLM can act on.

    TODO(you): implement this. The placeholder below works, but ``str(error)`` is noisy:
    it includes documentation URLs and dumps of the invalid input, which waste tokens
    and distract the model. Tests: ``tests/test_validation_feedback.py``.

    Required format, one line per error, in the order Pydantic reports them::

        - claims.0.supporting_quote: Field required
        - count: Input should be a valid integer, unable to parse string as an integer

    - The path is the error's location joined with dots (list indices included).
    - If the location is empty (the whole document failed, e.g. invalid JSON),
      use ``<root>`` as the path.
    - The message is Pydantic's short message for that error.
    - No documentation URLs, no input values.

    Hint: look at what ``error.errors()`` returns and which options it accepts.
    """
    return str(error)  # placeholder


_CODE_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _strip_code_fences(text: str) -> str:
    """Some models wrap JSON in ```json ... ``` despite instructions; unwrap it."""
    match = _CODE_FENCE.match(text)
    return match.group(1) if match else text


def structured_call(
    client: LLMClient,
    prompt: str,
    output_model: type[T],
    *,
    max_retries: int = 2,
    prices: Mapping[str, ModelPrice] | None = None,
) -> StructuredResult[T]:
    """Ask ``client`` for JSON matching ``output_model`` and return a validated instance.

    On invalid output, the model's reply and the validation errors are added to the
    conversation and it is asked again, at most ``max_retries`` times. After that,
    ``LLMOutputError`` is raised (carrying the usage spent). HTTP errors from the client
    propagate as ``LLMHTTPError``.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    schema = json.dumps(output_model.model_json_schema(), indent=2)
    messages: list[Message] = [
        {"role": "system", "content": render_prompt("structured_output", schema=schema)},
        {"role": "user", "content": prompt},
    ]
    usage = Usage()
    max_attempts = max_retries + 1
    last_error: ValidationError | None = None
    last_text = ""

    for attempt in range(1, max_attempts + 1):
        completion = client.complete(messages)
        usage = usage + usage_for(completion, prices)
        last_text = completion.text
        try:
            value = output_model.model_validate_json(_strip_code_fences(completion.text))
        except ValidationError as error:  # also covers "not JSON at all"
            last_error = error
            feedback = render_prompt("repair", errors=format_validation_feedback(error))
            messages = [
                *messages,
                {"role": "assistant", "content": completion.text},
                {"role": "user", "content": feedback},
            ]
            continue
        return StructuredResult(value=value, usage=usage, attempts=attempt)

    assert last_error is not None  # loop ran at least once and never returned
    raise LLMOutputError(
        model=client.model,
        attempts=max_attempts,
        last_error=last_error,
        last_text=last_text,
        usage=usage,
    )
