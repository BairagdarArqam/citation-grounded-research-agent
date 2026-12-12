"""Manual check against the real LLM provider(s). NOT a test: needs API keys and network.

Usage:  make smoke-llm      (reads .env; checks both the main LLM and the judge)
"""

from __future__ import annotations

import sys

from pydantic import BaseModel, Field

from agent.config import ConfigError, ProviderSettings, load_settings
from agent.llm import LLMError, make_client, structured_call

PROMPT = (
    "Split this research question into 3 sub-questions: "
    "'How does retrieval-augmented generation reduce hallucination in LLMs?'"
)


class SubQuestions(BaseModel):
    sub_questions: list[str] = Field(min_length=3, max_length=3)


def check(role: str, provider: ProviderSettings, timeout_s: float) -> bool:
    print(f"\n[{role}] {provider.provider} / {provider.model}")
    try:
        with make_client(provider, timeout_s=timeout_s) as client:
            result = structured_call(client, PROMPT, SubQuestions)
    except LLMError as exc:
        print(f"  FAILED: {exc}")
        return False
    for question in result.value.sub_questions:
        print(f"  - {question}")
    usage = result.usage
    print(
        f"  attempts={result.attempts} tokens in/out={usage.input_tokens}/{usage.output_tokens} "
        f"cost=${usage.cost_usd:.6f} unpriced_calls={usage.unpriced_calls}"
    )
    return True


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Config error: {exc}")
        return 2
    ok = check("llm", settings.llm, settings.request_timeout_s)
    if settings.judge != settings.llm:
        ok = check("judge", settings.judge, settings.request_timeout_s) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
