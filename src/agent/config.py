"""Runtime configuration, read from environment variables (and a local, git-ignored .env).

Two LLM roles are configured separately:
- ``llm``: the main model (plan / extract / write).
- ``judge``: the verifier's LLM judge. It may use a different provider, so the judge
  does not simply agree with the model that wrote the claims.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

# Both providers expose an OpenAI-compatible chat-completions endpoint, so one client
# (agent.llm.OpenAICompatibleClient) works for either; only the base URL differs.
PROVIDER_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}

DEFAULT_TIMEOUT_S = 60.0


class ConfigError(Exception):
    """Raised when required settings are missing or invalid."""


@dataclass(frozen=True)
class ModelPrice:
    """List price in USD per 1M tokens, copied by hand from the provider's pricing page."""

    input_per_mtok: float
    output_per_mtok: float
    checked_on: str  # ISO date the price was copied, so stale prices are visible


# Keyed by the exact model name sent to the API.
# On the free tier the real cost is $0; these are *paid* list prices, so that "cost per
# report" stays meaningful when comparing configurations (e.g. verifier on vs off).
# Deliberately empty until filled in from the pricing pages. A call to a model that is
# not listed is counted in Usage.unpriced_calls instead of being silently priced at $0.
MODEL_PRICES: dict[str, ModelPrice] = {}


class ProviderSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    model: str
    api_key: str = Field(repr=False)  # never shown when settings are printed or logged
    base_url: str


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    llm: ProviderSettings
    judge: ProviderSettings
    request_timeout_s: float = Field(default=DEFAULT_TIMEOUT_S, gt=0)


def _read_provider(
    env: Mapping[str, str], prefix: str, fallback: ProviderSettings | None = None
) -> ProviderSettings:
    """Read ``<prefix>_PROVIDER / _MODEL / _API_KEY / _BASE_URL`` from ``env``.

    With a ``fallback`` (used for the judge), an empty provider means "same as the
    fallback". Model, key and base URL are inherited only when the provider is the same,
    because model names and keys are not valid across providers.
    """

    def get(key: str) -> str | None:
        value = env.get(f"{prefix}_{key}", "").strip()
        return value or None

    provider = (get("PROVIDER") or (fallback.provider if fallback else "")).lower()
    if not provider:
        raise ConfigError(f"{prefix}_PROVIDER is not set (expected one of: groq, gemini).")

    inherit = fallback if fallback is not None and fallback.provider == provider else None
    model = get("MODEL") or (inherit.model if inherit else None)
    api_key = get("API_KEY") or (inherit.api_key if inherit else None)
    base_url = (
        get("BASE_URL")
        or (inherit.base_url if inherit else None)
        or PROVIDER_BASE_URLS.get(provider)
    )

    if base_url is None:
        known = ", ".join(sorted(PROVIDER_BASE_URLS))
        raise ConfigError(
            f"Unknown {prefix}_PROVIDER {provider!r}. Use one of: {known}, "
            f"or set {prefix}_BASE_URL to an OpenAI-compatible endpoint."
        )
    missing = [
        f"{prefix}_{key}" for key, value in (("MODEL", model), ("API_KEY", api_key)) if not value
    ]
    if missing:
        raise ConfigError(f"Missing required setting(s): {', '.join(missing)}. See .env.example.")

    return ProviderSettings(provider=provider, model=model, api_key=api_key, base_url=base_url)


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from ``env``; by default from os.environ after loading ``.env``.

    Tests pass ``env`` explicitly, so they never depend on a developer's real .env file.
    """
    if env is None:
        load_dotenv()  # does not override variables already set in the environment
        env = os.environ

    llm = _read_provider(env, "LLM")
    judge = _read_provider(env, "JUDGE", fallback=llm)

    raw_timeout = env.get("LLM_TIMEOUT_S", "").strip()
    try:
        timeout = float(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT_S
    except ValueError as exc:
        raise ConfigError(f"LLM_TIMEOUT_S must be a number, got {raw_timeout!r}.") from exc

    return Settings(llm=llm, judge=judge, request_timeout_s=timeout)
