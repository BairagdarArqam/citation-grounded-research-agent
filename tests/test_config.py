import pytest

from agent.config import PROVIDER_BASE_URLS, ConfigError, load_settings

GROQ = {"LLM_PROVIDER": "groq", "LLM_MODEL": "groq-model", "LLM_API_KEY": "groq-key"}


def test_loads_main_provider_with_default_base_url():
    settings = load_settings(GROQ)
    assert settings.llm.provider == "groq"
    assert settings.llm.model == "groq-model"
    assert settings.llm.base_url == PROVIDER_BASE_URLS["groq"]
    assert settings.request_timeout_s == 60.0


def test_judge_defaults_to_main_llm():
    settings = load_settings(GROQ)
    assert settings.judge == settings.llm


def test_judge_can_use_another_provider():
    env = {
        **GROQ,
        "JUDGE_PROVIDER": "gemini",
        "JUDGE_MODEL": "gemini-model",
        "JUDGE_API_KEY": "gemini-key",
    }
    settings = load_settings(env)
    assert settings.judge.provider == "gemini"
    assert settings.judge.base_url == PROVIDER_BASE_URLS["gemini"]
    assert settings.judge.api_key == "gemini-key"


def test_judge_on_other_provider_does_not_inherit_model_or_key():
    with pytest.raises(ConfigError, match="JUDGE_MODEL, JUDGE_API_KEY"):
        load_settings({**GROQ, "JUDGE_PROVIDER": "gemini"})


def test_missing_key_gives_clear_error():
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        load_settings({"LLM_PROVIDER": "groq", "LLM_MODEL": "m"})


def test_missing_provider_gives_clear_error():
    with pytest.raises(ConfigError, match="LLM_PROVIDER is not set"):
        load_settings({})


def test_unknown_provider_needs_base_url():
    with pytest.raises(ConfigError, match="Unknown LLM_PROVIDER"):
        load_settings({**GROQ, "LLM_PROVIDER": "acme"})
    settings = load_settings({**GROQ, "LLM_PROVIDER": "acme", "LLM_BASE_URL": "http://x/v1"})
    assert settings.llm.base_url == "http://x/v1"


def test_bad_timeout():
    with pytest.raises(ConfigError, match="LLM_TIMEOUT_S"):
        load_settings({**GROQ, "LLM_TIMEOUT_S": "soon"})


def test_api_key_hidden_from_repr():
    settings = load_settings(GROQ)
    assert "groq-key" not in repr(settings)
