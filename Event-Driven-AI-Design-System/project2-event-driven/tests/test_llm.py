from types import SimpleNamespace

import httpx
import openai
import pytest

from llm import ChaosError, Settings, get_settings, is_retryable, summarize


class FakeClient:
    """Stands in for the OpenAI client so tests never hit the real LLM."""

    def __init__(self, reply="  A summary.  "):
        self.calls = []
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_settings(**overrides):
    values = dict(base_url="http://litellm.local", api_key="sk-secret", model="Sol")
    values.update(overrides)
    return Settings(**values)


def test_get_settings_missing_key_names_variable(monkeypatch):
    monkeypatch.setenv("LITELLM_BASE_URL", "http://litellm.local")
    monkeypatch.setenv("LITELLM_MODEL", "Sol")
    monkeypatch.setenv("LITELLM_API_KEY", "")

    with pytest.raises(RuntimeError, match="LITELLM_API_KEY") as err:
        get_settings()

    assert "litellm.local" not in str(err.value)


def test_summarize_returns_model_text():
    client = FakeClient()

    result = summarize("Some long text.", settings=make_settings(), client=client)

    assert result == "A summary."
    assert client.calls[0]["model"] == "Sol"
    assert client.calls[0]["max_tokens"] == 80


def test_chaos_rate_one_always_fails():
    client = FakeClient()

    with pytest.raises(ChaosError):
        summarize("text", settings=make_settings(chaos_failure_rate=1.0), client=client)

    assert client.calls == []


def test_is_retryable():
    request = httpx.Request("POST", "http://litellm.local/chat/completions")
    auth_error = openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=request), body=None
    )

    assert is_retryable(ChaosError("chaos: simulated LLM failure")) is True
    assert is_retryable(TimeoutError()) is True
    assert is_retryable(auth_error) is False


def test_default_client_disables_sdk_hidden_retries(monkeypatch):
    # Retries must be visible architecture (or visibly absent), not hidden inside the SDK.
    created = {}

    def fake_openai(**kwargs):
        created.update(kwargs)
        return FakeClient()

    monkeypatch.setattr(openai, "OpenAI", fake_openai)

    summarize("text", settings=make_settings())

    assert created["max_retries"] == 0
