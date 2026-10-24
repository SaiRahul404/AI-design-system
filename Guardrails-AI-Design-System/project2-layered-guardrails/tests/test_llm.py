import json
from types import SimpleNamespace

import openai
import pytest

from llm import ChatResult, Settings, ToolCall, chat, get_settings, json_call, make_client

TOOLS = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]


class FakeClient:
    """Stands in for the OpenAI client so tests never hit the real LLM."""

    def __init__(self, content=None, tool_calls=None, prompt=100, completion=20):
        self.calls = []
        message = SimpleNamespace(content=content, tool_calls=tool_calls)
        usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)
        self.response = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def make_tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def make_settings():
    return Settings(base_url="http://litellm.local", api_key="sk-secret", model="gpt-test",
                    guard_model="gpt-guard", scorer_model="gpt-scorer", tool_mode="native")


def test_get_settings_missing_key_names_variable(monkeypatch):
    monkeypatch.setattr("llm.load_dotenv", lambda *a, **k: None)  # ignore the real .env
    monkeypatch.setenv("LITELLM_BASE_URL", "http://litellm.local")
    monkeypatch.setenv("LITELLM_MODEL", "gpt-test")
    monkeypatch.setenv("LITELLM_API_KEY", "")

    with pytest.raises(RuntimeError, match="LITELLM_API_KEY") as err:
        get_settings()

    assert "litellm.local" not in str(err.value)


def test_get_settings_defaults(monkeypatch):
    monkeypatch.setattr("llm.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("LITELLM_BASE_URL", "http://litellm.local")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-secret")
    monkeypatch.setenv("LITELLM_MODEL", "gpt-test")
    for name in ("GUARD_MODEL", "SCORER_MODEL", "TOOL_MODE", "LLM_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)

    settings = get_settings()

    assert settings.guard_model == "gpt-5.6-luna"
    assert settings.scorer_model == "gpt-5.6-sol"
    assert settings.tool_mode == "native"
    assert settings.timeout_s == 30.0


def test_chat_parses_tool_calls():
    client = FakeClient(tool_calls=[make_tool_call("lookup_order", '{"order_id":"A-1001"}')])

    result = chat([{"role": "user", "content": "hi"}], "gpt-test", make_settings(), client=client, tools=TOOLS)

    assert result == ChatResult("", [ToolCall("call_1", "lookup_order", {"order_id": "A-1001"})], 100, 20)
    assert client.calls[0]["tools"] == TOOLS
    assert "temperature" not in client.calls[0]


def test_chat_bad_tool_args_kept_raw():
    client = FakeClient(tool_calls=[make_tool_call("lookup_order", "not json")])

    result = chat([], "gpt-test", make_settings(), client=client, tools=TOOLS)

    assert result.tool_calls[0].arguments == {"_raw": "not json"}


def test_json_call_strips_fence():
    client = FakeClient(content='```json\n{"score": 0.2}\n```')

    data, result = json_call("sys", "user", "gpt-guard", make_settings(), client=client)

    assert data == {"score": 0.2}
    assert result.prompt_tokens == 100


def test_json_call_rejects_non_object():
    with pytest.raises(ValueError):
        json_call("sys", "user", "gpt-guard", make_settings(), client=FakeClient(content="[1]"))


def test_default_client_disables_sdk_retries(monkeypatch):
    created = {}

    def fake_openai(**kwargs):
        created.update(kwargs)
        return FakeClient(content=json.dumps({"ok": True}))

    monkeypatch.setattr(openai, "OpenAI", fake_openai)

    make_client(make_settings())

    assert created["max_retries"] == 0
