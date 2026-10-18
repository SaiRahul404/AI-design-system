import json
from types import SimpleNamespace

import openai
import pytest

from llm import AnswerResult, Settings, answer, get_settings, parse_answer

KB = {"refunds": "Refunds within 30 days.", "cancellations": "Cancel before shipping."}
TOPICS = set(KB)


class FakeClient:
    """Stands in for the OpenAI client so tests never hit the real LLM."""

    def __init__(self, content, prompt=1000, completion=30, cached=768):
        self.calls = []
        usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=cached))
        message = SimpleNamespace(content=content)
        self.response = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def make_settings():
    return Settings(base_url="http://litellm.local", api_key="sk-secret", model="gpt-test")


def test_get_settings_missing_key_names_variable(monkeypatch):
    monkeypatch.setenv("LITELLM_BASE_URL", "http://litellm.local")
    monkeypatch.setenv("LITELLM_MODEL", "gpt-test")
    monkeypatch.setenv("LITELLM_API_KEY", "")

    with pytest.raises(RuntimeError, match="LITELLM_API_KEY") as err:
        get_settings()

    assert "litellm.local" not in str(err.value)


def test_parse_answer_plain_json():
    content = '{"answer":"A","primary_topic":"refunds","topics":["cancellations"]}'

    assert parse_answer(content, TOPICS) == ("A", "refunds", ["refunds", "cancellations"])


def test_parse_answer_strips_code_fence():
    content = '```json\n{"answer":"A","primary_topic":"refunds","topics":["refunds"]}\n```'

    assert parse_answer(content, TOPICS) == ("A", "refunds", ["refunds"])


def test_parse_answer_drops_unknown_topics():
    content = '{"answer":"A","primary_topic":"refunds","topics":["refunds","made_up"]}'

    assert parse_answer(content, TOPICS)[2] == ["refunds"]


def test_parse_answer_rejects_invalid_json():
    with pytest.raises(ValueError):
        parse_answer("Sure! Refunds take 30 days.", TOPICS)


def test_parse_answer_rejects_empty_answer():
    with pytest.raises(ValueError):
        parse_answer('{"answer":"  ","primary_topic":"refunds","topics":[]}', TOPICS)


def test_parse_answer_rejects_unknown_primary_topic():
    with pytest.raises(ValueError):
        parse_answer('{"answer":"A","primary_topic":"pizza","topics":[]}', TOPICS)


def test_answer_returns_tokens():
    content = json.dumps({"answer": "Within 30 days.", "primary_topic": "refunds", "topics": ["refunds"]})
    client = FakeClient(content)

    result = answer("How do refunds work?", KB, settings=make_settings(), client=client)

    assert result == AnswerResult("Within 30 days.", "refunds", ["refunds"], 1000, 30, 768)
    assert "temperature" not in client.calls[0]  # gpt-5.6-terra rejects temperature=0
    assert "Refunds within 30 days." in client.calls[0]["messages"][0]["content"]


def test_default_client_disables_sdk_retries(monkeypatch):
    created = {}
    content = json.dumps({"answer": "A", "primary_topic": "refunds", "topics": []})

    def fake_openai(**kwargs):
        created.update(kwargs)
        return FakeClient(content)

    monkeypatch.setattr(openai, "OpenAI", fake_openai)

    answer("q", KB, settings=make_settings())

    assert created["max_retries"] == 0


def test_parse_answer_rejects_null_answer():
    # Review finding: str(None) == "None" slipped past the empty check and got cached.
    with pytest.raises(ValueError):
        parse_answer('{"answer": null, "primary_topic": "refunds", "topics": []}', TOPICS)


def test_parse_answer_rejects_non_object_json():
    with pytest.raises(ValueError):
        parse_answer('["refunds"]', TOPICS)
