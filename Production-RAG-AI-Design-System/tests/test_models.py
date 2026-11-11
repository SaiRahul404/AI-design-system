import math
from types import SimpleNamespace

import pytest

from config import get_settings
from embeddings import DenseEmbedder, cache_key
from llm import LLM
from tests.fakes import FakeCache, FakeDense, fake_openai_embeddings


def _settings():
    return get_settings(openai_api_key="test", litellm_base_url="http://x", litellm_api_key="k")


def test_dense_uses_cache_and_batches():
    client, calls = fake_openai_embeddings()
    cache = FakeCache()
    texts = [f"text number {i}" for i in range(130)]
    s = _settings()
    cache.put_many(s.embed_model, {cache_key(s.embed_model, t): [9.0] * 4 for t in texts[:10]})
    emb = DenseEmbedder(s, client=client, cache=cache)
    out = emb.embed(texts)
    assert [len(c) for c in calls] == [64, 56]
    assert out[0] == [9.0] * 4  # from cache
    assert out[10] == [float(len(texts[10]))] * 4  # from the API, order kept
    assert len(out) == 130
    # second call is served entirely from cache
    emb.embed(texts)
    assert len(calls) == 2


def _chat_client(content):
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        msg = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3))

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), seen


def test_llm_never_sends_temperature():
    client, seen = _chat_client("hi")
    result = LLM(_settings(), client=client).chat("m", [{"role": "user", "content": "x"}])
    assert "temperature" not in seen
    assert result.content == "hi" and result.prompt_tokens == 7 and result.completion_tokens == 3


def test_llm_joins_content_parts():
    client, _ = _chat_client([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
    assert LLM(_settings(), client=client).chat("m", []).content == "ab"


def test_json_call_strips_fences():
    client, seen = _chat_client('```json\n{"score": 0.5}\n```')
    data, _ = LLM(_settings(), client=client).json_call("m", [])
    assert data == {"score": 0.5}
    assert seen["response_format"] == {"type": "json_object"}


def test_json_call_bad_json_raises():
    client, _ = _chat_client("not json")
    with pytest.raises(ValueError):
        LLM(_settings(), client=client).json_call("m", [])


def test_fake_dense_similarity():
    a, b, c = FakeDense(64).embed(["annual leave policy days", "leave policy for annual days off", "laptop invoice"])
    cos = lambda x, y: sum(i * j for i, j in zip(x, y))  # vectors are unit length
    assert cos(a, b) > cos(a, c)
    assert math.isclose(cos(a, a), 1.0, rel_tol=1e-9)
