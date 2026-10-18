from types import SimpleNamespace

import pytest

from embeddings import embed


class FakeEmbeddingsClient:
    def __init__(self):
        self.calls = []
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])], usage=SimpleNamespace(total_tokens=5))


def test_embed_returns_vector_and_tokens():
    client = FakeEmbeddingsClient()

    vector, tokens = embed("How do refunds work?", client=client)

    assert (vector, tokens) == ([0.1, 0.2], 5)
    assert client.calls[0]["model"] == "text-embedding-3-small"
    assert client.calls[0]["input"] == "How do refunds work?"


def test_embed_missing_key_names_variable(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        embed("hello")
