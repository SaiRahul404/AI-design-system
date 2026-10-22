from types import SimpleNamespace

import pytest

import embeddings
from embeddings import embed


class FakeEmbeddings:
    def __init__(self):
        self.kwargs = None
        self.embeddings = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])])


def test_embed_returns_vector_and_uses_model():
    fake = FakeEmbeddings()
    assert embed("hi", client=fake, model="m") == [0.1, 0.2]
    assert fake.kwargs == {"model": "m", "input": "hi"}


def test_embed_requires_api_key(monkeypatch):
    monkeypatch.setattr(embeddings, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        embed("hi")
