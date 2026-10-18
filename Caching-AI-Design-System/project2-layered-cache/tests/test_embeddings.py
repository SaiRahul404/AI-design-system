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


def test_default_client_is_created_once_and_reused(monkeypatch):
    # Regression: a new client per call meant a new TCP/TLS connection per call,
    # which took ~20 s each on this machine (slow IPv6 fallback). Reuse = ~0.2 s.
    import openai

    import embeddings

    created = []

    def fake_openai(**kwargs):
        created.append(kwargs)
        return FakeEmbeddingsClient()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(openai, "OpenAI", fake_openai)
    monkeypatch.setattr(embeddings, "_client", None)

    embed("one")
    embed("two")

    assert len(created) == 1


def test_force_ipv4_setting_passes_ipv4_http_client(monkeypatch):
    # On networks where IPv6 to api.openai.com stalls (~10 s per new connection), OPENAI_FORCE_IPV4=true fixes it.
    import openai

    import embeddings

    created = []
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_FORCE_IPV4", "true")
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: created.append(kw) or FakeEmbeddingsClient())
    monkeypatch.setattr(embeddings, "_client", None)

    embed("one")

    assert created[0]["http_client"] is not None


def test_ipv4_not_forced_by_default(monkeypatch):
    import openai

    import embeddings

    created = []
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_FORCE_IPV4", "")
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: created.append(kw) or FakeEmbeddingsClient())
    monkeypatch.setattr(embeddings, "_client", None)

    embed("one")

    assert created[0].get("http_client") is None
