import config

ENV_NAMES = [
    "MAX_CHUNK_TOKENS", "RERANK_MIN_SCORE", "HYBRID", "RERANK", "QDRANT_URL", "TOP_K", "DATABASE_URL",
]


def _clear(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "_load_env_file", lambda: None)


def test_defaults(monkeypatch):
    _clear(monkeypatch)
    s = config.get_settings()
    assert s.max_chunk_tokens == 350
    assert s.rerank_min_score == 0.0
    assert s.hybrid is True
    assert s.qdrant_url == "http://localhost:6335"
    assert s.database_url == "postgresql://rag:rag@localhost:5440/rag"


def test_env_bool_parsing(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("HYBRID", "off")
    monkeypatch.setenv("RERANK", "1")
    s = config.get_settings()
    assert s.hybrid is False
    assert s.rerank is True


def test_overrides_win(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("TOP_K", "9")
    assert config.get_settings(top_k=2).top_k == 2
    assert config.get_settings().replace(top_k=4).top_k == 4


def test_acl_cannot_be_disabled_from_env(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("ACL", "false")
    assert config.get_settings().acl is True          # role filtering is not an env switch
    assert config.get_settings(acl=False).acl is False  # only code (the ablation runner) can turn it off
