import fakeredis
import pytest

import worker
from pipeline import Context
from stages import ChaosError
from store import create_document, ensure_groups, save_text


def test_build_handler_embed_applies_chaos_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "embed", lambda text: pytest.fail("chaos should fail before any network call"))
    handler, timeout = worker.build_handler("embed", {"CHAOS_FAILURE_RATE": "1", "EMBED_EXTRA_DELAY_MS": "0",
                                                      "EMBED_TIMEOUT_S": "7"})
    assert timeout == 7.0
    r = fakeredis.FakeRedis(decode_responses=True)
    ensure_groups(r)
    doc_id = create_document(r, "a.md", b"x", tmp_path)
    save_text(r, doc_id, "some text")
    with pytest.raises(ChaosError):
        handler(r, doc_id, Context(retry=lambda fn: fn(), heartbeat=lambda: None))


def test_build_handler_timeouts_per_stage():
    assert worker.build_handler("extract", {})[1] == 5.0
    assert worker.build_handler("index", {})[1] == 5.0
    assert worker.build_handler("summary", {"LLM_TIMEOUT_S": "12"})[1] == 12.0


def test_build_handler_rejects_unknown_stage():
    with pytest.raises(ValueError):
        worker.build_handler("rerank", {})
