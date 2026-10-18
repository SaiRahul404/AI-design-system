import threading
import time

import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient

import app as app_module
from app import Config
from llm import AnswerResult

VECTORS = {
    "What is your refund policy?": [1.0, 0.0, 0.0],
    "How do refunds work?": [0.95, 0.312, 0.0],  # cosine ~0.95 with the refund question
}


class FakeLLM:
    def __init__(self, fail_times=0):
        self.calls = 0
        self.fail_times = fail_times

    def __call__(self, question, kb):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ValueError("LLM reply is not JSON")
        return AnswerResult("Within 30 days.", "refunds", ["refunds"], 1000, 30, 0)


class FakeEmbed:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def __call__(self, text):
        self.calls += 1
        if self.fail:
            raise RuntimeError("Missing required setting: OPENAI_API_KEY (set it in .env)")
        return VECTORS.get(text, [0.0, 0.0, 1.0]), 7


class DownRedis:
    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise redis.exceptions.ConnectionError("connection refused")
        return fail


@pytest.fixture
def setup(monkeypatch):
    r = fakeredis.FakeRedis(decode_responses=True)
    llm, emb = FakeLLM(), FakeEmbed()
    monkeypatch.setattr(app_module, "KB", dict(app_module.KB))
    monkeypatch.setattr(app_module, "CONFIG", Config(ttl_s=60, semantic_enabled=True, threshold=0.90, invalidate_on_update=True))
    monkeypatch.setattr(app_module, "answer", llm)
    monkeypatch.setattr(app_module, "embed", emb)
    app_module.app.dependency_overrides[app_module.get_r] = lambda: r
    yield TestClient(app_module.app), llm, emb, monkeypatch
    app_module.app.dependency_overrides.clear()


def ask(client, question):
    return client.post("/ask", json={"question": question}).json()


def test_second_identical_question_is_exact_hit(setup):
    client, llm, emb, _ = setup

    first = ask(client, "What is your refund policy?")
    second = ask(client, "  what is your REFUND policy ")

    assert (first["source"], second["source"]) == ("llm", "exact")
    assert second["answer"] == "Within 30 days."
    assert second["tokens"]["prompt"] == 0
    assert llm.calls == 1


def test_paraphrase_is_semantic_hit(setup):
    client, llm, emb, _ = setup

    ask(client, "What is your refund policy?")
    body = ask(client, "How do refunds work?")

    assert body["source"] == "semantic"
    assert body["similarity"] == pytest.approx(0.95, abs=0.001)
    assert body["matched_question"] == "What is your refund policy?"
    assert body["tokens"]["embedding"] == 7 and body["embedding_calls"] == 1
    assert llm.calls == 1


def test_semantic_disabled_goes_to_llm(setup):
    client, llm, emb, monkeypatch = setup
    monkeypatch.setattr(app_module, "CONFIG", Config(ttl_s=60, semantic_enabled=False, threshold=0.90, invalidate_on_update=True))

    ask(client, "What is your refund policy?")
    body = ask(client, "How do refunds work?")

    assert body["source"] == "llm"
    assert emb.calls == 0


def test_redis_down_still_answers(setup):
    client, llm, emb, _ = setup
    app_module.app.dependency_overrides[app_module.get_r] = lambda: DownRedis()

    response = client.post("/ask", json={"question": "What is your refund policy?"})

    assert response.status_code == 200
    assert response.json()["source"] == "llm"
    assert response.json()["cache_error"] is True


def test_embedding_failure_falls_back(setup):
    client, llm, _, monkeypatch = setup
    monkeypatch.setattr(app_module, "embed", FakeEmbed(fail=True))

    first = ask(client, "What is your refund policy?")
    second = ask(client, "What is your refund policy?")

    assert (first["source"], first["cache_error"]) == ("llm", True)
    assert second["source"] == "exact"  # the exact layer still works without embeddings


def test_llm_failure_is_not_cached(setup):
    client, _, _, monkeypatch = setup
    llm = FakeLLM(fail_times=1)
    monkeypatch.setattr(app_module, "answer", llm)

    assert client.post("/ask", json={"question": "What is your refund policy?"}).status_code == 502
    assert ask(client, "What is your refund policy?")["source"] == "llm"
    assert llm.calls == 2


def test_put_invalidates_when_enabled(setup):
    client, llm, _, _ = setup
    ask(client, "What is your refund policy?")

    update = client.put("/kb/refunds", json={"text": "Refunds within 45 days."}).json()

    assert update["invalidated"] == 1
    assert ask(client, "What is your refund policy?")["source"] == "llm"
    assert ask(client, "How do refunds work?")["source"] == "semantic"  # re-cached with the fresh answer


def test_put_does_not_invalidate_when_disabled(setup):
    client, _, _, monkeypatch = setup
    monkeypatch.setattr(app_module, "CONFIG", Config(ttl_s=60, semantic_enabled=True, threshold=0.90, invalidate_on_update=False))
    ask(client, "What is your refund policy?")

    update = client.put("/kb/refunds", json={"text": "Refunds within 45 days."}).json()

    assert update["invalidated"] == 0
    assert ask(client, "What is your refund policy?")["source"] == "exact"  # STALE answer served


def test_put_unknown_topic_404(setup):
    client, _, _, _ = setup
    ask(client, "What is your refund policy?")

    assert client.put("/kb/pizza", json={"text": "x"}).status_code == 404
    assert ask(client, "What is your refund policy?")["source"] == "exact"


def test_cache_stats_and_clear(setup):
    client, _, _, _ = setup
    ask(client, "What is your refund policy?")
    ask(client, "What is your refund policy?")

    stats = client.get("/cache/stats").json()
    assert (stats["exact_hits"], stats["misses"], stats["entries"]) == (1, 1, 1)

    assert client.delete("/cache").json() == {"cleared": True}
    assert client.get("/cache/stats").json()["entries"] == 0


def test_semantic_lookup_failure_falls_back(setup):
    # Review finding: e.g. EMBEDDING_MODEL changed -> cached vectors of another length -> ValueError -> 500.
    client, llm, _, monkeypatch = setup

    def broken(*args, **kwargs):
        raise ValueError("shapes (3,) and (2,) not aligned")

    monkeypatch.setattr(app_module.cache, "semantic_get", broken)

    response = client.post("/ask", json={"question": "What is your refund policy?"})

    assert response.status_code == 200
    assert (response.json()["source"], response.json()["cache_error"]) == ("llm", True)


def test_answer_computed_before_kb_change_is_not_cached(setup):
    # Review finding: a request that read the OLD KB must not store its answer after PUT invalidated.
    client, _, _, monkeypatch = setup

    def llm_while_kb_changes(question, kb):
        client.put("/kb/refunds", json={"text": "Refunds within 45 days."})  # PUT lands mid-request
        return AnswerResult("Within 30 days.", "refunds", ["refunds"], 1000, 30, 0)

    monkeypatch.setattr(app_module, "answer", llm_while_kb_changes)
    ask(client, "What is your refund policy?")
    monkeypatch.setattr(app_module, "answer", FakeLLM())

    assert ask(client, "What is your refund policy?")["source"] == "llm"  # old answer was not cached


def test_cache_errors_are_logged(setup, caplog):
    client, _, _, monkeypatch = setup
    monkeypatch.setattr(app_module, "embed", FakeEmbed(fail=True))

    with caplog.at_level("WARNING"):
        ask(client, "What is your refund policy?")

    assert "embedding failed" in caplog.text
    assert "RuntimeError" in caplog.text


# ---------- stampede protection ----------

class SlowLLM(FakeLLM):
    """Takes a while, like the real LLM, so concurrent requests overlap."""

    def __init__(self, delay_s=0.3, fail_times=0):
        super().__init__(fail_times)
        self.delay_s = delay_s
        self.lock = threading.Lock()

    def __call__(self, question, kb):
        with self.lock:
            self.calls += 1
            calls = self.calls
        time.sleep(self.delay_s)
        if calls <= self.fail_times:
            raise ValueError("LLM reply is not JSON")
        return AnswerResult("No, US and Canada only.", "shipping", ["shipping"], 1000, 30, 0)


def burst(question, n, r):
    """n users asking the same new question at the same moment (calls the endpoint function directly)."""
    results, start = [None] * n, threading.Barrier(n)

    def user(i):
        start.wait()
        try:
            results[i] = app_module.ask(app_module.AskRequest(question=question), r)
        except Exception as exc:  # HTTPException etc.
            results[i] = exc

    threads = [threading.Thread(target=user, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return results


def stampede_config(on, wait_s=5.0):
    return Config(ttl_s=60, semantic_enabled=False, threshold=0.90, invalidate_on_update=True,
                  stampede_protection=on, lock_ttl_ms=5000, wait_s=wait_s, poll_s=0.02)


def test_burst_without_protection_calls_llm_for_everyone(setup):
    _, _, _, monkeypatch = setup
    llm, r = SlowLLM(), fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(app_module, "answer", llm)
    monkeypatch.setattr(app_module, "CONFIG", stampede_config(on=False))

    results = burst("Do you ship to Mexico?", 5, r)

    assert llm.calls == 5  # the stampede: 5 LLM calls for one question


def test_burst_with_protection_calls_llm_once(setup):
    _, _, _, monkeypatch = setup
    llm, r = SlowLLM(), fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(app_module, "answer", llm)
    monkeypatch.setattr(app_module, "CONFIG", stampede_config(on=True))

    results = burst("Do you ship to Mexico?", 5, r)

    assert llm.calls == 1
    assert sorted(res["source"] for res in results) == ["exact", "exact", "exact", "exact", "llm"]
    assert all(res["answer"] == "No, US and Canada only." for res in results)
    assert sum(1 for res in results if res.get("coalesced")) == 4
    assert app_module.cache.stats(r)["coalesced"] == 4


def test_waiters_fall_back_when_lock_holder_died(setup):
    _, _, _, monkeypatch = setup
    llm, r = SlowLLM(delay_s=0), fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(app_module, "answer", llm)
    monkeypatch.setattr(app_module, "CONFIG", stampede_config(on=True, wait_s=0.2))
    app_module.cache.acquire_lock(r, "Do you ship to Mexico?", ttl_ms=60000)  # a holder that crashed

    result = app_module.ask(app_module.AskRequest(question="Do you ship to Mexico?"), r)

    assert result["source"] == "llm"  # waited 0.2 s, then answered anyway (fail-open)
    assert llm.calls == 1


def test_lock_released_when_llm_fails(setup):
    _, _, _, monkeypatch = setup
    llm, r = SlowLLM(delay_s=0, fail_times=1), fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(app_module, "answer", llm)
    monkeypatch.setattr(app_module, "CONFIG", stampede_config(on=True, wait_s=5.0))

    with pytest.raises(app_module.HTTPException):
        app_module.ask(app_module.AskRequest(question="Do you ship to Mexico?"), r)
    started = time.perf_counter()
    result = app_module.ask(app_module.AskRequest(question="Do you ship to Mexico?"), r)

    assert result["source"] == "llm"
    assert time.perf_counter() - started < 1.0  # did not wait for a lock left behind


def test_waiters_do_not_hang_when_lock_holder_llm_fails(setup):
    _, _, _, monkeypatch = setup
    llm, r = SlowLLM(delay_s=0.3, fail_times=1), fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(app_module, "answer", llm)
    monkeypatch.setattr(app_module, "CONFIG", stampede_config(on=True, wait_s=10.0))

    started = time.perf_counter()
    results = burst("Do you ship to Mexico?", 3, r)

    assert time.perf_counter() - started < 3.0  # nobody waited the full 10 s
    assert sum(1 for res in results if isinstance(res, dict) and res["source"] == "llm") >= 1
