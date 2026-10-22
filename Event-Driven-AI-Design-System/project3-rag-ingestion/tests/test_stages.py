import fakeredis
import pytest

from pipeline import Context, PermanentError, with_retries
from stages import MAX_CHUNKS, ChaosError, chunk_text, extract, index, make_embed, make_summary
from store import INDEX_SET, create_document, ensure_groups, get_doc, get_text, save_text, update_doc


@pytest.fixture
def r():
    client = fakeredis.FakeRedis(decode_responses=True)
    ensure_groups(client)
    return client


class Ctx(Context):
    def __init__(self, r, doc_id, max_attempts=3):
        from store import add_retry
        self.beats = 0
        self.sleeps = []
        super().__init__(
            retry=lambda fn: with_retries(fn, max_attempts=max_attempts, base_delay_s=1.0, sleep_fn=self.sleeps.append,
                                          on_retry=lambda attempt, exc: add_retry(r, doc_id)),
            heartbeat=self._beat)

    def _beat(self):
        self.beats += 1


def make_doc(r, tmp_path, data: bytes, name="doc.md"):
    return create_document(r, name, data, tmp_path)


LONG_TEXT = "word " * 2000


def test_chunk_text_respects_size_and_overlap():
    chunks = chunk_text(LONG_TEXT.strip())
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 800
        assert chunk == chunk.strip()
        assert all(w == "word" for w in chunk.split())  # no word was cut in half
    assert chunks[0][-50:].split()[-1] == "word"
    # consecutive chunks overlap: total length is more than the original
    assert sum(len(c) for c in chunks) > len(LONG_TEXT.strip())


def test_chunk_text_edge_cases():
    assert chunk_text("") == []
    assert chunk_text("A short note about refunds.") == ["A short note about refunds."]


def test_chunk_text_overlap_carries_previous_words():
    words = [f"w{i}" for i in range(400)]
    chunks = chunk_text(" ".join(words), size=100, overlap=20)
    for a, b in zip(chunks, chunks[1:]):
        assert b.split()[0] in a.split()


def test_extract_handles_unicode_and_crlf(r, tmp_path):
    doc_id = make_doc(r, tmp_path, "Café ☕\r\nLine two".encode("utf-8"))
    extract(r, doc_id, Ctx(r, doc_id))
    assert get_text(r, doc_id) == "Café ☕\nLine two"


def test_extract_collapses_spaces_and_trims(r, tmp_path):
    doc_id = make_doc(r, tmp_path, b"  Hello \t  world  \n")
    extract(r, doc_id, Ctx(r, doc_id))
    assert get_text(r, doc_id) == "Hello world"


def test_extract_rejects_binary(r, tmp_path):
    doc_id = make_doc(r, tmp_path, b"\xff\xfe\x00\x81" * 64)
    with pytest.raises(PermanentError, match="isn't readable text"):
        extract(r, doc_id, Ctx(r, doc_id))


def test_extract_rejects_nul_bytes(r, tmp_path):
    doc_id = make_doc(r, tmp_path, b"abc\x00def")
    with pytest.raises(PermanentError, match="isn't readable text"):
        extract(r, doc_id, Ctx(r, doc_id))


def test_extract_rejects_empty(r, tmp_path):
    doc_id = make_doc(r, tmp_path, b"   \n  ")
    with pytest.raises(PermanentError, match="empty"):
        extract(r, doc_id, Ctx(r, doc_id))


def test_extract_rejects_too_long(r, tmp_path):
    doc_id = make_doc(r, tmp_path, ("word " * 800 * (MAX_CHUNKS + 2)).encode())
    with pytest.raises(PermanentError, match="too long"):
        extract(r, doc_id, Ctx(r, doc_id))


def three_chunk_doc(r, tmp_path):
    doc_id = make_doc(r, tmp_path, b"x")
    save_text(r, doc_id, ("word " * 400).strip())
    return doc_id, len(chunk_text(("word " * 400).strip()))


def test_embed_saves_every_chunk_and_heartbeats(r, tmp_path):
    doc_id, n = three_chunk_doc(r, tmp_path)
    assert n == 3
    ctx = Ctx(r, doc_id)
    make_embed(lambda text: [1.0, 0.0], sleep_fn=lambda s: None)(r, doc_id, ctx)
    assert len(r.keys(f"chunk:{doc_id}:*")) == 3
    assert ctx.beats == 3
    assert get_doc(r, doc_id)["chunk_count"] == "3"


def test_embed_retries_per_chunk_under_chaos(r, tmp_path):
    doc_id, _ = three_chunk_doc(r, tmp_path)
    rolls = iter([0.1, 0.9, 0.9, 0.9])
    calls = []
    handler = make_embed(lambda text: calls.append(text) or [1.0], chaos_rate=0.2, sleep_fn=lambda s: None,
                         rand=lambda: next(rolls))
    handler(r, doc_id, Ctx(r, doc_id))
    assert len(calls) == 3
    assert get_doc(r, doc_id)["retries"] == "1"


def test_embed_chaos_error_is_raised_when_always_failing(r, tmp_path):
    doc_id, _ = three_chunk_doc(r, tmp_path)
    handler = make_embed(lambda text: [1.0], chaos_rate=1.0, sleep_fn=lambda s: None)
    with pytest.raises(ChaosError):
        handler(r, doc_id, Ctx(r, doc_id))


def test_embed_rerun_does_not_duplicate_chunks(r, tmp_path):
    doc_id, _ = three_chunk_doc(r, tmp_path)
    handler = make_embed(lambda text: [1.0], sleep_fn=lambda s: None)
    handler(r, doc_id, Ctx(r, doc_id))
    handler(r, doc_id, Ctx(r, doc_id))
    assert len(r.keys(f"chunk:{doc_id}:*")) == 3


def test_index_adds_all_chunk_keys(r, tmp_path):
    doc_id = make_doc(r, tmp_path, b"x")
    update_doc(r, doc_id, chunk_count=3)
    index(r, doc_id, Ctx(r, doc_id))
    assert r.smembers(INDEX_SET) == {f"chunk:{doc_id}:{n}" for n in range(3)}


def test_summary_stores_one_line(r, tmp_path):
    doc_id = make_doc(r, tmp_path, b"x")
    save_text(r, doc_id, "Refunds are accepted within 30 days.")
    seen = []
    make_summary(lambda text: seen.append(text) or "Refunds within 30 days.")(r, doc_id, Ctx(r, doc_id))
    assert get_doc(r, doc_id)["summary"] == "Refunds within 30 days."
    assert seen == ["Refunds are accepted within 30 days."]
