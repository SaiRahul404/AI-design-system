# Project 3: Event-Driven RAG Ingestion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A fully event-driven RAG ingestion pipeline (upload → extract → embed → index, plus a fan-out summary add-on) with a product-style page for uploading documents, watching their progress and asking questions.

**Architecture:** Redis Streams chain three stages; each stage is a consumer group that reacts to the previous stage's event, saves its work, publishes the next event and acks. One `worker.py --stage …` runs any stage, with Project 2's reliability mechanics (retry with backoff, dead-letter queue, idempotency, reclaim from dead workers). Questions (`POST /ask`) are deliberately synchronous: embed the question, cosine-search indexed chunks, answer from them.

**Tech Stack:** Python 3.11, FastAPI + uvicorn, Redis 7 Streams (Docker), `openai` SDK (LiteLLM proxy for chat, OpenAI directly for embeddings), `httpx`, `pytest` + `fakeredis`. Vanilla HTML/JS page. No new libraries beyond Project 2's list.

**Spec:** `docs/superpowers/specs/2026-10-22-rag-ingestion-design.md`

## Global Constraints

- Folder: `Event-Driven-AI-Design-System/project3-rag-ingestion`. Self-contained: own venv, `requirements.txt`, `.env` (git-ignored), `.env.example`, `docker-compose.yml`, `README.md`, tests. No imports from other project folders (copy code on purpose).
- Ports: API **8203**; Redis host port **6382** (`redis://localhost:6382/0`).
- Chat: LiteLLM proxy (`LITELLM_BASE_URL`, `LITELLM_API_KEY`, `LITELLM_MODEL`). Never pass `temperature` (the proxy rejects `temperature=0`). `max_retries=0` on every client.
- Embeddings: OpenAI directly, `OPENAI_API_KEY`, `EMBEDDING_MODEL` default `text-embedding-3-small`, one client per process, optional `OPENAI_FORCE_IPV4`.
- Never print or log API keys. Load `.env` from the project folder (`Path(__file__).parent / ".env"`).
- Uploads: `.txt` and `.md` only. Exactly three pipeline stages plus the `summary` add-on; stages never call each other.
- No LangChain, LlamaIndex, Celery, vector DB, numpy or `python-multipart`.
- Windows: always `encoding="utf-8"` for text file I/O; `time.perf_counter()` for durations.
- Page shows friendly product words only; internals (workers, stream lengths, pending) stay in terminal tools.
- Commands below run from the project folder in PowerShell; tests: `.venv\Scripts\python -m pytest`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>`.

## Review Focus

1. The same file uploaded twice must become two independent documents, both reaching *Ready to search* (no key or file collision). Test: Task 7.
2. A filename with path parts (`../../evil.md`) must be stored inside `data/uploads/` under the doc id, with a clean title. Test: Task 7.
3. Chunks that are embedded but not yet indexed must never be used to answer a question. Test: Task 6.
4. An event delivered twice (worker died after publishing but before acking) must not duplicate chunks or downstream events. Test: Task 3.
5. Non-ASCII text (accents, emoji, Windows CRLF line endings) must extract and chunk correctly. Test: Task 4.

---

## File Structure

```
Event-Driven-AI-Design-System/project3-rag-ingestion/
  .env.example  .gitignore  docker-compose.yml  requirements.txt  pytest.ini  README.md
  store.py          # Redis: stream/group names, document hash, text, chunks, index set, DLQ, stats
  llm.py            # chat via LiteLLM: answer_from_context, one_line_summary, is_retryable
  embeddings.py     # OpenAI embeddings: embed(text) -> vector
  pipeline.py       # Stage table + shared worker plumbing (retries, DLQ, idempotency, heartbeat, reclaim)
  stages.py         # chunk_text + the four stage handlers
  worker.py         # CLI: python worker.py --stage extract|embed|index|summary --name e1
  search.py         # cosine, search over indexed chunks, ask()
  api.py            # FastAPI app: page, upload, list, sample upload, ask
  static/index.html # the product page
  samples/          # ~20 handbook .md files + broken-scan.txt
  demo_questions.md # presenter questions, one per sample doc
  check_setup.py    # Redis + chat + embedding smoke check
  ingest.py  scoreboard.py  queue_status.py  reset.py
  tests/ test_store.py test_llm.py test_embeddings.py test_pipeline.py test_stages.py test_worker.py test_search.py test_api.py test_scoreboard.py
```

---

### Task 1: Scaffold and Redis store

**Files:**
- Create: `.env.example`, `.gitignore`, `docker-compose.yml`, `requirements.txt`, `pytest.ini`, `store.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Produces (in `store.py`):
  - Constants: `UPLOADED = "doc-uploaded"`, `EXTRACTED = "doc-extracted"`, `EMBEDDED = "doc-embedded"`, `DLQ = "ingest-dlq"`, `INDEX_SET = "index:chunks"`, `DOCS_ZSET = "docs"`, `GROUPS = [(UPLOADED, "extract"), (EXTRACTED, "embed"), (EXTRACTED, "summary"), (EMBEDDED, "index")]`, `SOCKET_TIMEOUT_S = 10`
  - `get_redis() -> redis.Redis` (`REDIS_URL` default `redis://localhost:6382/0`, `decode_responses=True`, `socket_timeout=SOCKET_TIMEOUT_S`)
  - `ensure_groups(r) -> None` — every group in `GROUPS`, `id="0"`, `mkstream=True`, ignore `BUSYGROUP`
  - `create_document(r, filename: str, data: bytes, uploads_dir: Path) -> str` — new `doc_id = uuid4().hex`; writes `uploads_dir/<doc_id><ext>` (ext = lowercased suffix of the file's *base name*); hash `doc:<id>` = `{title, filename, path, status: "uploaded", retries: 0, created_at}`; `ZADD docs created_at doc_id`; `XADD doc-uploaded {doc_id}`. Title = base name without extension, `-`/`_` → spaces, capitalised first letter.
  - `get_doc(r, doc_id) -> dict | None`, `update_doc(r, doc_id, **fields) -> None`, `add_retry(r, doc_id) -> int`
  - `list_docs(r) -> list[dict]` — newest first, each dict has `doc_id` plus all hash fields except `path`
  - `publish(r, stream: str, doc_id: str) -> None`, `dead_letter(r, doc_id, stage: str, error: str) -> None` (`XADD ingest-dlq {doc_id, stage, error}`)
  - `save_text(r, doc_id, text) -> None` / `get_text(r, doc_id) -> str | None` (key `text:<id>`)
  - `chunk_key(doc_id, n) -> str` (`chunk:<doc_id>:<n>`), `save_chunk(r, doc_id, n, text, vector: list[float]) -> None` (hash `{doc_id, n, text, vector: json}`)
  - `add_to_index(r, keys: list[str]) -> None` (SADD `index:chunks`), `indexed_chunks(r) -> list[dict]` — each `{doc_id, title, text, vector: list[float]}`
  - `stats(r) -> dict` — `{"stages": {group: {"waiting": int, "in_progress": int}}, "dlq": int, "docs_by_status": {status: int}}`; waiting = entries in the stream after the group's last-delivered id, in_progress = the group's pending count

- [ ] **Step 1: Scaffold files**
  - `requirements.txt`: `fastapi uvicorn openai python-dotenv httpx redis pytest fakeredis` (one per line).
  - `docker-compose.yml`: as Project 2 with host port `6382:6379` and the same comment.
  - `.gitignore`: `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/`.
  - `pytest.ini`: `pythonpath = .`, `testpaths = tests`.
  - `.env.example` (commented like Project 2): `LITELLM_BASE_URL=`, `LITELLM_API_KEY=`, `LITELLM_MODEL=`, `OPENAI_API_KEY=`, `EMBEDDING_MODEL=text-embedding-3-small`, `OPENAI_FORCE_IPV4=false`, `REDIS_URL=redis://localhost:6382/0`, `LLM_TIMEOUT_S=30`, `EMBED_TIMEOUT_S=30`, `MAX_ATTEMPTS=3`, `RETRY_BASE_DELAY_S=1`, `RECLAIM_IDLE_MS=120000`, `CHAOS_FAILURE_RATE=0`, `EMBED_EXTRA_DELAY_MS=0`, `MIN_SIMILARITY=0.3`.
  - Create the venv and install: `python -m venv .venv; .venv\Scripts\python -m pip install -r requirements.txt`.

- [ ] **Step 2: Write failing tests in `tests/test_store.py`** (fixture: `fakeredis.FakeRedis(decode_responses=True)` + `ensure_groups`, `tmp_path` for uploads)
  - `test_ensure_groups_is_repeatable`: calling twice raises nothing; `r.xinfo_groups(EXTRACTED)` names == `{"embed", "summary"}`.
  - `test_create_document_saves_file_hash_and_event`: `create_document(r, "travel-policy.md", b"hi", tmp_path)` → file `tmp_path / f"{doc_id}.md"` holds `b"hi"`; `get_doc` has `status == "uploaded"`, `title == "Travel policy"`, `filename == "travel-policy.md"`; `r.xrange(UPLOADED)[-1][1] == {"doc_id": doc_id}`.
  - `test_list_docs_newest_first_without_path`: two docs → second created is first; no `"path"` key.
  - `test_indexed_chunks_returns_only_indexed`: save chunks 0 and 1, index only chunk 0 → one result with `vector == [0.1, 0.2]` and the doc's title.
  - `test_stats_counts_waiting_and_pending`: create 2 docs; `xreadgroup` one entry as group `extract` → `stats(r)["stages"]["extract"] == {"waiting": 1, "in_progress": 1}`; `docs_by_status == {"uploaded": 2}`.
  - `test_dead_letter_records_stage_and_error`.

- [ ] **Step 3: Run** `.venv\Scripts\python -m pytest tests/test_store.py -v` — Expected: FAIL (`ModuleNotFoundError: store`).

- [ ] **Step 4: Implement `store.py`** with the interfaces above. Module docstring lists the Redis structures, like Project 2's `jobs.py`. If `fakeredis` lacks `xinfo_groups` "last-delivered-id", compute waiting as `len(r.xrange(stream, min="(" + last_id))` using whatever field it does provide; real Redis 7 behaviour is the reference.

- [ ] **Step 5: Run** the tests — Expected: PASS.

- [ ] **Step 6: Commit** `git add Event-Driven-AI-Design-System/project3-rag-ingestion` → `feat(p3): scaffold and redis store`.

---

### Task 2: Chat and embedding clients, setup check

**Files:**
- Create: `llm.py`, `embeddings.py`, `check_setup.py`
- Test: `tests/test_llm.py`, `tests/test_embeddings.py`

**Interfaces:**
- Produces (`llm.py`): `Settings` (as Project 2 minus chaos fields), `get_settings() -> Settings`, `answer_from_context(question: str, chunks: list[str], settings=None, client=None) -> str` (`max_tokens=300`), `one_line_summary(text: str, settings=None, client=None) -> str` (`max_tokens=60`), `is_retryable(exc: Exception) -> bool` (False for `openai.AuthenticationError`, `PermissionDeniedError`, `BadRequestError`, `NotFoundError`; True otherwise).
- Produces (`embeddings.py`): `embed(text: str, client=None, model: str | None = None) -> list[float]` — adapted from `Caching-AI-Design-System/project2-layered-cache/embeddings.py` (copied, not imported): returns only the vector; client timeout `EMBED_TIMEOUT_S` (default 30).
- `answer_from_context` system prompt must say: answer only from the numbered context; if the answer isn't there, reply exactly `I don't have that in the documents yet.`

- [ ] **Step 1: Write failing tests** using a fake client object whose `.chat.completions.create(**kw)` / `.embeddings.create(**kw)` records kwargs and returns a minimal response object:
  - `test_answer_sends_question_and_numbered_context`: user message contains `"[1] alpha"`, `"[2] beta"` and the question; `"temperature" not in kwargs`; returns stripped content.
  - `test_one_line_summary_uses_short_max_tokens`: `kwargs["max_tokens"] == 60`.
  - `test_is_retryable_rejects_auth_and_bad_request` and `test_is_retryable_accepts_timeout` (build `openai.APITimeoutError(request=httpx.Request("POST", "http://x"))`).
  - `test_embed_returns_vector_and_uses_model`: `embed("hi", client=fake, model="m") == [0.1, 0.2]`, `kwargs["model"] == "m"`.
  - `test_embed_requires_api_key` (monkeypatch env empty, no client) → `RuntimeError` mentioning `OPENAI_API_KEY`.

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_llm.py tests/test_embeddings.py -v` — Expected: FAIL (modules missing).

- [ ] **Step 3: Implement `llm.py` and `embeddings.py`.**

- [ ] **Step 4: Implement `check_setup.py`**: checks Redis ping, one `one_line_summary("Event-driven systems react to events.")` and one `embed("hello")`, printing each result's latency and `OK`/the error (never the key). Exit code 1 if any fails.

- [ ] **Step 5: Run** tests — Expected: PASS. Then copy `.env.example` to `.env`, fill it (user's values: the same LiteLLM values as Project 2's `.env` and the OpenAI key from the caching project's `.env`; copy them with a script, never print them), `docker compose up -d`, `.venv\Scripts\python check_setup.py` — Expected: three `OK` lines.

- [ ] **Step 6: Commit** → `feat(p3): chat and embedding clients with setup check`.

---

### Task 3: Pipeline plumbing

**Files:**
- Create: `pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: everything in `store.py` (Task 1); `llm.is_retryable` (Task 2).
- Produces (`pipeline.py`):
  - `@dataclass(frozen=True) class Stage: name: str; input_stream: str; output_stream: str | None; working_status: str | None; done_status: str | None` — the group name is `name`.
  - `STAGES: dict[str, Stage]`: `extract` (doc-uploaded → doc-extracted, `"extracting"`, `"extracted"`), `embed` (doc-extracted → doc-embedded, `"embedding"`, `"embedded"`), `index` (doc-embedded → None, `"indexing"`, `"searchable"`), `summary` (doc-extracted → None, None, None).
  - `class PermanentError(Exception)` — a failure that retrying can't fix; its message is shown to users.
  - `is_retryable(exc) -> bool` — False for `PermanentError`, else `llm.is_retryable(exc)`.
  - `@dataclass class Context: retry: Callable[[Callable[[], T]], T]; heartbeat: Callable[[], None]`
  - `with_retries(fn, *, max_attempts: int, base_delay_s: float, sleep_fn, on_retry: Callable[[int, Exception], None]) -> T` — delay `base_delay_s * 2 ** (attempt - 1)`; non-retryable or last attempt re-raises.
  - `Handler = Callable[[redis.Redis, str, Context], None]`
  - `process_event(r, stage: Stage, doc_id: str, handler: Handler, ctx: Context) -> str` → `"done" | "skipped" | "failed"`
  - `make_context(r, stage, consumer: str, message_id: str, doc_id: str, *, max_attempts, base_delay_s, sleep_fn=time.sleep) -> Context` — `on_retry` calls `store.add_retry` and prints `    <stage> <doc_id[:8]> attempt N failed (<error>); retrying in Xs`; `heartbeat` = `r.xclaim(stage.input_stream, stage.name, consumer, min_idle_time=0, message_ids=[message_id], justid=True)` (resets the event's idle time so a live worker on a long document isn't mistaken for dead).
  - `reclaim_one(r, stage, consumer, min_idle_ms) -> tuple[str, str] | None`, `read_next(r, stage, consumer, reclaim_idle_ms, block_ms=2000) -> list[tuple[str, str]]` — reclaim first, else `xreadgroup … ">" count=1`; on `NOGROUP` print a note, `ensure_groups(r)`, return `[]`.
  - `check_reclaim_is_safe(reclaim_idle_ms, max_attempts, base_delay_s, call_timeout_s, extra_delay_s=0.0) -> None` — Project 2's formula, applied **per call** (heartbeats happen between calls).
- `process_event` order (this order is what makes duplicates harmless):
  1. Doc missing, or field `done_<stage.name>` set → `"skipped"`.
  2. If `working_status`: `update_doc(status=working_status)`.
  3. Run handler. On exception: `dead_letter(r, doc_id, stage.name, error)`; if stage is `summary` → `update_doc(summary_error=…)` only; else `update_doc(status="failed", error=<user message>, failed_stage=stage.name)` where user message = the `PermanentError` text, otherwise `"Something went wrong while <working_status>."`. Return `"failed"`.
  4. If `output_stream`: `publish(...)`.
  5. `update_doc(**{f"done_{name}": 1, f"{name}_done_at": time.time()}, status=done_status if set)` → `"done"`.

- [ ] **Step 1: Write failing tests** (fakeredis + groups; handlers are small fakes; `sleep_fn=list.append`):
  - `test_success_publishes_next_event_and_sets_status`: extract stage, handler no-op → `"done"`, `doc-extracted` has the doc_id, status `"extracted"`, `done_extract == "1"`.
  - `test_second_delivery_is_skipped_and_publishes_nothing` (Review Focus 4): process the same event twice → second returns `"skipped"`; `r.xlen(EXTRACTED) == 1`.
  - `test_permanent_error_dead_letters_with_user_message`: handler raises `PermanentError("The file is empty")` → `"failed"`, status `"failed"`, `error == "The file is empty"`, DLQ entry has `stage == "extract"`, nothing published.
  - `test_summary_failure_keeps_document_status`: doc status `"searchable"`; summary handler raises `RuntimeError` → status still `"searchable"`, `summary_error` set.
  - `test_with_retries_backs_off_then_succeeds`: fn fails twice with `RuntimeError` → returns value; sleeps `[1.0, 2.0]`; `on_retry` called with attempts `1, 2`.
  - `test_with_retries_does_not_retry_permanent_error`: one call, re-raised.
  - `test_read_next_recreates_groups_after_flush`: `r.flushdb()` → `read_next(...) == []` and groups exist again.
  - `test_reclaim_takes_over_idle_event`: consumer `dead` reads one entry; `reclaim_one(r, stage, "w2", min_idle_ms=0)` returns it.
  - `test_check_reclaim_is_safe_exits_when_too_low` (`pytest.raises(SystemExit)` for `reclaim_idle_ms=1000`, timeout 30).

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_pipeline.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement `pipeline.py`** with a module docstring mapping each concept to its function (like Project 2's `worker.py` docstring).
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** → `feat(p3): pipeline plumbing - stages, retries, DLQ, idempotency, reclaim`.

---

### Task 4: Stage handlers

**Files:**
- Create: `stages.py`
- Test: `tests/test_stages.py`

**Interfaces:**
- Consumes: `store` (Task 1), `pipeline.Context`, `pipeline.PermanentError` (Task 3).
- Produces (`stages.py`):
  - `CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 100`, `MAX_CHUNKS = 20`
  - `class ChaosError(Exception)`
  - `chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]` — consecutive windows of at most `size` characters, each ending at a whitespace boundary when one exists, each next window starting `overlap` characters before the previous end; `""` → `[]`.
  - `extract(r, doc_id, ctx) -> None` — read bytes from the doc's `path`; `UnicodeDecodeError` or a `\x00` byte → `PermanentError("This file isn't readable text.")`; normalise (`\r\n`→`\n`, collapse runs of spaces/tabs, trim); empty → `PermanentError("The file is empty.")`; more than `MAX_CHUNKS` chunks → `PermanentError("The file is too long (about 14,000 characters max).")`; `save_text`.
  - `make_embed(embed_fn, *, chaos_rate: float = 0.0, extra_delay_ms: int = 0, sleep_fn=time.sleep, rand=random.random) -> Handler` — for each chunk `n`: `vector = ctx.retry(one_chunk)` where `one_chunk` sleeps `extra_delay_ms`, raises `ChaosError("chaos: simulated embedding failure")` when `rand() < chaos_rate`, then calls `embed_fn(chunk)`; `save_chunk`; `ctx.heartbeat()`. Finally `update_doc(chunk_count=len(chunks))`. Chunk keys are deterministic, so a re-run overwrites rather than duplicates.
  - `index(r, doc_id, ctx) -> None` — `add_to_index(r, [chunk_key(doc_id, n) for n in range(chunk_count)])`.
  - `make_summary(summarize_fn) -> Handler` — `update_doc(summary=ctx.retry(lambda: summarize_fn(text[:4000])))`.

- [ ] **Step 1: Write failing tests** (a `Context` whose `retry` calls `with_retries` with `sleep_fn=list.append`, and whose `heartbeat` counts calls):
  - `test_chunk_text_respects_size_and_overlap`: 2,000 words of `"word "` → every chunk ≤ 800 chars, no chunk starts or ends mid-word, consecutive chunks share text; `chunk_text("") == []`; a 50-char text → one chunk.
  - `test_extract_handles_unicode_and_crlf` (Review Focus 5): file bytes `"Café ☕\r\nLine two".encode("utf-8")` → `get_text == "Café ☕\nLine two"`.
  - `test_extract_rejects_binary`, `test_extract_rejects_empty`, `test_extract_rejects_too_long` (each `pytest.raises(PermanentError, match=…)`).
  - `test_embed_saves_every_chunk_and_heartbeats`: text giving 3 chunks, `embed_fn` returns `[1.0, 0.0]` → 3 chunk hashes, `heartbeat` called 3 times, `chunk_count == "3"`.
  - `test_embed_retries_per_chunk_under_chaos`: `rand` yields `[0.1, 0.9, 0.9, 0.9]` with `chaos_rate=0.2` → completes, `embed_fn` called 3 times, one retry recorded (`retries == "1"`).
  - `test_embed_rerun_does_not_duplicate_chunks`: run twice → still exactly 3 `chunk:<id>:*` keys.
  - `test_index_adds_all_chunk_keys`.
  - `test_summary_stores_one_line`.

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_stages.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement `stages.py`.**
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** → `feat(p3): extract, embed, index and summary stage handlers`.

---

### Task 5: Worker CLI

**Files:**
- Create: `worker.py`
- Test: `tests/test_worker.py`

**Interfaces:**
- Consumes: `pipeline` (Task 3), `stages` (Task 4), `llm.one_line_summary`, `embeddings.embed`, `store.get_redis/ensure_groups/get_doc`.
- Produces: `build_handler(stage_name: str, env: Mapping[str, str]) -> tuple[Handler, float]` (handler plus the per-call timeout used by the reclaim check: `EMBED_TIMEOUT_S` for embed, `LLM_TIMEOUT_S` for summary, `5` for extract/index); `run_worker(stage_name: str, name: str) -> None`; CLI `--stage {extract,embed,index,summary}` (required), `--name` (default `<stage>1`).
- Loop: `read_next` → `make_context` → `process_event` → `r.xack(stage.input_stream, stage.name, message_id)` → print `[<name>] <title> -> <outcome> <seconds>s`. Startup line prints stage, input stream and, for embed, `chaos=` and `extra_delay_ms=`. Redis down at startup → `sys.exit("Redis unavailable - run: docker compose up -d")`. `CHAOS_FAILURE_RATE` and `EMBED_EXTRA_DELAY_MS` apply to the embed stage only.

- [ ] **Step 1: Write failing tests:**
  - `test_build_handler_embed_applies_chaos_settings`: env `{"CHAOS_FAILURE_RATE": "1", "EMBED_EXTRA_DELAY_MS": "0", "EMBED_TIMEOUT_S": "7"}` → returned timeout `7.0`; running the handler with a 1-attempt context raises `ChaosError` (monkeypatch `worker.embed` so no network is touched).
  - `test_build_handler_rejects_unknown_stage` → `ValueError`.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement `worker.py`.**
- [ ] **Step 4: Run** all tests — Expected: PASS.
- [ ] **Step 5: Manual check:** Redis up; start `worker.py --stage extract`, `--stage embed`, `--stage index` in three terminals; from a Python shell call `store.create_document(get_redis(), "note.md", b"Event-driven systems react to events.", Path("data/uploads"))`. Expected: three worker log lines, then `get_doc(...)["status"] == "searchable"`.
- [ ] **Step 6: Commit** → `feat(p3): worker CLI for any stage`.

---

### Task 6: Search and ask

**Files:**
- Create: `search.py`
- Test: `tests/test_search.py`

**Interfaces:**
- Consumes: `store.indexed_chunks` (Task 1).
- Produces (`search.py`): `NOT_YET = "I don't have that in the documents yet."`, `TOP_K = 4`, `cosine(a: list[float], b: list[float]) -> float` (0.0 if either norm is 0), `search(r, query_vec, top_k=TOP_K) -> list[dict]` (`{doc_id, title, text, score}`, best first), `ask(r, question: str, embed_fn, answer_fn, min_similarity: float) -> dict` → `{"answer": str, "sources": list[str]}`. If there are no hits, or the best score is below `min_similarity`: return `{"answer": NOT_YET, "sources": []}` **without** calling `answer_fn`. Otherwise call `answer_fn(question, [hit texts with score ≥ min_similarity])`; sources are the unique titles of those hits in score order.

- [ ] **Step 1: Write failing tests:**
  - `test_cosine_basics`: identical → 1.0, orthogonal → 0.0, zero vector → 0.0.
  - `test_search_ignores_unindexed_chunks` (Review Focus 3): chunk A indexed with `[1, 0]`, chunk B saved but not indexed with `[1, 0]` → only A returned.
  - `test_ask_below_cutoff_says_not_yet_without_llm`: best score 0.1, cutoff 0.3 → `NOT_YET`, `answer_fn` never called.
  - `test_ask_answers_with_sources`: two docs above the cutoff → `answer_fn` receives their texts; `sources == ["Refund policy", "Travel policy"]` in score order.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement `search.py`** (pure Python, no numpy).
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** → `feat(p3): cosine search over indexed chunks and ask`.

---

### Task 7: API and sample documents

**Files:**
- Create: `api.py`, `samples/*.md` (20 files), `samples/broken-scan.txt`, `demo_questions.md`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `store` (Task 1), `search.ask` (Task 6), `embeddings.embed`, `llm.answer_from_context`.
- Produces (FastAPI `app`, port 8203; Redis via a cached `get_r()` dependency like Project 2, `ConnectionError` → 503 `"Redis unavailable - run: docker compose up -d"`):
  - `GET /` → `static/index.html` (Task 8 creates it; until then a 404 is fine, and the test is added in Task 8).
  - `POST /documents` body `{filename: str, content_b64: str}` → **202** `{"doc_id", "status": "uploaded"}`. 400 `"Only .txt and .md files are supported."` for other extensions; 400 for invalid base64; 413 if decoded size > 200,000 bytes. Uses only the base name of `filename`.
  - `GET /documents` → `{"documents": list_docs(r)}`.
  - `POST /demo/upload-samples` → uploads every file in `samples/` via `create_document`, returns `{"count": int, "accepted_in_s": float}`.
  - `POST /ask` body `{question: str (min_length 1)}` → `ask(r, question, embed, answer_from_context, MIN_SIMILARITY)`; any embedding/LLM exception → 502 `"Couldn't answer right now, please try again."`.
  - `UPLOADS_DIR = Path(__file__).parent / "data" / "uploads"`, created on startup; `MIN_SIMILARITY` from env (default 0.3).
- Samples: 20 short made-up handbook sections for a fictional company "Brightleaf Co." (two to five paragraphs each, 1,500–5,000 characters), one topic each: refunds, travel expenses, remote work, passwords and security, onboarding, public holidays, parental leave, equipment requests, expense approvals, code of conduct, incident response, data retention, customer support hours, shipping times, product warranty, training budget, performance reviews, office access, sustainability, wellness allowance. Each contains at least one specific, unique fact (a number, deadline or name) that a question can target. `broken-scan.txt` contains invalid UTF-8 bytes (write it as bytes, e.g. `b"\xff\xfe\x00\x81" * 64`). `demo_questions.md`: one question per sample with its expected answer, plus one question nothing answers.

- [ ] **Step 1: Write failing tests** (`TestClient`; override `get_r` with fakeredis; monkeypatch `api.UPLOADS_DIR` to `tmp_path`; monkeypatch `api.embed`/`api.answer_from_context` with fakes):
  - `test_upload_returns_202_and_publishes_event`.
  - `test_same_file_twice_makes_two_documents` (Review Focus 1): two uploads of the same name/content → two different ids, two files, two `doc-uploaded` events.
  - `test_upload_strips_path_from_filename` (Review Focus 2): filename `"../../evil.md"` → saved file's parent is `tmp_path`; title `"Evil"`.
  - `test_upload_rejects_other_extensions` (400), `test_upload_rejects_too_large` (413), `test_upload_rejects_bad_base64` (400).
  - `test_list_documents_hides_path`.
  - `test_upload_samples_uploads_every_sample`: `count == 21`.
  - `test_ask_returns_answer_and_sources`, `test_ask_returns_502_when_embedding_fails`.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement `api.py`; write the samples and `demo_questions.md`** (all files UTF-8).
- [ ] **Step 4: Run** all tests — Expected: PASS.
- [ ] **Step 5: Commit** → `feat(p3): upload, list, sample-upload and ask API with sample handbook`.

---

### Task 8: Product page

**Files:**
- Create: `static/index.html`
- Modify: `api.py` (serve `/`), `tests/test_api.py`

**Interfaces:**
- Consumes: `POST /documents`, `GET /documents`, `POST /demo/upload-samples`, `POST /ask` (Task 7).
- Page sections, in order: title "Brightleaf Knowledge Base" with a one-line subtitle; a drop zone plus file picker (`.txt,.md`, multiple; each file read with `FileReader.readAsDataURL`, the base64 part posted) that shows "Got it! We're adding N documents." at once; an **Ask a question** box (answer text plus "From: <titles>", or the not-yet sentence); a **Documents** list (title, status chip, one-line summary when present, short error when failed). Poll `GET /documents` every 1 s. Small, low-key bottom-right presenter button "Upload sample documents", disabled while that request is in flight.
- Status words (exact): `uploaded` → "In line for reading", `extracting` → "Reading", `extracted` → "In line for embedding", `embedding` → "Embedding", `embedded` → "In line for indexing", `indexing` → "Indexing", `searchable` → "Ready to search", `failed` → "Couldn't process this file" plus the `error` text. When `retries > 0` and not finished, add "Took a second try…".
- Style: same clean look as the summarizer pages (readable on a projector, large type); no worker counts, stream names or charts. Vanilla HTML/CSS/JS inline, no external scripts.

- [ ] **Step 1: Write failing test** `test_root_serves_page`: `GET /` → 200, `text/html`, body contains `"Ask a question"` and `"Upload sample documents"`.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement the page and the `/` route** (`FileResponse`).
- [ ] **Step 4: Run** tests — Expected: PASS.
- [ ] **Step 5: Manual check** with Redis, the API (`.venv\Scripts\uvicorn api:app --port 8203`) and one worker per stage: click "Upload sample documents" → 21 entries appear at once; documents wait at "In line for embedding"; all but `Broken scan` reach "Ready to search"; `Broken scan` shows "Couldn't process this file — This file isn't readable text."; a demo question is answered with its source; the unanswerable question gives the not-yet sentence.
- [ ] **Step 6: Commit** → `feat(p3): product page for uploads, progress and questions`.

---

### Task 9: Terminal tools

**Files:**
- Create: `scoreboard.py`, `ingest.py`, `queue_status.py`, `reset.py`
- Test: `tests/test_scoreboard.py`

**Interfaces:**
- Consumes: `store.stats`, `store.get_redis` (Task 1); the API (Task 7).
- Produces:
  - `scoreboard.summarize(docs: list[dict], start: float, accepted_in_s: float) -> dict` → `{"total", "accepted_in_s", "extract_s", "embed_s", "index_s", "searchable", "failed"}`; each `<stage>_s` = latest `<stage>_done_at` minus `start` over the docs that have it, rounded to 0.1, or `None`. `format_scoreboard(summary: dict) -> str` (aligned table; `None` shown as `-`).
  - `ingest.py --docs N` (default: every sample) `--url` (default `http://localhost:8203`): posts the first N sample files concurrently with `httpx.AsyncClient` to `POST /documents`, records `accepted_in_s`, polls `GET /documents` every 1 s until those ids are all `searchable` or `failed` (timeout `--timeout` default 600 s), prints `format_scoreboard`.
  - `queue_status.py`: prints `store.stats` as a table: stage, waiting, in progress; DLQ size; document counts by status. `--watch` refreshes every 2 s.
  - `reset.py`: `FLUSHDB` on `REDIS_URL` and deletes everything inside `data/uploads/`; prints what it cleared. Asks for no confirmation (it's a demo tool), but prints the Redis URL it is about to flush first.

- [ ] **Step 1: Write failing tests** `test_summarize_stage_times`, `test_summarize_counts_failed_and_handles_missing_stages` (a failed doc with only `extract_done_at`), `test_format_scoreboard_shows_dash_for_none`.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement the four scripts.**
- [ ] **Step 4: Run** all tests — Expected: PASS. Manual: `reset.py`, then with API + 3 workers running, `ingest.py --docs 5` prints a scoreboard with 5 searchable.
- [ ] **Step 5: Commit** → `feat(p3): ingest scoreboard, queue status and reset tools`.

---

### Task 10: README with measured experiments

**Files:**
- Create: `README.md` (project)
- Modify: `Event-Driven-AI-Design-System/README.md` (add Project 3 row, ports line, a one-paragraph "Project 3" section)

- [ ] **Step 1: Run each spec experiment for real and record the numbers** (`reset.py` between runs; run the summary add-on only in experiment 7):
  1. One document: `ingest.py --docs 1`; ask its demo question.
  2. 20 at once, 1 worker per stage: `ingest.py`; watch `queue_status.py --watch`; note where the waiting count builds up. If embedding drains in under ~30 s, set `EMBED_EXTRA_DELAY_MS` (try 500) and record the value used.
  3. Scale: rerun 2, starting `worker.py --stage embed --name embed2` mid-run; compare `embed_s`.
  4. Bad file: confirm `broken-scan.txt` is dead-lettered at `extract` while all others finish.
  5. `CHAOS_FAILURE_RATE=0.2` on the embed worker: retries in the log, every document still searchable.
  6. Crash: with `$env:EMBED_TIMEOUT_S="5"; $env:RECLAIM_IDLE_MS="20000"` in both embed terminals, kill `embed1` mid-document, start `embed2`; record the "reclaimed" log line and the outcome.
  7. Fan-out and replay: after everything is searchable, start `worker.py --stage summary`; it summarises every existing document; the page shows the summaries.
  Also tune `MIN_SIMILARITY` against `demo_questions.md` (every demo question answered, the unanswerable one gets the not-yet sentence) and record the value.
- [ ] **Step 2: Write `README.md`** following Project 2's README: diagram, a concepts table (concept → what it solves → code location: chained events, claim check, consumer groups per stage, per-stage scaling, retry per chunk, DLQ, idempotency via `done_<stage>`, heartbeat, reclaim, fan-out + replay, synchronous `/ask` and why), setup, run (one process per terminal: API, `extract`, `embed`, `index`, optional `summary`), **Demo UI presenter script** (upload samples → watch the embedding backlog → ask a question that isn't ready yet, then again → add `embed2` → show the broken file → start the summary add-on), the experiments with measured tables, the reset command, and the LiteLLM rate-limit note (questions and summaries use chat calls; 21 summaries + a few questions stay well under 100/min). Put `MIN_SIMILARITY` and any `EMBED_EXTRA_DELAY_MS` used in the README.
- [ ] **Step 3: Update the folder README** with the Project 3 row and ports (`8203`, Redis `6382`).
- [ ] **Step 4: Run** the full test suite — Expected: all PASS.
- [ ] **Step 5: Commit** → `docs(p3): README with measured experiments and presenter script`.
