# Sync Bottleneck vs Event-Driven Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build two independent learning projects — a synchronous AI summarizer that breaks under load, and an event-driven rebuild (Redis Streams + workers) that doesn't — each with a load test that prints a comparable scoreboard.

**Architecture:** Project 1 is one FastAPI app that calls the LLM inline with a deliberately small thread pool. Project 2 is a FastAPI app that writes jobs to Redis and returns 202, plus 1..N worker processes that consume a Redis Stream via a consumer group, retry with backoff, dead-letter permanent failures, and reclaim jobs from crashed workers.

**Tech Stack:** Python 3.11, FastAPI, uvicorn, `openai` SDK (pointed at LiteLLM), python-dotenv, httpx, redis-py, Redis 7 (Docker), pytest, fakeredis.

**Spec:** `docs/superpowers/specs/2026-10-16-sync-vs-event-driven-design.md`

## Global Constraints

- **All project paths in this plan (`project1-sync-bottleneck/…`, `project2-event-driven/…`, root `README.md`) are relative to `D:\AI-design-system\Event-Driven-AI-Design-System\`.** Git repo and root `.gitignore` are at `D:\AI-design-system\`.
- Two **self-contained** projects: `project1-sync-bottleneck/` and `project2-event-driven/`. No imports across them, no shared folder. Each has its own `requirements.txt`, `.venv`, `.env`, `.env.example`, `README.md`, `tests/`.
- `llm.py`, `samples.py`, and `scoreboard.py` core logic are **identical** in both projects (copied, not shared) — same model, prompt, `max_tokens`, timeout, chaos logic, sample texts.
- Config via `.env`: `LITELLM_BASE_URL`, `LITELLM_API_KEY`, `LITELLM_MODEL` (one of Luna / Sol / Terra). Optional: `CHAOS_FAILURE_RATE` (default `0`), `CHAOS_EXTRA_LATENCY_MS` (default `0`), `LLM_TIMEOUT_S` (default `30`).
- `.env` is git-ignored; API key is never printed or logged.
- No Celery, no Kafka, no frameworks hiding queue mechanics.
- Load tests default to `--requests 20`.
- Windows/PowerShell commands. Project 1 API on port **8201**, Project 2 API on port **8202** (ruled during execution: 8001/8002 are taken by a Docker container on this machine), Redis on **6379**.
- Unit tests never call the real LLM (fake client / monkeypatch). Live runs are separate, explicit steps.

## Review Focus

1. **Missing/empty `.env` values** → `get_settings()` raises `RuntimeError` naming the missing variable, never echoing the key. Test in Task 1 (and copied in Task 5).
2. **Empty `text` in a request** → 422 from both APIs (`min_length=1`). Tests in Task 2 and Task 7.
3. **Redis not running** → Project 2 API returns 503 `"Redis unavailable - run: docker compose up -d"`; worker exits with that message. Test in Task 7.
4. **Unknown job id** → `GET /jobs/{id}` returns 404. Test in Task 7.
5. **Duplicate delivery / reclaim of a finished job** → worker skips a job already `done` and acks without calling the LLM. Test in Task 8.

---

### Task 1: Repo init + Project 1 LLM module

**Files:**
- Create: `.gitignore` (root: `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`)
- Create: `project1-sync-bottleneck/requirements.txt` (fastapi, uvicorn, openai, python-dotenv, httpx, pytest)
- Create: `project1-sync-bottleneck/.env.example`
- Create: `project1-sync-bottleneck/llm.py`
- Create: `project1-sync-bottleneck/check_llm.py`
- Test: `project1-sync-bottleneck/tests/test_llm.py`

**Interfaces:**
- Produces (`llm.py`):
  - `@dataclass(frozen=True) class Settings: base_url: str; api_key: str; model: str; timeout_s: float = 30.0; max_tokens: int = 80; chaos_failure_rate: float = 0.0; chaos_extra_latency_ms: int = 0`
  - `get_settings() -> Settings` — loads `.env` from the project dir via python-dotenv; raises `RuntimeError("Missing required setting: <NAME> (set it in .env)")` for missing/empty required vars.
  - `class ChaosError(Exception)` — message `"chaos: simulated LLM failure"`.
  - `summarize(text: str, settings: Settings | None = None, client=None) -> str` — applies chaos latency, then chaos failure (`random.random() < rate`), then `client.chat.completions.create(model=..., max_tokens=..., timeout=..., messages=[{"role":"system","content":"Summarize the user's text in one short sentence."},{"role":"user","content":text}])`; returns stripped content. Default client: `OpenAI(base_url=settings.base_url, api_key=settings.api_key)`.
  - `is_retryable(exc: Exception) -> bool` — `False` for `openai.AuthenticationError`, `PermissionDeniedError`, `BadRequestError`, `NotFoundError`; `True` otherwise (incl. `ChaosError`, timeouts, 429, 5xx).

- [ ] **Step 1:** `git init` in `D:\AI-design-system`, create root `.gitignore`, `python -m venv .venv` in `project1-sync-bottleneck`, install requirements.
- [ ] **Step 2: Write failing tests** in `tests/test_llm.py`:
  - `test_get_settings_missing_key_names_variable` — monkeypatch env with `LITELLM_API_KEY=""`; `pytest.raises(RuntimeError, match="LITELLM_API_KEY")`; assert secret values from other vars are not in the message.
  - `test_summarize_returns_model_text` — fake client returning `"  A summary.  "` → `"A summary."`; assert fake received `model` and `max_tokens=80`.
  - `test_chaos_rate_one_always_fails` — `chaos_failure_rate=1.0` → raises `ChaosError`, fake client never called.
  - `test_is_retryable` — `ChaosError` → True; `TimeoutError` → True; an `openai.AuthenticationError` instance → False.
- [ ] **Step 3:** Run `.venv\Scripts\python -m pytest tests -v` → FAIL (module missing).
- [ ] **Step 4:** Implement `llm.py` per Interfaces.
- [ ] **Step 5:** Run tests → PASS.
- [ ] **Step 6:** Write `check_llm.py`: calls `summarize` 3 times on a sample text, prints model name and each latency in seconds (never the key). Write `.env.example` with the three required + three optional vars.
- [ ] **Step 7: Commit** `feat(p1): llm client with chaos switch`.

### Task 2: Project 1 synchronous API

**Files:**
- Create: `project1-sync-bottleneck/app.py`
- Test: `project1-sync-bottleneck/tests/test_app.py`

**Interfaces:**
- Consumes: `llm.summarize`
- Produces: `POST /summarize` body `{"text": str (min_length=1)}` → 200 `{"summary": str, "latency_s": float}`; on any LLM exception → 502 `{"detail": "LLM call failed: <ExceptionClass>"}` (nothing stored — the request is lost). Endpoint is a plain `def` (runs in thread pool). On startup (lifespan), set `anyio.to_thread.current_default_thread_limiter().total_tokens = SYNC_MAX_CONCURRENCY` (env, default `4`) and log it — this models "the server only has N workers".

- [ ] **Step 1: Write failing tests** (TestClient, monkeypatch `app.summarize`):
  - `test_summarize_ok` → 200, `summary == "S"`.
  - `test_llm_failure_returns_502` → summarize raises `ChaosError` → 502, detail contains `"ChaosError"`.
  - `test_empty_text_422` → `{"text": ""}` → 422.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement `app.py`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat(p1): synchronous summarize API with bounded thread pool`.

### Task 3: Project 1 scoreboard + load test

**Files:**
- Create: `project1-sync-bottleneck/samples.py`, `scoreboard.py`, `loadtest.py`
- Test: `project1-sync-bottleneck/tests/test_scoreboard.py`

**Interfaces:**
- Produces:
  - `samples.SAMPLE_TEXTS: list[str]` — 5 short paragraphs (2–4 sentences each); request `i` uses `SAMPLE_TEXTS[i % 5]`.
  - `@dataclass class RequestResult: outcome: str  # "ok" | "error" | "timeout" | "failed_dlq" | "lost"; latency_s: float | None; accept_latency_s: float | None = None`
  - `percentile(values: list[float], p: float) -> float | None` — nearest-rank (`ceil(p/100*n)`-th smallest); `None` for empty.
  - `summarize_results(results: list[RequestResult], wall_time_s: float) -> dict` with keys `sent, succeeded, failed, timed_out, dead_lettered, lost, p50_s, p95_s, accept_p50_s, accept_p95_s, wall_time_s`. For sync: `lost = failed + timed_out` (no record survives). Latency percentiles over `ok` results only.
  - `format_scoreboard(title: str, stats: dict) -> str` — fixed-width table; `None` shown as `-`.
  - `loadtest.py --requests N (default 20) --url http://127.0.0.1:8001 --timeout 30`: fires N concurrent `POST /summarize` with `httpx.AsyncClient`, maps 200→ok, httpx timeout→timeout, other→error, prints `format_scoreboard("SYNC", ...)`.

- [ ] **Step 1: Write failing tests:**
  - `test_percentile_nearest_rank` — `[1..10]`: p50 → 5, p95 → 10; `[]` → None.
  - `test_summarize_results_sync_counts` — 3 ok, 1 error, 1 timeout → `succeeded 3, failed 1, timed_out 1, lost 2, sent 5`.
  - `test_format_scoreboard_shows_dash_for_none` — `"-"` appears for `accept_p50_s=None`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat(p1): load test and scoreboard`.

### Task 4: Project 1 live run, tuning, README

**Files:**
- Create: `project1-sync-bottleneck/README.md`

- [ ] **Step 1:** User fills `project1-sync-bottleneck\.env` (copy of `.env.example`). Run `.venv\Scripts\python check_llm.py` → three latencies printed. Record typical latency L.
- [ ] **Step 2:** Start API: `.venv\Scripts\uvicorn app:app --port 8001`. Run `loadtest.py --requests 5` → all ok.
- [ ] **Step 3:** Run `--requests 50`. Expected: p95 grows to roughly `50/4 × L`; if no timeouts appear, lower `--timeout` default or `SYNC_MAX_CONCURRENCY` so ≥ some timeouts appear at 50 requests. Record chosen defaults in README.
- [ ] **Step 4:** Restart with `CHAOS_FAILURE_RATE=0.2`, run `--requests 20` → ~4 failed, `lost` > 0.
- [ ] **Step 5:** README: setup, run commands, Experiments 1–3 (baseline / burst / failures) each with "run" + "what you should observe" + "why (the synchronous bottleneck)". Include the measured scoreboard output.
- [ ] **Step 6: Commit** `docs(p1): README with experiments and tuned defaults`.

### Task 5: Project 2 scaffold + copied modules

**Files:**
- Create: `project2-event-driven/requirements.txt` (Task 1 list + redis, fakeredis)
- Create: `project2-event-driven/docker-compose.yml` (service `redis`, image `redis:7`, port `6379:6379`)
- Create: `project2-event-driven/.env.example` (Task 1 vars + `REDIS_URL=redis://localhost:6379/0`, `MAX_ATTEMPTS=3`, `RETRY_BASE_DELAY_S=1`, `RECLAIM_IDLE_MS=60000`)
- Copy: `llm.py`, `check_llm.py`, `samples.py`, `scoreboard.py`, `tests/test_llm.py`, `tests/test_scoreboard.py` from Project 1 unchanged.

- [ ] **Step 1:** venv + install; `docker compose up -d`; `docker compose exec redis redis-cli ping` → `PONG`.
- [ ] **Step 2:** Run copied tests → PASS. Verify identity: `fc /b ..\project1-sync-bottleneck\llm.py llm.py` → "no differences" (same for `samples.py`).
- [ ] **Step 3: Commit** `feat(p2): scaffold event-driven project`.

### Task 6: Project 2 job store

**Files:**
- Create: `project2-event-driven/jobs.py`
- Test: `project2-event-driven/tests/test_jobs.py`

**Interfaces:**
- Produces (`jobs.py`), all taking a `redis.Redis` (decode_responses=True) `r` as first arg:
  - Constants: `STREAM = "summarize-jobs"`, `GROUP = "summarizers"`, `DLQ_STREAM = "summarize-dlq"`, job key `f"job:{job_id}"`.
  - `get_redis() -> redis.Redis` from `REDIS_URL`.
  - `ensure_group(r) -> None` — `XGROUP CREATE STREAM GROUP id=0 mkstream`, ignore BUSYGROUP.
  - `enqueue_job(r, text: str) -> str` — uuid4 hex id; HSET `status=queued, text, attempts=0, created_at=<time.time()>`; XADD `STREAM {"job_id": id}`; returns id.
  - `get_job(r, job_id: str) -> dict | None`.
  - `mark_processing(r, job_id) -> int` — sets `status=processing`, HINCRBY attempts, returns new attempts.
  - `mark_done(r, job_id, summary: str) -> None` — `status=done, summary, finished_at`.
  - `mark_failed(r, job_id, error: str) -> None` — `status=failed, error, finished_at`; XADD `DLQ_STREAM {"job_id", "error", "attempts"}`.
  - `queue_stats(r) -> dict` — `{"stream_length", "pending", "dlq_length"}` (pending from `XPENDING` summary on GROUP).

- [ ] **Step 1: Write failing tests** (fixture: `fakeredis.FakeRedis(decode_responses=True)` + `ensure_group`):
  - `test_enqueue_creates_queued_job_and_stream_entry` — status `queued`, attempts `"0"`, `queue_stats["stream_length"] == 1`.
  - `test_mark_processing_increments_attempts` — two calls → returns 1 then 2.
  - `test_mark_failed_writes_dlq` — status `failed`, `dlq_length == 1`.
  - `test_ensure_group_twice_is_safe`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS.
- [ ] **Step 5: Commit** `feat(p2): redis job store and streams`.

### Task 7: Project 2 API

**Files:**
- Create: `project2-event-driven/api.py`
- Test: `project2-event-driven/tests/test_api.py`

**Interfaces:**
- Consumes: `jobs.get_redis, ensure_group, enqueue_job, get_job`
- Produces: `POST /jobs {"text": str (min_length=1)}` → **202** `{"job_id": str, "status": "queued"}`; `GET /jobs/{job_id}` → 200 job dict (without `text`) or 404; any `redis.exceptions.ConnectionError` → 503 `{"detail": "Redis unavailable - run: docker compose up -d"}`. Redis client obtained through a FastAPI dependency `get_r()` so tests override it with fakeredis.

- [ ] **Step 1: Write failing tests:**
  - `test_post_returns_202_and_queued` — then `GET` returns `status == "queued"`.
  - `test_get_unknown_job_404`.
  - `test_empty_text_422`.
  - `test_redis_down_503` — dependency returns a client whose methods raise `redis.exceptions.ConnectionError`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS.
- [ ] **Step 5: Commit** `feat(p2): accept-and-queue API`.

### Task 8: Project 2 worker (retries, DLQ, idempotency, reclaim)

**Files:**
- Create: `project2-event-driven/worker.py`
- Test: `project2-event-driven/tests/test_worker.py`

**Interfaces:**
- Consumes: `jobs.*`, `llm.summarize`, `llm.is_retryable`
- Produces:
  - `process_job(r, job_id: str, summarize_fn=summarize, sleep_fn=time.sleep, max_attempts: int = 3, base_delay_s: float = 1.0) -> str` — returns `"skipped" | "done" | "failed"`. Algorithm:
    ```
    job = get_job; if job is None or job.status in (done, failed): return "skipped"
    loop:
      attempt = mark_processing(...)
      try: mark_done(r, id, summarize_fn(job.text)); return "done"
      except Exception as e:
        if not is_retryable(e) or attempt >= max_attempts:
          mark_failed(r, id, f"{type(e).__name__}: {e}"); return "failed"
        sleep_fn(base_delay_s * 2 ** (attempt - 1))
    ```
  - `run_worker(name: str) -> None` — `ensure_group`; loop: first `XAUTOCLAIM STREAM GROUP name min_idle_time=RECLAIM_IDLE_MS start=0-0 count=1` (log "reclaimed <id> from a dead worker"), else `XREADGROUP GROUP name {STREAM: ">"} count=1 block=5000`; for each message `process_job` then `XACK`. Logs one line per job: worker name, job id, attempt, outcome, seconds. On Redis `ConnectionError` at startup: print the 503 message and exit 1.
  - CLI: `python worker.py --name w1`.
  - Startup asserts `RECLAIM_IDLE_MS / 1000 > sum of backoffs + LLM_TIMEOUT_S * MAX_ATTEMPTS` else exit with an explanatory message (prevents stealing live jobs).

- [ ] **Step 1: Write failing tests** (fakeredis, fake `summarize_fn`, recording `sleep_fn`):
  - `test_success_marks_done` → `"done"`, status `done`, summary stored.
  - `test_retries_then_succeeds` — fails twice with `ChaosError` then succeeds → `"done"`, attempts `"3"`, sleeps `[1.0, 2.0]`.
  - `test_exhausted_retries_go_to_dlq` — always `ChaosError`, max 3 → `"failed"`, dlq_length 1, sleeps `[1.0, 2.0]`.
  - `test_non_retryable_goes_straight_to_dlq` — raises `openai.AuthenticationError` → `"failed"`, attempts `"1"`, no sleeps.
  - `test_done_job_is_skipped` — job already `done` → `"skipped"`, summarize_fn not called.
  - `test_reclaim_picks_up_unacked_message` — enqueue, read with consumer `dead` without ack, call the reclaim helper with `min_idle_time=0` as consumer `w2` → returns that job id.
- [ ] **Step 2:** FAIL. **Step 3:** Implement (extract reclaim into `reclaim_one(r, consumer: str, min_idle_ms: int) -> tuple[str, str] | None` returning `(message_id, job_id)`). **Step 4:** PASS.
- [ ] **Step 5: Commit** `feat(p2): worker with retries, DLQ, idempotency, crash recovery`.

### Task 9: Project 2 queue status + load test

**Files:**
- Create: `project2-event-driven/queue_status.py`, `loadtest.py`
- Modify: none (scoreboard reused as copied)

**Interfaces:**
- `queue_status.py` — prints `queue_stats` plus last 5 DLQ entries (job_id, error, attempts).
- `loadtest.py --requests N (20) --url http://127.0.0.1:8002 --timeout 30 --deadline 600 --poll 0.5`: concurrently POST N jobs (record `accept_latency_s`; POST failure → `error`), then poll `GET /jobs/{id}` until all terminal or deadline. `done` → `ok` with `latency_s = finished_at - created_at`; `failed` → `failed_dlq`; non-terminal at deadline → `lost`. Prints `format_scoreboard("EVENT-DRIVEN", ...)` with a progress line each poll ("queued X / processing Y / done Z / failed W").

- [ ] **Step 1:** Add test `test_summarize_results_event_counts` to `tests/test_scoreboard.py` — 3 ok (accept 0.01), 1 failed_dlq → `dead_lettered 1, lost 0, accept_p50_s 0.01`. Run → PASS if scoreboard already handles it; otherwise fix `scoreboard.py` **in both projects identically**.
- [ ] **Step 2:** Implement both scripts.
- [ ] **Step 3: Commit** `feat(p2): queue status and load test`.

### Task 10: Project 2 live experiments + READMEs

**Files:**
- Create: `project2-event-driven/README.md`, `Event-Driven-AI-Design-System/README.md`

- [ ] **Step 1:** User fills `project2-event-driven\.env`. `docker compose up -d`; start `uvicorn api:app --port 8002`; start `python worker.py --name w1`.
- [ ] **Step 2 (Exp 1):** `loadtest.py --requests 5` → all ok.
- [ ] **Step 3 (Exp 2):** `--requests 50` with 1 worker → accept p95 < 0.1s, succeeded 50, lost 0, timed_out 0.
- [ ] **Step 4 (Exp 3):** restart worker with `CHAOS_FAILURE_RATE=0.2` → succeeded ≈ 49–50, dead_lettered ≈ 0–1 (0.2³ ≈ 0.8%), lost 0; `queue_status.py` shows DLQ.
- [ ] **Step 5 (Exp 4):** start `--requests 20`, kill w1 (Ctrl+C) mid-run, start `w2` with `RECLAIM_IDLE_MS` lowered for the demo (still satisfying the startup check) → log shows "reclaimed", lost 0.
- [ ] **Step 6 (Exp 5):** `--requests 50` with w1, w2, w3 → wall time ≈ 1/3 of Exp 2.
- [ ] **Step 7:** Project 2 README: setup, how to run each process in its own terminal, Experiments 1–5 with run / observe / why, measured scoreboards. Root README: what the two projects are, order to do them in, and a side-by-side table of Project 1 Exp 2–3 vs Project 2 Exp 2–3 results.
- [ ] **Step 8: Commit** `docs: experiments and sync vs event-driven comparison`.
