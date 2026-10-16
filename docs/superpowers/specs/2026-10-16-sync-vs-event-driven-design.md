# Sync Bottleneck vs Event-Driven Solution — Design

## Intent and why

The user is learning event-driven architecture for building scalable AI platforms. They want to learn **by building**, not by reading theory. We build the same small AI app twice:

1. **Project 1 — Synchronous Bottleneck:** an API that blocks while the LLM works. Under load it becomes slow, times out, and loses requests when the LLM fails.
2. **Project 2 — Event-Driven Solution:** the same app rebuilt with a queue and workers. Under the same load it accepts everything instantly, processes at a safe rate, retries failures, and never silently loses work.

The point is the **side-by-side comparison**: one load-test script runs against both and prints a scoreboard, so the user sees the difference in numbers, not just in words.

The app itself doesn't matter to the user; the concept does. Chosen app (Claude's call): **AI text summarizer** — send text, get a short summary.

## Goals

- Reproducibly demonstrate the synchronous bottleneck: high latency under burst, timeouts, lost requests on LLM failure.
- Demonstrate how event-driven design fixes each one: instant acceptance (202), queue absorbs bursts, retries with backoff, dead-letter queue (DLQ), recovery after a worker crash, horizontal scaling by adding workers.
- Code small and readable enough that the user can understand every line. Concepts must be visible in the code, not hidden behind frameworks.
- A guided set of experiments (below), each with "what to run" and "what you should observe".

## Non-goals

- Kafka, Kubernetes, cloud deployment, auth, a UI, production hardening.
- Supporting multiple LLM providers beyond the user's LiteLLM proxy.

## Anti-goals (failure even if it works)

- Abstractions or frameworks (Celery, etc.) that hide the queue mechanics the user is trying to learn.
- Leaking the API key (into chat, git, or logs).
- Burning meaningful money: load tests must default small.
- A comparison that isn't fair (different model, prompt, or load between the two projects).

## Constraints

- Windows 11, Python 3.11, Docker 28 available. Project folder `D:\AI-design-system` is empty (not a git repo).
- LLM access is via the user's **LiteLLM proxy** (OpenAI-compatible). Configured models are named Luna, Sol, Terra (GPT models); the user uses **one** of them.
- Config from a `.env` file the user fills in themselves: `LITELLM_BASE_URL`, `LITELLM_API_KEY`, `LITELLM_MODEL`. `.env` is git-ignored; a `.env.example` is committed. Key is never printed or logged.

## Decided design

### Tooling (Claude's call)
- Python + FastAPI + uvicorn for both APIs; official `openai` Python SDK with `base_url` = LiteLLM URL.
- **Redis** (in Docker via `docker-compose.yml`) as the queue/state store for Project 2, using **Redis Streams with consumer groups** (closest to Kafka concepts: consumer groups, acks, pending entries, replay). Python apps run locally in a venv (not in Docker) so the user can watch terminals for each process.
- `httpx` (async) for the load tester.

### Two separate projects (user requirement)
The two systems are **two independent, self-contained projects** in separate top-level folders — no shared code between them:

```
D:\AI-design-system\
  Event-Driven-AI-Design-System\     # user requirement: both projects live here (hyphens: spaces break venvs/shell)
    README.md                        # overview + side-by-side comparison
    project1-sync-bottleneck\        # own requirements.txt, .env, .env.example, README, llm.py, loadtest
    project2-event-driven\           # own requirements.txt, .env, .env.example, README, llm.py, loadtest, docker-compose.yml
  docs\
```

Each can be set up, run and understood on its own. Fairness is kept by giving both projects an **identical** `llm.py` (same model, prompt, `max_tokens`, timeout, chaos logic) and identical load-test sample texts and scoreboard format — duplicated deliberately, not shared.

### LLM module (in each project)
- `llm.py`: `summarize(text) -> str` with the same model, prompt, `max_tokens` (short summary), and a per-call timeout in both projects.
- **Chaos switch** (Claude's call): env `CHAOS_FAILURE_RATE` (default `0`). When > 0, that fraction of calls raises an error before calling the LLM, simulating rate limits/outages, since a real API won't fail on cue. Optionally `CHAOS_EXTRA_LATENCY_MS` to make slowness more visible.

### Project 1 — Synchronous
- `POST /summarize {text}` → calls the LLM inline, waits, returns `{summary}`. On LLM error returns 5xx; the request is simply gone (no retry, no record).
- Server capacity is deliberately bounded and configurable (e.g. `SYNC_MAX_CONCURRENCY`, default small like 4) to simulate a modest server, so the bottleneck is visible at low request counts (and low cost). Requests beyond capacity wait in line inside the server.

### Project 2 — Event-driven
- **API:** `POST /jobs {text}` → creates a job record in Redis (`status=queued`), adds a message to stream `summarize-jobs`, returns **202** `{job_id}` immediately. `GET /jobs/{job_id}` → `{status, summary?, error?, attempts}`.
- **Worker** (`worker.py`, run 1..N copies): reads from the stream via a consumer group, calls its own `llm.py`, writes result, sets `status=done`, acks the message.
  - **Retries:** on failure, retry with exponential backoff up to `MAX_ATTEMPTS` (default 3).
  - **DLQ:** after final failure, copy the message to stream `summarize-dlq`, set `status=failed`, ack the original. Nothing is lost silently.
  - **Idempotency:** if a job is already `done`, skip it (handles duplicate delivery).
  - **Crash recovery:** workers reclaim messages left pending too long by a dead worker (`XAUTOCLAIM`).
  - **Rate control:** each worker processes one job at a time; throughput scales by adding workers.
- Small helper script to inspect queue depth, pending count, and DLQ contents.

### Load tester + scoreboard
- Each project has its own `loadtest.py --requests N` (default N=20) targeting that project's API, fires N requests concurrently with a client timeout (e.g. 30s).
- Sync: records per-request latency, success, timeout, error.
- Event: records accept latency for the POST, then polls until all jobs are `done`/`failed`, records total completion time.
- Prints a scoreboard: requests sent, succeeded, failed, timed out, lost, p50/p95 latency, (event only) accept latency, DLQ count, total wall time. Same short sample texts for both targets.

### Guided experiments (each documented in README with run steps + what to observe)
1. **Baseline:** 5 requests, both systems — both look fine.
2. **Burst:** 50–100 requests — sync latency climbs and timeouts appear; event accepts all in milliseconds and drains the queue.
3. **Failures:** `CHAOS_FAILURE_RATE=0.2` — sync loses ~20% of requests; event retries, near-all complete, leftovers visible in DLQ.
4. **Crash:** kill a worker mid-run, start it again — no jobs lost.
5. **Scale:** 1 → 3 workers — total drain time drops; no API change needed.

### Build order
Built in stages so the user learns incrementally: shared LLM module + `.env` check → Project 1 + load test (see it break) → Project 2 API + single worker → retries + DLQ → crash recovery → scaling experiment. Each stage ends with something the user runs and observes.

## Settled by Claude after review
- Event scoreboard reports both accept latency and end-to-end completion latency (so the comparison with sync is honest).
- Burst experiment uses 1 worker; scaling is shown separately in experiment 5.
- Crash-recovery reclaim threshold is longer than the longest retry backoff, so a live worker's job is never stolen.
- Non-retryable errors (auth 401/403, bad request 400) go straight to the DLQ without retries.
- `git init` the project folder so `.env` (ignored) vs `.env.example` (committed) is real.
- Stage 1 measures real LLM latency first; sync concurrency, client timeout and optional chaos latency are tuned from that so timeouts reliably appear at 50–100 requests.

## Left to the builder
Exact file/folder names, prompt wording, library versions, log format, scoreboard formatting, polling interval, and how Redis keys are named.
