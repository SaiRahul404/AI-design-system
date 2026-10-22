# Project 2 — The Event-Driven Solution

The same AI summarizer, rebuilt around a queue. The API **never calls the LLM**. It records the job,
publishes an event, and answers right away. Separate workers do the slow work.

```
client ──POST /jobs──▶ API ──XADD──▶ [ Redis Stream: summarize-jobs ] ──XREADGROUP──▶ worker w1 ──▶ LLM
   ◀── 202 {job_id} ──┘  (ms)                    │                          ├──────▶ worker w2 ──▶ LLM
                                                 │                          └──────▶ worker wN ──▶ LLM
client ──GET /jobs/{id}──▶ API ──▶ job:<id> hash (queued → processing → done | failed)
                                                         failed after retries ──▶ [ summarize-dlq ]
```

## The concepts, and where they live in the code

| Concept | What it solves | Code |
|---|---|---|
| **Accept now, work later (202)** | Users don't wait on the LLM; the API never holds a thread for 1.5 s | `api.py` `create_job` |
| **Durable queue (Redis Stream)** | Bursts are absorbed and visible, and work survives restarts | `jobs.py` `enqueue_job` |
| **Consumer group** | Each event goes to exactly one worker; add workers to scale | `worker.py` `run_worker` (`XREADGROUP`) |
| **Ack (`XACK`)** | An event only counts as handled once a worker confirms it | `worker.py` `run_worker` |
| **Retry with backoff** | A temporary LLM failure doesn't lose the job | `worker.py` `process_job` |
| **Dead-letter queue** | Jobs that keep failing are parked with their error, not dropped | `jobs.py` `mark_failed` |
| **Non-retryable errors** | A bad key or bad request fails fast; no pointless retries | `llm.py` `is_retryable` |
| **Idempotency** | A duplicate or reclaimed event for a finished job is skipped | `worker.py` `process_job` |
| **Crash recovery (`XAUTOCLAIM`)** | A job held by a dead worker is taken over | `worker.py` `reclaim_one` |

## Setup (once)

```powershell
cd D:\AI-design-system\Event-Driven-AI-Design-System\project2-event-driven
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # then fill LITELLM_BASE_URL, LITELLM_API_KEY, LITELLM_MODEL
docker compose up -d        # Redis on localhost:6380 (Docker Desktop must be running)
.venv\Scripts\python -m pytest
```

## Run (one process per terminal, so you can watch each one)

```powershell
# Terminal 1: the API
.venv\Scripts\uvicorn api:app --port 8202
# Terminal 2: a worker (open more terminals with w2, w3, ... to scale)
.venv\Scripts\python worker.py --name w1
# Terminal 3: the load test
.venv\Scripts\python loadtest.py --requests 20
# Any time: look inside the queue
.venv\Scripts\python queue_status.py
```

Between experiments, `docker compose exec redis redis-cli FLUSHDB` gives you a clean queue
(running workers notice and recreate their consumer group).
Restart workers after you change `.env` or environment variables.

> **Heads-up:** `$env:NAME="value"` lasts until you close that PowerShell window, and it only
> applies to processes started from that window. After an experiment, undo it with
> `Remove-Item Env:NAME`. A new terminal doesn't have it, so set it again there if needed.

## Demo UI (for presenting)

Start Redis, the API and at least one worker as above, then open **http://localhost:8202/**.
It looks exactly like Project 1's page (http://localhost:8201/), on purpose: only the architecture
differs. Presenter script (show Project 1 first):

1. Paste a text and click **Summarize**. "Got it! You can keep going." appears at once, and the
   item moves through *In line* → *Working on it* → *Done* in **My summaries**.
2. Click **Simulate 100 other users** (bottom-right). A grid of 100 dots appears and turns blue at
   once ("All 100 accepted in 0.4 s"); dots go yellow while being worked on and green when done
   (dark grey = couldn't summarize, but kept). Then summarize your own text. You still get
   "Got it!" instantly, and you can keep submitting more, or close the tab and reopen it. Your item
   waits *In line* and reaches *Done*. Nothing is lost; nobody is stuck on a spinner.
3. Start more workers (`worker.py --name w3`, …): the line clears faster, and the API and page
   didn't change. (Mind the rate limit below.)
4. Optional, failures: restart the worker with `$env:CHAOS_FAILURE_RATE="0.2"` set in its terminal.
   Some items show *Took a second try…* and still finish. Afterwards
   `Remove-Item Env:CHAOS_FAILURE_RATE` and restart the worker.

> **Rate limit (this machine's LiteLLM proxy allows 100 requests per minute).** One click is 100
> real LLM calls. Wait at least a minute after the Project 1 demo before clicking here, and run
> this demo with **2 workers** (rehearsed 2026-10-22: 101/101 done, your item done after ~85 s).
> With 4 workers the burst goes faster than 100/min; your own item, last in line, then hits the
> limit, uses up its 3 quick retries and shows "Couldn't summarize this one".

Between demos, `docker compose exec redis redis-cli FLUSHDB` clears everything (old items disappear
from the page). The page lists only what *this browser* submitted, not the 100 simulated users.
If Redis stops, restart the workers too (they exit when Redis goes away).
To let the audience use their own devices, add `--host 0.0.0.0` to the uvicorn command.

## Experiments

Measured on 2026-10-16 with model `gpt-5.6-terra` (about 1.5 s per call), the same as Project 1.

### Experiment 1 — Baseline (5 requests, 1 worker)
| accepted in (p95) | succeeded | lost | end-to-end p50 / p95 |
|---|---|---|---|
| 0.26 s | 5 | 0 | 5.5 s / 9.0 s |

**Observe:** the user gets an answer (a job id) in a fraction of a second. With only one worker,
jobs run one after another, so the last one is ready after about 9 s.

### Experiment 2 — Burst (100 requests, 1 worker)
| all accepted in | succeeded | timed out | LOST | end-to-end p50 / p95 | total |
|---|---|---|---|---|---|
| **0.74 s** | **100** | **0** | **0** | 85 s / 162 s | 171 s |

**Observe:** Project 1 lost 32 of these 100. Here every request was accepted in under a second,
the queue held the backlog, and the worker drained it at the LLM's pace. One worker is slow
(about 1.7 s per job, one at a time), but **nothing was lost**. Watch `queue_status.py` while it
runs: the "waiting" count is the backlog, now visible and measurable.

### Experiment 3 — Failures (20% of LLM calls fail, 20 requests)
Start the worker with chaos on: `$env:CHAOS_FAILURE_RATE="0.2"; .venv\Scripts\python worker.py --name w1`

| succeeded | retries in worker log | dead-lettered | LOST |
|---|---|---|---|
| **20** | 3 | 0 | **0** |

**Observe:** in Project 1 the same failure rate lost 4 of 20 requests. Here the worker logs
`attempt 1 failed (ChaosError...); retrying in 1s` and the job succeeds on the next try.
A job only reaches the dead-letter queue if all 3 attempts fail (0.2³ ≈ 1% of jobs).
Try `CHAOS_FAILURE_RATE=0.7` to see the DLQ fill up, then inspect it with `queue_status.py`.
Afterwards: `Remove-Item Env:CHAOS_FAILURE_RATE` in the worker's terminal, then restart the worker.

### Experiment 4 — Crash recovery (kill a worker mid-job)
For the demo, shorten the takeover time (the worker refuses values that are unsafe):
```powershell
$env:LLM_TIMEOUT_S="5"; $env:RECLAIM_IDLE_MS="20000"
```
Start `w1`, run `loadtest.py --requests 10`, kill `w1` (Ctrl+C) while `queue_status.py` shows it
holding a job, then start `w2` in a terminal where you have run the **same two `$env:` lines**
(without them, w2 uses the 120 s default and the takeover just takes longer). Afterwards:
`Remove-Item Env:LLM_TIMEOUT_S, Env:RECLAIM_IDLE_MS`.

Measured: w1 was killed holding job `cb802154`. w2 logged
`reclaimed cb802154 from a dead worker` → `done attempts=2`. **10/10 succeeded, 0 lost.**

**Why:** the event stays "pending" in the consumer group until a worker acks it. A dead worker
never acks, so after `RECLAIM_IDLE_MS` another worker claims it (`XAUTOCLAIM`).

### Experiment 5 — Scale out (100 requests, 4 workers)
Start w1–w4 in four terminals, then `loadtest.py --requests 100`.

| workers | succeeded | LOST | total time | jobs per worker |
|---|---|---|---|---|
| 1 | 100 | 0 | 171 s | 100 |
| 4 | 100 | 0 | **51 s** | 25 / 25 / 25 / 25 |

**Observe:** about 3.4× faster with no change to the API or the code. The consumer group split the
work evenly. Accepting jobs got a little slower (p50 1.4 s) because the API and four workers
share one laptop; on separate machines that wouldn't happen.

## An honest note: event-driven is not "faster per request"

With 4 workers, Project 2's end-to-end latency (p50 27 s) is in the same range as Project 1's
successful requests (p50 15 s), because the LLM's capacity didn't change. What changed:

- **Nothing is lost.** Overload becomes a *backlog*, not *errors*.
- **The user gets a fast acknowledgement** and can be notified later.
- **Failures are retried or parked**, never silently dropped.
- **Capacity is a knob.** Add workers when the queue grows; the queue length tells you when.

Use synchronous calls when the user must have the answer right now and load is predictable
(for example, a chat reply, usually streamed). Use event-driven design for heavy, bursty,
failure-prone AI work: ingestion, batch summarization, agents, evaluations.
