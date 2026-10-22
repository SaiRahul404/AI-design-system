# Project 1 — The Synchronous Bottleneck

An AI summarizer built the "obvious" way: the API calls the LLM and **waits** for the answer before replying.

```
client ──POST /summarize──▶ API thread ──▶ LLM (1.5 s) ──▶ reply
                            (blocked the whole time)
```

The server has a small pool of worker threads (`SYNC_MAX_CONCURRENCY=4`, like a modest real server).
Each request holds a thread for the whole LLM call. When all 4 are busy, new requests wait in a
hidden line inside the server. Nothing is retried, and nothing is recorded.

## Files

| File | What it does |
|---|---|
| `app.py` | The synchronous API (`POST /summarize`) |
| `llm.py` | Calls the LLM through LiteLLM; has the chaos switch. **Identical in Project 2.** |
| `loadtest.py` | Fires N requests at once and prints the scoreboard |
| `scoreboard.py`, `samples.py` | Scoreboard math and sample texts. **Identical in Project 2.** |
| `check_llm.py` | Makes 3 real calls and shows their latency |

## Setup (once)

```powershell
cd D:\AI-design-system\Event-Driven-AI-Design-System\project1-sync-bottleneck
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # then fill LITELLM_BASE_URL, LITELLM_API_KEY, LITELLM_MODEL
.venv\Scripts\python check_llm.py
.venv\Scripts\python -m pytest
```

## Run

Terminal 1, the server:
```powershell
.venv\Scripts\uvicorn app:app --port 8201
```
Terminal 2, the load test:
```powershell
.venv\Scripts\python loadtest.py --requests 20
```

(Port 8201 because 8001/8002 are used by other Docker containers on this machine.)

## Demo UI (for presenting)

Start the server as above and open **http://localhost:8201/**. It is a plain summarizer page, the
way a user sees the product. Presenter script:

1. Paste a text and click **Summarize**. It answers in about 2 s. At low load, synchronous is fine.
2. Click **Simulate 100 other users** (bottom-right). A grid of 100 dots appears, one per other
   user: grey = still waiting, green = got a summary, red = error (request lost), with a live tally.
   Now summarize your own text and let the room
   watch the "You've been waiting N s" counter climb (20–40 s, depending on the LLM's speed that
   day), with the button locked and a "please don't close this page" warning. Your request is
   standing in line for one of 4 threads. One click is 100 real LLM calls, and this machine's
   LiteLLM proxy allows 100 per minute, so wait a minute before the next burst (here or in
   Project 2). A few of the 100 may come back as errors because of that limit: that's the
   "lost work" problem, happening for real.
3. Optional, failures: stop the server, start it again with `$env:CHAOS_FAILURE_RATE="0.2"` set in
   that terminal, and summarize a few texts. Some come back as "Something went wrong" and the text
   is gone. Afterwards: `Remove-Item Env:CHAOS_FAILURE_RATE` and restart the server.

To let the audience open it on their own devices, add `--host 0.0.0.0` to the uvicorn command and
share `http://<your-ip>:8201/`. Then show the same steps on Project 2 (port 8202).

## Experiments

Measured on 2026-10-16 with model `gpt-5.6-terra`. One LLM call takes about **1.5 s**.

### Experiment 1 — Baseline (5 requests)
`loadtest.py --requests 5`

| succeeded | lost | p50 | p95 |
|---|---|---|---|
| 5 | 0 | 3.2 s | 5.3 s |

**Observe:** everything works. At low load, synchronous is simple and fine.

### Experiment 2 — Burst (50, then 100 requests at once)
`loadtest.py --requests 50`, then `--requests 100`

| requests | succeeded | timed out (LOST) | p50 | p95 |
|---|---|---|---|---|
| 50 | 50 | 0 | 11.9 s | 21.3 s |
| 100 | 68 | **32** | 15.4 s | 28.7 s |

**Observe:** the LLM is still 1.5 s per call, but users wait 15–29 s, because they are standing in
line for one of 4 threads. At 100 requests, the line is longer than the client's 30 s patience,
so **a third of the users get nothing**.

**Why:** in a synchronous design, *how many requests you can handle at once* equals
*how many threads you have*. A slow dependency (the LLM) holds threads hostage. The line is
invisible: you can't see it, prioritize it, or survive a restart with it. The server also keeps
working on requests whose clients already gave up, so it still pays for those LLM calls.

### Experiment 3 — Failures (20% of LLM calls fail)
Restart the server with chaos on:
```powershell
$env:CHAOS_FAILURE_RATE="0.2"; .venv\Scripts\uvicorn app:app --port 8201
```
`loadtest.py --requests 20`

| succeeded | failed (LOST) |
|---|---|
| 16 | **4** |

Afterwards, turn chaos off again in that terminal, because `$env:` settings stay set until you close it:
`Remove-Item Env:CHAOS_FAILURE_RATE`

**Observe:** every LLM hiccup becomes a user-facing error. No retry, no record that the work was
ever asked for. The user has to notice and try again.

## What Project 2 changes

Project 2 replies **immediately** ("accepted, here's your job id") and puts the work on a queue.
Workers pull from the queue at their own pace, retry failures, and park hopeless jobs in a
dead-letter queue. Run the same experiments there and compare the scoreboards.
