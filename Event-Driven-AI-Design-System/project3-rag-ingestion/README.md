# Project 3 — Event-Driven RAG Ingestion

Projects 1 and 2 showed event-driven design on **one** slow AI step. Real AI systems are pipelines.
This project ingests documents for RAG (retrieval-augmented generation) as a **chain of events**:
every stage reacts to the previous stage's event, does its job and announces it. No stage ever
calls another one.

```
POST /documents ─▶ save file ─▶ [doc-uploaded] ─▶ EXTRACT ─▶ [doc-extracted] ─▶ EMBED ─▶ [doc-embedded] ─▶ INDEX ─▶ ready to search
   ◀── 202 {doc_id} (ms)                             │                │
                                                     │                └─▶ SUMMARY add-on (fan-out: a 2nd consumer group, same events)
                                                     └─ unreadable file ─▶ [ingest-dlq]   (any stage can dead-letter, with stage + error)

POST /ask ─▶ embed question ─▶ most similar SEARCHABLE chunks ─▶ chat model answers from them   (synchronous, on purpose)
```

- **Extract** reads the file and checks it is text (instant).
- **Embed** splits the text into chunks and turns each chunk into a vector with an AI model. This is
  the slow step, so it's where documents pile up.
- **Index** makes the chunks searchable (instant). That is the moment a document can answer questions.
- **Summary** is an optional add-on: a one-line summary per document, made by the chat model.

## The concepts, and where they live in the code

| Concept | What it solves | Code |
|---|---|---|
| **Chained events** | Each step only knows its input and output streams; steps can change or scale independently | `pipeline.py` `STAGES` |
| **Accept now, work later (202)** | Uploading 21 files takes under a second; nobody waits for AI work | `api.py` `upload_document`, `store.py` `create_document` |
| **Claim check** | Events carry only a `doc_id`; the file, text and vectors live in storage | `store.py` (module docstring) |
| **Consumer group per stage** | Each event goes to exactly one worker *of that stage*; add workers to the slow stage only | `pipeline.py` `read_next` |
| **Fan-out** | Two groups (`embed`, `summary`) on `doc-extracted` both get every event | `store.py` `GROUPS` |
| **Replay** | Groups start at the beginning of the stream, so a consumer started late processes history | `store.py` `ensure_groups` (`id="0"`) |
| **Retry with backoff, per chunk** | One failed embedding call is retried without redoing the whole document | `stages.py` `make_embed`, `pipeline.py` `with_retries` |
| **Permanent errors** | An unreadable file is dead-lettered at once; no pointless retries | `pipeline.py` `PermanentError`, `stages.py` `extract` |
| **Dead-letter queue** | Failures are parked with their stage and error; the other documents carry on | `pipeline.py` `process_event`, `store.py` `dead_letter` |
| **Idempotency** | A redelivered event is skipped (`done_<stage>` flag); re-embedding overwrites, never duplicates | `pipeline.py` `process_event`, `stages.py` `make_embed` |
| **Publish + mark done in one transaction, then ack** | The next event and "this stage is done" are written together (MULTI/EXEC): a crash never duplicates or loses the next event, and the next stage can't see it before this stage's status is saved | `store.py` `finish_stage`, `worker.py` |
| **Heartbeat** | A worker busy on a long document says "still alive" after each chunk, so it isn't taken over | `pipeline.py` `make_context` (`XCLAIM … JUSTID`) |
| **Crash recovery** | An event held by a dead worker is taken over by another worker of the same stage | `pipeline.py` `reclaim_one` (`XAUTOCLAIM`) |
| **Synchronous where it fits** | Someone is watching the screen for an answer, so `/ask` calls the models directly | `search.py` `ask` |

## Setup (once)

```powershell
cd D:\AI-design-system\Event-Driven-AI-Design-System\project3-rag-ingestion
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # fill LITELLM_* (chat) and OPENAI_API_KEY (embeddings)
docker compose up -d        # Redis on localhost:6382 (Docker Desktop must be running)
.venv\Scripts\python check_setup.py
.venv\Scripts\python -m pytest
```

The LiteLLM proxy has no embedding model, so embeddings go straight to OpenAI
(`text-embedding-3-small`, about $0.02 per million tokens: ingesting all samples costs a fraction of a cent).
If the first embedding call takes 10+ seconds, set `OPENAI_FORCE_IPV4=true` in `.env`.

## Run (one process per terminal, so you can watch each one)

```powershell
# Terminal 1: the API  ->  http://localhost:8203/
.venv\Scripts\uvicorn api:app --port 8203
# Terminals 2-4: one worker per stage
.venv\Scripts\python worker.py --stage extract
.venv\Scripts\python worker.py --stage embed
.venv\Scripts\python worker.py --stage index
# Optional, any time (even much later): the fan-out add-on
.venv\Scripts\python worker.py --stage summary
# Look inside the pipeline (waiting / in progress per stage, dead-letter queue)
.venv\Scripts\python queue_status.py --watch
# Upload the samples from the command line and get a scoreboard
.venv\Scripts\python ingest.py
```

Reset between rehearsals (empties this project's Redis and deletes uploaded files; running workers
recreate their consumer groups on their own):

```powershell
.venv\Scripts\python reset.py
```

## Demo UI (for presenting)

Open **http://localhost:8203/**: a small "Brightleaf Knowledge Base" (a made-up company handbook).
It shows product words only; the internals stay in the terminals.

Before the audience arrives: `reset.py`, then start the API and the extract and index workers, plus the
embed worker **with a small delay** so the backlog is easy to see:

```powershell
$env:EMBED_EXTRA_DELAY_MS="500"; .venv\Scripts\python worker.py --stage embed --name embed1
```

Presenter script (questions and answers are in [demo_questions.md](demo_questions.md)):

1. Click **Upload sample documents** (bottom right). "Got it! We're adding 21 documents." appears at
   once and all 21 are listed. Reading takes a blink; almost everything now says **In line for
   embedding**, and they turn **Ready to search** one by one. *"The upload didn't wait for the AI.
   And look where the line is: only at embedding, the AI step."* (`queue_status.py --watch` shows the
   same thing: `embed` waiting 19, every other stage 0.)
2. While it runs, ask **"How many weeks of leave does the secondary caregiver get?"** If *Parental
   leave* isn't ready yet, the answer is "I don't have that in the documents yet." Ask again once it
   is: the answer appears, with "From: Parental leave". *"The app is useful while ingestion is still
   running."*
3. Start a second embed worker (same delay): `$env:EMBED_EXTRA_DELAY_MS="500"; .venv\Scripts\python worker.py --stage embed --name embed2`.
   The line clears faster. *"We scaled only the slow stage. Nothing else was touched."*
4. Scroll to **Broken scan**: "Couldn't process this file — This file isn't readable text."
   *"It was parked in the dead-letter queue at the reading step. The other 20 never noticed."*
5. When everything is ready, start the add-on: `.venv\Scripts\python worker.py --stage summary`.
   One-line summaries appear under every title within about a minute. *"A brand-new consumer,
   started after the fact, caught up on every past event. No change to the pipeline."*

**Rate limit:** questions and summaries use the LiteLLM proxy (100 requests per minute on this
machine). The 20 summaries take about 50 s one at a time, plus a few questions: well under the limit.

## Experiments

Measured on 2026-10-22 with chat model `gpt-5.6-terra` and `text-embedding-3-small`. Each sample
document is two chunks; one embedding call takes about 0.3 s. `reset.py` before each run.

### Experiment 1 — One document
`ingest.py --docs 1`, then ask "What is the gift limit from suppliers?"

| accepted in | extract done | embed done | index done |
|---|---|---|---|
| 0.8 s | 1.6 s | 2.7 s | 2.7 s |

Answer: "The gift limit from suppliers is below 75 euros." From: *Code of conduct*.

### Experiment 2 — 21 documents at once, one worker per stage
Embed worker started with `EMBED_EXTRA_DELAY_MS=500`. `ingest.py` (20 handbook files + the broken one).

| accepted in | extract done | embed done | ready to search | dead-lettered |
|---|---|---|---|---|
| 1.6 s | 2.2 s | **35.0 s** | 20 | 1 |

`queue_status.py` 4 seconds in:

```
stage      waiting  in progress
extract          0            0
embed           19            1
summary         20            0
index            0            0
```

**Observe:** the backlog is *only* at embedding. Reading and indexing keep up instantly. (The
`summary` add-on isn't running, so its 20 events simply wait; see Experiment 7.) Asked at 4 s,
"How many weeks of leave does the secondary caregiver get?" got "I don't have that in the documents
yet."; asked again after ingestion: "The secondary caregiver receives 10 weeks of fully paid
parental leave."

Without the delay, embedding all 20 documents takes about 12 s with one worker, which is too quick to
point at on stage. That's the only reason for `EMBED_EXTRA_DELAY_MS`.

### Experiment 3 — Scale only the slow stage
As Experiment 2, but a second embed worker (`--name embed2`, same delay) is started 5 s into the run.

| embed workers | embed done | documents per worker |
|---|---|---|
| 1 | 35.0 s | 20 |
| 1, then 2 from 5 s | **21.4 s** | 12 / 8 |

**Observe:** no change to the API, the other stages or the page. The `embed` consumer group split
the remaining work between both workers.

### Experiment 4 — A bad file
Included in Experiment 2: `broken-scan.txt` (not valid UTF-8) failed at the **extract** stage with
"This file isn't readable text.", went straight to `ingest-dlq` (no retries: a permanent error), and
the other 20 documents all finished.

### Experiment 5 — Embedding failures
Embed worker with `$env:CHAOS_FAILURE_RATE="0.2"`, `ingest.py --docs 20`.

| retries in the worker log | documents that needed a retry | ready to search | dead-lettered |
|---|---|---|---|
| 11 | 9 | **20 / 20** | 0 |

Log line: `embed 1c0ac06a attempt 1 failed (ChaosError: chaos: simulated embedding failure); retrying in 1s`.
Retries happen **per chunk**, so a hiccup on chunk 2 doesn't redo chunk 1. On the page those
documents briefly show *Took a second try…*.
Afterwards: `Remove-Item Env:CHAOS_FAILURE_RATE` and restart the worker.

### Experiment 6 — Crash recovery
In both embed terminals:

```powershell
$env:EMBED_TIMEOUT_S="5"; $env:RECLAIM_IDLE_MS="30000"; $env:EMBED_EXTRA_DELAY_MS="1500"
```

Start `embed1`, run `ingest.py --docs 3`, kill `embed1` (close its window, or Ctrl+C) while a document
shows *Embedding*, then start `embed2`. (The worker refuses a `RECLAIM_IDLE_MS` lower than the
longest a healthy worker can spend on one call: here (5 + 1.5) × 3 tries + backoff = 22.5 s.)

Measured: `embed1` was killed halfway through *Customer support hours*. About 30 s later `embed2`
logged `reclaimed fb2c45e9 from a dead worker` → `Customer support hours -> done`. **3/3 ready to
search, 0 lost.** Afterwards: `Remove-Item Env:EMBED_TIMEOUT_S, Env:RECLAIM_IDLE_MS, Env:EMBED_EXTRA_DELAY_MS`.

### Experiment 7 — Fan-out and replay
After `ingest.py --docs 20` finished (20 ready to search, `summary` group: 20 waiting), start
`worker.py --stage summary`.

| documents summarized | time |
|---|---|
| 20 / 20 | 50.4 s |

Example: *Public holidays* — "Brightleaf offers eleven public holidays, two floating days, and paid
year-end closure with January time off for on-call staff."

**Observe:** the add-on was started after everything was ingested and still processed every past
document, because events stay in the stream and its consumer group started from the beginning.
The extract, embed and index stages were not changed or restarted. A failing summary never marks a
document as failed; it's simply missing.

### Tuning the "I don't know yet" cutoff
All 20 questions in [demo_questions.md](demo_questions.md) were asked against the 20 ingested
documents. Each was answered correctly and cited only the right document. The best-matching chunk
scored between **0.36 and 0.66**; the unanswerable question ("What is the CEO's favourite colour?")
scored 0.34. So `MIN_SIMILARITY=0.3` keeps every real question, and below-cutoff questions never
reach the chat model. For close calls above the cutoff, the model is told to answer only from the
passages and replies with the "not yet" sentence itself (which the page shows without sources).
The model also reports which passages it used, and only those documents are shown under "From:".

One lesson from tuning: a question that uses the same words as another document ("train" vs
*Training budget*) can retrieve the wrong document when the right fact sits in a chunk that mixes
several topics. Pick demo questions about facts unique to one document.

## An honest note

Event-driven ingestion doesn't make embedding faster: 40 chunks still take 40 embedding calls. What
it changes is that the upload is instant, the backlog is visible and lives in exactly one place,
that place can be scaled on its own, failures are retried or parked without stopping anything else,
and new consumers can be added (even after the fact) without touching what already works.
Questions stay synchronous because a person is waiting for that answer right now.
