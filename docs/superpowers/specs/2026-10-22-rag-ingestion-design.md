# Project 3: Event-Driven RAG Ingestion (Design)

Date: 2026-10-22
Folder: `Event-Driven-AI-Design-System/project3-rag-ingestion` (port 8203, Redis 6382)

## Intent and why

The user teaches groups about event-driven architecture (EDA) for AI. Projects 1 and 2 showed the
core contrast on an AI summarizer: blocking on the LLM breaks under load, while a queue and workers
absorb bursts, retry failures and scale by adding workers. All of that work, though, was **one step**.

Project 3 shows **event-driven at its best**: a multi-stage AI pipeline where each step reacts to the
previous step's event and nothing calls anything directly. The use case is **RAG ingestion**: users
upload documents, which are read, split into chunks, embedded and indexed so that questions can be
answered from them. The audience should leave thinking "this pattern isn't just for one slow call;
it's how you build whole AI pipelines."

The user's words: the primary goal is to demonstrate event-driven at its best, and it must be **a
good mix of demonstrating EDA and not being too complicated.**

## What the audience should see (the demo moments)

1. **Instant upload.** 20 documents are dropped in at once; all are accepted in well under a second.
   Each document then visibly moves through its stages on its own.
2. **A stage-specific backlog, and stage-specific scaling.** Reading and indexing are instant;
   embedding (the AI step) is slow, so documents pile up *only* at embedding. Starting one more
   embedding worker drains *that* stage faster. Nothing else is restarted or changed.
3. **The app is usable while ingestion runs.** An "Ask a question" box answers from whatever is
   already searchable. A question that can't be answered yet ("I don't have that in the documents
   yet") becomes answerable a few seconds later as its document finishes.
4. **One bad file doesn't block the rest.** A broken upload fails at the reading step and is parked
   in the dead-letter queue with its error; the other documents carry on.
5. **Fan-out and replay.** A brand-new consumer (a "one-line document summary" add-on) is started
   *after* everything was ingested. It reacts to the same past events, catches up on all existing
   documents and adds summaries to the page, without any change to the pipeline.

## Goals

- One self-contained project, fully event-driven, in the same style as Project 2 (readable Python,
  concepts visible in the code, a README with guided experiments and measured results).
- A three-stage pipeline chained by events, plus one fan-out consumer (below).
- Every stage reuses the reliability mechanics from Project 2: consumer groups, ack, retry with
  backoff, dead-letter queue, idempotency, crash recovery (reclaim).
- A product-style page: upload documents, see each document's progress, ask questions.
- Terminal tooling to show the internals for anyone who asks: per-stage queue status.

## Non-goals

- **No synchronous "bad" version** of this project. The user agreed: Projects 1 and 2 already made
  the contrast; Project 3 is purely the event-driven pipeline.
- No PDF/Word parsing. Plain `.txt` and `.md` uploads only.
- No vector database, Kafka, Kubernetes, cloud deployment, auth or multi-user separation.
- No WebSockets/push; the page polls.
- No answer-quality work (re-ranking, hybrid search, evaluation). Retrieval only has to be good
  enough for the sample documents.

## Anti-goals (a failure even if it works)

- Too complicated for the room to follow: more than three pipeline stages, or concepts that need
  their own explanation (sagas, orchestration engines, schemas registries).
- Frameworks that hide the mechanics: LangChain, LlamaIndex, Celery or similar.
- Stages calling each other directly (that would defeat the point).
- The page looking like an ops dashboard. Internals (workers, stream lengths, pending counts) stay
  in the terminals, as decided for the summarizer UI.
- Leaking API keys into chat, git or logs. Spending meaningful money: defaults stay small.

## Constraints

- Windows 11, Python 3.11, Docker. Same conventions as Projects 1 and 2: its own venv,
  `requirements.txt`, `.env` (git-ignored) and `.env.example`, `docker-compose.yml`, `README.md`,
  `pytest` tests using `fakeredis`. No code shared with other project folders (duplicate on purpose).
- Ports: API **8203**, Redis **6382** on the host (8201/8202/6380 are Projects 1 and 2; 6381 is the
  caching project; 6379, 8001, 8002 are taken by other things on this machine).
- **Chat answers** go through the user's LiteLLM proxy (chat models only; it rejects
  `temperature=0`; about 100 requests per minute).
- **Embeddings** go directly to OpenAI with `OPENAI_API_KEY` and `text-embedding-3-small`, because
  the LiteLLM proxy has no embedding model. Reuse the caching project's approach: one client per
  process, `max_retries=0` (our worker does the retrying), optional `OPENAI_FORCE_IPV4` because IPv6
  to OpenAI stalls on this network.
- Windows gotchas: always read/write files with `encoding="utf-8"`; use `time.perf_counter()` for
  short timings.

## Decided design

### The pipeline (Claude's call, agreed in principle by the user)

```
POST /documents ──▶ save file ──▶ [doc-uploaded] ──▶ EXTRACT ──▶ [doc-extracted] ──▶ EMBED ──▶ [doc-embedded] ──▶ INDEX ──▶ searchable
   ◀── 202 {doc_id}                                    │                  │
                                                       │                  └──▶ (fan-out) SUMMARY add-on ──▶ one-line summary
                                                       └── fails ──▶ [ingest-dlq]   (any stage can dead-letter)
```

- **Extract:** read the uploaded file, decode as UTF-8, normalise whitespace. Empty, binary or
  undecodable files fail here permanently (non-retryable → dead-letter immediately).
- **Embed:** split the text into chunks and embed each chunk. This is the slow, AI-heavy step and
  the natural bottleneck.
- **Index:** write the chunk vectors into the searchable index and mark the document searchable.
  This is the single moment a document becomes answerable.
- Each stage is a consumer group on its input stream. It publishes the next event only after its own
  work is saved, then acks its input. No stage knows which stage comes next beyond the stream name
  it publishes to.

### Events carry references, not content (Claude's call)
Events hold only `doc_id` (and the stage's output location if needed). The file lives on disk in the
project's `data/uploads/` folder; extracted text, chunks and vectors live in Redis. This is the
"claim check" idea: events stay small, the data stays where it is. The README explains it in one
paragraph.

### Workers (Claude's call)
- One `worker.py` with `--stage extract|embed|index|summary --name <id>`. Shared plumbing (read from
  the group, retry with backoff, dead-letter, ack, idempotency check, reclaim from dead workers) is
  written once; each stage is one small function. The terminal log of each worker shows the
  document title and what it did.
- Retry/backoff, `MAX_ATTEMPTS`, `RECLAIM_IDLE_MS` and the "non-retryable errors go straight to the
  DLQ" rule behave as in Project 2. One dead-letter stream for all stages; each entry records the
  stage and the error.
- Idempotency per stage: if a document has already passed this stage, skip it. Re-running embed for
  a document must not duplicate its chunks in the index.

### Document status (what the page shows)
Each document has a status that moves through: *Uploaded* → *Reading* → *Embedding* → *Indexing* →
*Ready to search*, or *Couldn't process this file* (with a short reason) when dead-lettered.
*Took a second try…* shows when a stage needed a retry. Statuses are friendly words, not internal
names.

### Questions (POST /ask)
- `POST /ask {question}` is deliberately **synchronous**: embed the question, find the most similar
  chunks among searchable documents only (plain cosine similarity over vectors loaded from Redis,
  top 4), ask the chat model to answer only from those chunks, return `{answer, sources}` with the
  document titles used. If nothing relevant is searchable yet, answer "I don't have that in the
  documents yet."
- This is a teaching point linked to the talk: a person is watching the screen for a quick answer,
  so calling directly is right here. Ingestion is heavy and bursty, so it is event-driven.

### Fan-out add-on: one-line summaries (Claude's call)
- A separate consumer group, `summary`, on the `doc-extracted` stream. It asks the chat model for a
  one-line summary of each document and stores it; the page shows it under the document's title.
- The group is created **reading from the beginning of the stream**, so when it is started late it
  catches up on every past document. This demonstrates fan-out (a new reaction with zero changes to
  the pipeline) and replay (events are kept, so a new consumer can process history).
- It is optional to run; the pipeline and questions work without it.

### Sample documents and demo controls
- A bundled set of about 20 short, made-up documents with clearly distinct topics (for example
  sections of a fictional company handbook: refunds, travel, security, onboarding…), each 1–3
  screens of text, plus **one deliberately broken file** for the dead-letter moment.
- A short list of demo questions, each answerable from exactly one document.
- On the page, a small presenter control "Upload sample documents" sends the whole sample set at
  once (server side, so the browser's connection limit doesn't distort it). Users can also drag in
  their own `.txt`/`.md` files.

### Making the backlog visible (Claude's call)
Embedding several chunks per document should already make the embed stage the bottleneck. If real
timings are too fast to see on stage, an `EMBED_EXTRA_DELAY_MS` setting (default 0) adds a delay per
chunk in the embed stage only. Chaos settings for failures (`CHAOS_FAILURE_RATE`) apply to the embed
step, like Project 2's LLM chaos.

### Terminal tools
- `queue_status.py`: per stage, how many events are waiting, being worked on (pending), and how many
  are in the dead-letter queue; plus counts of documents by status.
- `ingest.py --docs N` (default: the sample set): uploads N documents at once via the API and prints
  a small scoreboard: all accepted in X s, time until each stage finished, documents searchable,
  documents dead-lettered.

### Guided experiments (README, each with what to run and what to observe, with measured results)
1. **One document:** it moves through all stages in a few seconds; ask a question about it.
2. **20 at once, 1 worker per stage:** all accepted instantly; backlog builds only at embedding;
   ask questions while it drains.
3. **Scale one stage:** start a second embed worker mid-run; the embedding backlog drains faster;
   nothing else changed.
4. **Bad file:** the broken file is dead-lettered at the reading step; all others finish.
5. **Embedding failures:** with `CHAOS_FAILURE_RATE=0.2` on the embed worker, documents show
   *Took a second try…* and still finish.
6. **Crash recovery:** kill the embed worker mid-document; another embed worker takes it over.
7. **Fan-out and replay:** after everything is searchable, start the summary add-on; it catches up
   on all documents.

### Build order
Scaffold, Redis and `.env` check → upload API + extract stage → embed stage → index stage + `/ask` →
reliability (retries, DLQ, reclaim, idempotency) → page → summary add-on → sample docs, scripts,
README with measured experiments. Each step ends with something runnable.

## Settled by Claude after review

- **Chaos and retries apply per chunk** in the embed stage, not per document, so a 20% failure rate
  produces *Took a second try…* rather than dead-lettered documents.
- **Waiting is shown separately from working:** a document waiting for a stage shows *In line for
  embedding* (and so on), distinct from *Embedding*. This makes the embed backlog visible on the page
  in product words, without showing internals.
- **Summary add-on failures never mark the document as failed.** The document stays *Ready to
  search*; the summary is simply missing (and its event goes to the DLQ with stage `summary`).
- **"I don't have that yet"** is decided by a similarity cutoff on the best chunk, so the model isn't
  asked to answer from unrelated text. The cutoff is tuned against the sample questions.
- **Crash-recovery experiment** lowers `RECLAIM_IDLE_MS` (and the embed timeout) through environment
  overrides, exactly as Project 2's Experiment 4 does.
- **Reset between rehearsals:** `FLUSHDB` plus clearing `data/uploads/`, documented together in the
  README (a small reset script is fine).

## Left to the builder

- Exact file names beyond those above, Redis key and stream names, log format.
- Chunk size and overlap (aim for a few chunks per sample document), whether to embed chunks one per
  call or in small batches (one per call makes the bottleneck easier to see), prompt wording.
- Page styling: clean, readable on a projector, consistent in look with the summarizer pages.
- Polling interval, the exact scoreboard layout, sample document content.
- Tests: unit tests for each stage function and the shared worker plumbing (with `fakeredis` and fake
  embedding/LLM functions), and API tests for upload, status and ask. The page is checked manually.
