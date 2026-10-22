# Event-Driven AI Design System — Learn by Building

The same AI text summarizer, built twice, to *see* why event-driven architecture matters for AI platforms.

| | Project | Idea |
|---|---|---|
| 1 | [project1-sync-bottleneck](project1-sync-bottleneck/README.md) | API calls the LLM and waits. Simple, and it breaks under load. |
| 2 | [project2-event-driven](project2-event-driven/README.md) | API queues the job and replies at once; workers do the LLM work. |
| 3 | [project3-rag-ingestion](project3-rag-ingestion/README.md) | A whole AI pipeline as a chain of events: RAG document ingestion (extract → embed → index), plus fan-out and replay. |

The two projects are fully independent (each has its own venv, `.env`, tests, and load test).
`llm.py`, `samples.py` and `scoreboard.py` are identical in both, so **the architecture is the only difference**.

## Do them in this order

1. **Project 1:** run Experiments 1–3. Watch latency climb, then requests time out and get lost.
2. **Project 2:** run the same experiments, then 4 (kill a worker) and 5 (add workers).
3. Compare the scoreboards below.

## Side-by-side results (measured 2026-10-16, model `gpt-5.6-terra`, about 1.5 s per LLM call)

| Scenario | Project 1 — Synchronous (4 threads) | Project 2 — Event-driven |
|---|---|---|
| 100 requests at once | 68 ok, **32 timed out and lost**; users waited up to 29 s for anything | **100/100 accepted in 0.74 s**, 0 lost (1 worker: drained in 171 s; 4 workers: 51 s) |
| 20 requests, 20% LLM failures | 16 ok, **4 lost** (error returned to user) | **20/20 ok**; failures retried automatically |
| A worker crashes mid-job | Request lost (no record it existed) | Job **reclaimed** by another worker, 10/10 ok |
| Need more capacity | Bigger server, still capped by threads | Start another `worker.py`; work splits evenly |

## The one-sentence lesson

> **Synchronous design ties the user's request to the slow, flaky LLM call. Event-driven design
> separates them with a durable queue, so overload becomes a visible backlog instead of errors,
> failures become retries instead of lost work, and capacity becomes "add a worker".**

## Demo UI (for teaching a group)

Each project has its own summarizer page. Both look identical, so the audience sees that the
architecture is the only difference.

| | Page | Presenter script |
|---|---|---|
| 1 | http://localhost:8201/ | [Project 1 → Demo UI](project1-sync-bottleneck/README.md#demo-ui-for-presenting) |
| 2 | http://localhost:8202/ | [Project 2 → Demo UI](project2-event-driven/README.md#demo-ui-for-presenting) |
| 3 | http://localhost:8203/ | [Project 3 → Demo UI](project3-rag-ingestion/README.md#demo-ui-for-presenting) |

Show Project 1 first, then Project 2, with the same steps: summarize one text, click
**Simulate 100 other users**, summarize your own. On Project 1 you sit on a locked spinner; on
Project 2 you get "Got it!" instantly and your summary arrives later. Wait a minute between the two
bursts (the LLM proxy allows 100 requests per minute) and run Project 2 with 2 workers.
Project 3 has its own page (a small knowledge base) and script; show it after the other two.

## Project 3: event-driven at its best

Projects 1 and 2 are about one slow AI step. [Project 3](project3-rag-ingestion/README.md) is a
standalone, fully event-driven pipeline (no synchronous twin): uploaded documents flow through
extract → embed → index, each stage reacting to the previous stage's event. Measured: 21 documents
accepted in under 2 s; the backlog builds **only** at the embedding stage; a second embed worker cut
embedding from 35 s to 21 s with nothing else changed; a broken file is dead-lettered while the
other 20 finish; a summary add-on started *after* ingestion replays every past event and catches up.
Questions are answered synchronously while ingestion is still running.

## Ports used on this machine
Project 1 API `8201`, Project 2 API `8202`, Project 2 Redis `6380`, Project 3 API `8203`,
Project 3 Redis `6382` (8001/8002/6379 are already used by other containers/services here).

## Where to go next
- Swap Redis Streams for **Kafka** (`docker compose` + `confluent-kafka`): same ideas (topics, consumer groups, offsets, replay) at bigger scale.
- Add a **notifier** (WebSocket or webhook) so clients are pushed the result instead of polling.
- Add a second consumer group (for example, "moderation") on the same stream. Fan-out with zero changes to the API (Project 3 does this with its summary add-on).
- Add **OpenTelemetry tracing** across API → queue → worker.
- Look at **Temporal** for multi-step AI workflows and agents (durable execution).
