# Caching AI Design System — Learn by Building

The same customer-support Q&A bot, built twice, to *see* what caching does for an AI system,
and where it goes wrong.

| | Project | Idea |
|---|---|---|
| 1 | [project1-no-cache](project1-no-cache/README.md) | Every question goes to the LLM. Always fresh, always full price. |
| 2 | [project2-layered-cache](project2-layered-cache/README.md) | Exact cache → semantic cache → LLM, with TTL and tag-based invalidation. |

The two projects are fully independent (each has its own venv, `.env`, tests, and load test).
`llm.py`, `kb.json`, `questions.json`, `workload.py`, `scoreboard.py` and `stale_demo.py` are
**identical** in both, and both replay the same 60 questions, so **the cache is the only difference**.

## Do them in this order
1. **Project 1:** run the load test and the stale demo. This is the baseline.
2. **Project 2:** Experiments 2–7 (exact only, + semantic, threshold sweep, stale vs invalidation, TTL, stampede).
3. Compare with the table below.

## Side-by-side results (measured 2026-10-18, 60 questions, `gpt-5.6-terra`)

| | No cache | Exact cache | Exact + semantic @0.70 |
|---|---|---|---|
| answered by the LLM | 60 | 34 | 31 |
| cache hit rate | 0% | **43%** | 48% |
| LLM prompt tokens | 32,048 | **18,164** (−43%) | 16,562 (−48%) |
| estimated cost* | $0.0676 | **$0.0374** | $0.0340 |
| latency of a cache hit | n/a | **0.006 s** | 0.3 s (semantic) |
| wrong answers | 0 | **0** | **2** ❌ |
| after a policy change | FRESH | STALE without invalidation, FRESH with it | same |

**Stampede (Experiment 7):** 20 users asking the same new question at once → **20 LLM calls** without
protection, **1** with it (10,660 → 533 prompt tokens, and faster for everyone).

\* At the example prices in `.env`. Set your own.

## What this teaches

- **Exact caching is the safe, big win.** Real traffic repeats itself: 43% of these questions were
  free and about 300× faster, with zero risk of a wrong answer.
- **Semantic caching is a trade-off, not a free upgrade.** It catches rephrased questions, but
  with a general-purpose embedding model, near-miss questions ("return policy" vs "refund policy")
  can score *higher* than true paraphrases. Lower thresholds buy hits with wrong answers. Measure
  before you trust it.
- **Every cache needs a freshness story.** A TTL limits how stale an answer can get; tag-based
  invalidation fixes it right away when the source fact changes.
- **A cache must never break the app.** If Redis or the embedding API is down, answer from the LLM anyway.
- **A cold cache under load needs single-flight.** Without a lock, a burst of identical new questions
  all miss at once and all pay the LLM.

> **One sentence:** cache the answers you're sure about, measure the ones you're guessing about,
> and always know how a cached answer gets refreshed.

## Ports used on this machine
Project 1 API `8301`, Project 2 API `8302`, Project 2 Redis `6381`.

## Where to go next
- **Expiry stampedes:** stale-while-revalidate or early random refresh for popular entries.
- **Vector index** (Redis vector search, pgvector) instead of brute-force similarity.
- **A safer semantic hit:** a cheap second check, such as an entity or keyword match or a small LLM
  "are these the same question?" call, before serving a semantic hit.
- **Provider prompt caching:** with a longer KB (1,024+ prompt tokens), watch "provider-cached tokens" grow.
- **Conversation memory** and context-window management (the next learning project).
