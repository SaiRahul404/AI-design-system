# No Cache vs Layered Caching — Design

## Intent and why

The user is learning AI system design patterns by building, one pattern at a time. They finished
event-driven architecture (`Event-Driven-AI-Design-System/`) and now want **caching**. (Conversation
memory and RAM optimization come later, as a separate project.)

As before, we build the same small AI app twice, so the user sees the effect in numbers:

1. **Project 1 — No Cache:** every question goes to the LLM. Repeated and rephrased questions cost full tokens and full latency every time.
2. **Project 2 — Layered Cache:** the same app with three cache layers. The same question mix costs far fewer LLM calls and tokens and is much faster, and the project also shows the *risks* of caching (wrong hits, stale answers).

Success for the user: they understand exact-match caching, semantic caching, TTL, and cache invalidation well
enough to explain and reuse them, because they watched each one change the scoreboard.

## Goals

- Show the cost and latency of *not* caching a workload where questions repeat.
- Implement and demonstrate three response-cache layers (below), each visible in the code and the scoreboard.
- Show caching's failure modes on purpose: a too-loose semantic threshold returning a **wrong** answer, and a **stale** answer after the underlying fact changes, plus how invalidation fixes it.
- Guided experiments with "run / observe / why", and READMEs with measured results (same style as the event-driven project).

## Non-goals

- Conversation memory / context-window management, and RAM optimization (later project).
- Provider-side prompt caching as something we build. We only *report* the provider's `cached_tokens` (verified: LiteLLM returns `prompt_tokens_details.cached_tokens`).
- Embedding caching, vector databases, Redis vector-search indexes (mentioned as next steps in the README).
- Cache-stampede protection (many identical misses at once). Mentioned as a next step; the load test avoids it by default (see below).
- UI, auth, production deployment.

## Anti-goals (failure even if it works)

- The cache **breaking the app**: if Redis or the embedding API fails, the request must still be answered by the LLM (and the failure counted), never return an error because of the cache.
- Caching **error responses** or empty answers.
- Wrong or stale answers that happen **silently**: wrong answers are counted on the scoreboard; staleness is measured by `stale_demo.py` (see experiment 5).
- Frameworks that hide the mechanics (e.g. GPTCache, LangChain caches). The user must see the key, the lookup, the similarity score, and the invalidation in plain code.
- An unfair comparison (different model, prompt, knowledge base, or question stream between the projects).
- Leaking keys; meaningful spend.

## Constraints

- Windows 11, Python 3.11, Docker Desktop. Git repo at `D:\AI-design-system` (current branch `feat/event-driven-projects`, not yet merged; this spec is committed wherever that ends up).
- Chat LLM: user's **LiteLLM** proxy, model `gpt-5.6-terra` (OpenAI-compatible). LiteLLM has **no embedding model** (verified: `/models` lists only `gpt-5.6-terra/sol/luna`; `/embeddings` returns 403 for all three).
- `gpt-5.6-terra` **rejects `temperature=0`** (verified: HTTP 400); only the default temperature is allowed. Answer wording therefore varies run to run.
- Embeddings: user's own **OpenAI API key**, model **`text-embedding-3-small`** (cheapest, user's choice over a local model).
- Ports in use on this machine: 8001/8002 (Kong container), 6379 (native Redis), 6380 (event-driven project's Redis). This project uses **API 8301 / 8302** and **Redis 6381**.
- Keys only in git-ignored `.env` files that the user fills in. Never printed or logged.

## Decided design

### Layout (two independent projects, same as before)

```
D:\AI-design-system\
  Caching-AI-Design-System\
    README.md                    # overview + side-by-side comparison
    project1-no-cache\           # own venv, requirements, .env(.example), README, tests, loadtest
    project2-layered-cache\      # same + docker-compose.yml (Redis on 6381)
```

No code shared between them. These files are **identical** in both (copied, checked with `cmp`): `llm.py`, `kb.json` (initial), `questions.json`, `scoreboard.py`, `stale_demo.py`.

### The app: customer-support Q&A bot (Claude's call)

- A small **knowledge base** (`kb.json`): about 8 topics for a fictional shop (refunds, cancellations, shipping, returns, payments, account, warranty, store hours), each a short paragraph of facts.
- `POST /ask {"question": str}` → `{"answer", "source": "llm"|"exact"|"semantic", "latency_s", "tokens": {...}, "similarity"?: float, "matched_question"?: str, "primary_topic": str, "topics": [str]}`.
- The LLM gets the whole KB in its system prompt (about 1–2k tokens, which makes the token cost realistic) and answers in short JSON: the answer, its **main topic** (`primary_topic`), and **every topic id it used** (`topics`).
  - `topics` become the cache entry's **tags** for invalidation: an answer that used refunds *and* cancellations must be invalidated by a change to either.
  - `primary_topic` is what the wrong-answer check compares, so a cancellation question served a refunds answer is still caught even if that answer also mentions cancellations.
- `PUT /kb/{topic} {"text": str}` updates a fact (both projects). Project 1 is always fresh because it has no cache; in Project 2, the same call also invalidates (see layer ③).
- `llm.py` (identical in both): `answer(question, kb) -> AnswerResult(answer, primary_topic, topics, prompt_tokens, completion_tokens, cached_prompt_tokens)`. Fixed prompt, **default temperature** (the model rejects 0; the cache measurements of hits, tokens and latency don't depend on wording, and the READMEs note that answer wording varies), SDK `max_retries=0` (same lesson as the last project), timeout from env. On failure, or on unparseable output, it raises; nothing failed is ever cached.

### Project 2 cache layers (in this order on every request)

```
question ─▶ ① exact cache ─hit─▶ answer
              │miss
              ▼
           ② semantic cache ─hit─▶ answer
              │miss
              ▼
           ③ LLM ─▶ store in ① and ② (tagged with topics) ─▶ answer
```

1. **Exact-match cache (cache-aside + TTL).** Key `cache:exact:<sha256(normalized question)>`; normalization is lowercase, trimmed, collapsed whitespace, trailing punctuation removed. Value: the answer + primary_topic + topics. Redis `EX` = `CACHE_TTL_S` (default 3600). No embedding call on an exact hit.
2. **Semantic cache.** On an exact miss, embed the question (OpenAI `text-embedding-3-small`), compare it by **cosine similarity** against every cached question embedding stored in Redis (brute force in Python/numpy, which is fine for hundreds of entries and fully visible), and serve the best match if similarity ≥ `SEMANTIC_THRESHOLD` (default 0.90). Entries share the same TTL. The response includes the similarity score and which cached question matched. Switchable with `SEMANTIC_ENABLED`.
3. **Tag-based invalidation.** Each stored entry is added to a Redis set per topic (`cache:tag:<topic>`). `PUT /kb/{topic}` deletes every entry in that tag set from both caches. Switchable with `INVALIDATE_ON_UPDATE` (default on) so the stale-answer experiment can show the "off" behavior.

- **Fail-open:** any Redis or embedding error → log it, count it, go straight to the LLM.
- `GET /cache/stats` → entries, hits and misses per layer, invalidations. `DELETE /cache` clears everything (for experiments).

### Load test + scoreboard (same style as before)

- `questions.json` (identical in both): groups of questions per topic. Each group has one canonical question, **exact repeats** (same text, varied case and spacing), **paraphrases**, plus **unique** one-off questions and **near-miss traps** (for example "how do I cancel my order?" vs "how do refunds work?"). Every question has an `expected_topic`.
- `loadtest.py --requests N (default 60) --concurrency C (default 3) --seed 42`: builds a deterministic stream from the same seed in both projects (about 40% exact repeats, 35% paraphrases, 25% unique). Low concurrency mimics users arriving over time and avoids stampedes. The load test never changes the KB.
- Scoreboard rows: requests; answered by LLM / exact / semantic; hit rate; LLM calls; prompt / completion / provider-cached tokens; embedding calls and tokens; **estimated cost** using `.env` prices (`PRICE_INPUT_PER_1M`, `PRICE_OUTPUT_PER_1M`, `PRICE_EMBED_PER_1M` default 0.02); latency p50 / p95 overall and per source; **wrong answers**, meaning the served answer's `primary_topic` ≠ the question's `expected_topic` (counted for all sources, so LLM mistakes are visible too); cache errors (fail-open count).

### Guided experiments

1. **Baseline:** Project 1, 60 requests. Every request is an LLM call; record tokens, cost and latency.
2. **Exact cache only** (`SEMANTIC_ENABLED=false`): the exact repeats hit; paraphrases still miss.
3. **+ Semantic cache:** paraphrases hit as well; compare tokens, cost and latency with experiments 1–2; note that an embedding call is cheap but not free.
4. **Threshold sweep** (0.95 / 0.90 / 0.80 / 0.70): hit rate goes up, and below some point **wrong answers** appear (near-miss traps). The user picks a threshold from the data.
5. **Stale answer and invalidation:** `stale_demo.py` (identical in both projects) asks about refunds (so it gets cached), changes the refund policy with `PUT /kb/refunds` to text containing a distinctive new fact (e.g. "45 days"), asks again, and prints **FRESH** or **STALE** depending on whether the answer contains that fact, then restores the original text. Run it in Project 1 (always FRESH), in Project 2 with `INVALIDATE_ON_UPDATE=false` (STALE), and in Project 2 with it on (FRESH).
6. **TTL:** set `CACHE_TTL_S=20`, ask, wait, and ask again: the entry expired and it's an LLM call again.

### Build order
Project 1 complete (llm, KB, API, load test, stale demo, live experiment 1, README) → Project 2: exact cache → semantic cache → invalidation → stats → load test → live experiments 2–6 → READMEs and the top-level comparison. Each stage ends with something the user can run and observe.

## Calls Claude made (user can override)
- The support Q&A app with a small KB, and the LLM returning `primary_topic` + `topics`.
- The folder and project names, and ports 8301/8302/6381.
- Brute-force cosine in Python instead of a vector index (visibility over scale).
- Default TTL 1 hour, threshold 0.90 (to be tuned by experiment 4), load-test 60 requests at concurrency 3.
- Tokens as the primary cost measure; money estimated from user-set prices.
- After review: staleness measured by `stale_demo.py`, not the scoreboard; default temperature because the model rejects 0.

## Left to the builder
File names inside each project, exact KB wording and question set (within the mix above), prompt wording, JSON parsing details, Redis key layout beyond the prefixes named, log format, library versions (pin what was tested).
