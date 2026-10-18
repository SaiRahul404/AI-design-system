# Project 2 — Support Bot With a Layered Cache

The same support bot as Project 1, with three cache layers in front of the LLM. Each question tries
the cheapest answer first.

```
question ─▶ ① exact cache ──hit──▶ answer       ~6 ms, 0 tokens
              │ miss
              ▼
           ② semantic cache ─hit─▶ answer       ~0.3 s, one embedding call (~6 tokens)
              │ miss
              ▼
           ③ LLM ─▶ store in ① + ② (tagged by KB topic) ─▶ answer     ~1.7 s, ~530 prompt tokens

PUT /kb/{topic} ─▶ invalidate: delete every cached answer tagged with that topic

miss + an identical question already being asked ─▶ wait for ITS answer (stampede protection)
```

If Redis or the embedding API fails, the request **still gets answered** by the LLM (fail-open), and
the failure is counted as a "cache error".

## The concepts, and where they live in the code

| Concept | What it solves | Code |
|---|---|---|
| **Cache-aside** | Look in the cache first, call the LLM only on a miss, then store the result | `app.py` `ask` |
| **Normalized cache key** | "What is X?" and "  what is x " share one entry | `cache.py` `normalize`, `entry_id` |
| **TTL (time to live)** | Entries expire on their own, which limits how stale they can get | `cache.py` `store` (`ex=ttl_s`) |
| **Embeddings + cosine similarity** | Find a cached question with the same *meaning* | `embeddings.py` `embed`, `cache.py` `cosine`, `semantic_get` |
| **Similarity threshold** | How close counts as "the same question" | `SEMANTIC_THRESHOLD` in `.env` |
| **Tag-based invalidation** | When a fact changes, delete exactly the answers built on it | `cache.py` `invalidate_topic`, `app.py` `update_topic` |
| **Fail-open** | The cache can make things faster, but never makes them fail | `app.py` `ask` (`cache_error`) |
| **Never cache failures** | An LLM error or unparseable reply is never stored | `app.py` `ask` (502 before `store`) |
| **Stampede protection (single-flight)** | Many users asking the same new question at once cause ONE LLM call, not many | `cache.py` `acquire_lock`, `wait_for_entry`; `app.py` `ask` |

## Setup (once)

```powershell
cd D:\AI-design-system\Caching-AI-Design-System\project2-layered-cache
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # fill LITELLM_* and OPENAI_API_KEY
docker compose up -d        # Redis on localhost:6381
.venv\Scripts\python -m pytest
```

If the first embedding call takes 10+ seconds, set `OPENAI_FORCE_IPV4=true` in `.env`. On this
machine, IPv6 connections to `api.openai.com` stall before falling back to IPv4.

## Run

```powershell
# Terminal 1 (restart it after changing .env or $env: settings)
.venv\Scripts\uvicorn app:app --port 8302
# Terminal 2
Invoke-RestMethod -Method Delete http://127.0.0.1:8302/cache   # start each experiment with an empty cache
.venv\Scripts\python loadtest.py
.venv\Scripts\python stale_demo.py --url http://127.0.0.1:8302
Invoke-RestMethod http://127.0.0.1:8302/cache/stats            # hits, misses, entries, invalidations
```

To change a setting for one experiment, set it in the server's terminal before starting it, for
example `$env:SEMANTIC_ENABLED="false"`, and undo it afterwards with `Remove-Item Env:SEMANTIC_ENABLED`.

## Experiments

Measured on 2026-10-18 with `gpt-5.6-terra` and `text-embedding-3-small`, using the same 60
questions (seed 42) as Project 1. Costs use the example prices in `.env`.

### Experiment 1 — Baseline (Project 1, no cache)
60 LLM calls, **32,048** prompt tokens, **$0.0676**, p50 1.65 s.

### Experiment 2 — Exact cache only (`SEMANTIC_ENABLED=false`)

| answered by LLM | exact hits | hit rate | prompt tokens | cost | p50 exact hit |
|---|---|---|---|---|---|
| 34 | **26** | **43%** | 18,164 (−43%) | $0.0374 | **0.006 s** |

**Observe:** every exact repeat ("  WHAT IS YOUR REFUND POLICY?? ") is answered in about 6 ms for
0 tokens. Paraphrases ("How do refunds work?") still miss.

**A mini stampede:** stats showed 34 misses but only 32 entries. Twice, the same new question
arrived while its first copy was still waiting for the LLM, so it was paid for twice. Experiment 7
shows this at scale and the fix. (Experiments 2–4 were measured *before* stampede protection was
added; it is now on by default.)

### Experiments 3 and 4 — Semantic cache and threshold sweep

| threshold | semantic hits | hit rate | prompt tokens | cost | **wrong answers** |
|---|---|---|---|---|---|
| 0.95 | 0 | 43% | 18,164 | $0.0377 | 0 |
| 0.90 (default) | 0 | 43% | 18,164 | $0.0377 | 0 |
| 0.80 | 1 | 43% | 18,161 | $0.0379 | 0 |
| 0.70 | 5 | 48% | 16,562 | $0.0340 | **2** |
| 0.60 | 10 | 57% | 13,898 | $0.0280 | **2** |

A semantic hit took about **0.3 s** (one embedding call), versus about 1.7 s for the LLM.

**What the similarity scores looked like:**

| question → matched cached question | similarity | correct? |
|---|---|---|
| "How long does a return take to be refunded?" → refunds | 0.851 | ✅ |
| "**What is your return policy?**" → *refund policy* answer | **0.780** | ❌ |
| "**What is your cancellation policy?**" → *refund policy* answer | **0.705** | ❌ |
| "How do refunds work?" → "What is your refund policy?" | 0.662 | ✅ |
| "How do I cancel my order" → cancellations | 0.602 | ✅ |

**The lesson:** with this general-purpose embedding model, **wrong matches score higher than many
right ones**. "What is your *return* policy?" looks almost identical to "What is your *refund*
policy?" in wording, so it scores 0.78, while the real paraphrase "How do refunds work?" scores
only 0.66. No threshold separates them cleanly:
- **High (≥ 0.80):** safe, but the semantic layer almost never fires.
- **Low (≤ 0.70):** more hits, and confidently wrong answers.

**A subtler problem:** "Can I return a gift card?" reused the general "how do I return an item"
answer. The scoreboard counts it as correct because the topic matches, but gift cards *can't* be
returned, so the answer is misleading. The wrong-answer count checks the topic, not the full
answer, so the true error rate is higher.

**What real systems do about it:** keep the threshold high; cache only "FAQ-like" questions; add a
second check before serving a hit (same entities and keywords, or a cheap LLM "are these the same
question?" check); use a stronger or domain-tuned embedding model; or skip semantic caching for
answers where a mistake is costly.

### Experiment 5 — Stale answers and invalidation (`stale_demo.py`)

| | after the refund window changed 30 → 45 days | result |
|---|---|---|
| Project 1 (no cache) | LLM: "...within **45 days**..." | **FRESH** |
| Project 2, `INVALIDATE_ON_UPDATE=false` | **exact cache**: "...within **30 days**..." | **STALE** ❌ |
| Project 2, `INVALIDATE_ON_UPDATE=true` | 1 entry invalidated → LLM: "...within **45 days**..." | **FRESH** ✅ |

**Observe:** without invalidation, the cache keeps serving the old policy until its TTL (1 hour)
expires. Tag-based invalidation deletes exactly the answers that used the `refunds` topic, and
leaves the others cached.

**Two invalidation pitfalls this code handles (found in review):**
- **An answer in flight during a change.** A request reads the *old* refund policy, waits about
  1.7 s for the LLM, and a `PUT /kb/refunds` lands in between. Without a guard, that old answer
  would be cached *after* invalidation had already run, and served as stale for an hour. The guard
  is `KB_VERSION`: each KB change increments it, and a request whose version changed while it
  waited does not cache its answer.
- **A tag added during invalidation.** Invalidation removes only the ids it actually read from the
  tag set, so an answer tagged at that very moment isn't silently forgotten.

**One limit no code can fix:** invalidation is only as good as the tags. An answer is tagged with
the topics the *LLM said* it used. If an answer quoted the refund window but the LLM tagged it
only `returns`, a refunds change won't delete it, and the TTL is the backstop.

### Experiment 6 — TTL (`CACHE_TTL_S=20`)

| step | source | latency |
|---|---|---|
| first ask | llm | 1.96 s |
| ask again right away | **exact** | **0.002 s** |
| ask again after 25 s | llm (entry expired) | 1.92 s |

**Observe:** the TTL is a safety net. Even with no invalidation, nothing stays stale longer than the TTL.
The trade-off: a shorter TTL is fresher but has fewer hits.

### Experiment 7 — Cache stampede (`stampede_demo.py`)

20 users ask the same **new** question ("Do you ship to Mexico?") at the same moment. Run it twice,
restarting the API with `$env:STAMPEDE_PROTECTION="false"`, then `"true"`.

| | protection **off** | protection **on** |
|---|---|---|
| LLM calls | **20** | **1** |
| LLM prompt tokens | 10,660 | **533** |
| slowest user waited | 6.74 s | **3.34 s** |
| different answers given | 6 | **1** |

**How it works:** on a miss, a request tries `SET cache:lock:<id> <token> NX PX 35000`. Only one
request can create the key (`NX`), so that one calls the LLM. The others see the lock and poll the
exact cache until its answer appears, then return it ("coalesced"; counted in `/cache/stats`).
- **Lock expiry (`PX`)** means a crashed holder can't block anyone for more than 35 s.
- **If the holder's LLM call fails**, it releases the lock and the waiters stop waiting at once and
  call the LLM themselves (fail-open).
- A holder only deletes its *own* lock (token check), never one that expired and was taken by
  another request.

**Observe:** besides 20× fewer tokens, everyone got the answer *faster*: 20 simultaneous calls
slowed the LLM proxy down, while one call was quick. And users got one consistent answer instead of
six different wordings.

**Limits:** it coalesces *identical* questions (same normalized text). Twenty different paraphrases
of a new question would still cause up to 20 calls. A popular entry expiring (TTL) can also cause
a burst, which stale-while-revalidate or early random refresh would smooth out.

### Fail-open (seen live)
Before the OpenAI key was set, every embedding call failed. All 12 questions were still answered by
the LLM, with "cache errors (fell back)" = 12, and the exact cache kept working.

## Notes
- `gpt-5.6-terra` only allows its default temperature, so answer *wording* varies from run to
  run. Hit counts, tokens and latency don't depend on wording. LLM latency also varies a little
  between runs (p50 1.6–1.9 s).
- The semantic search compares against **every** cached vector (brute force). That's fine for
  hundreds of entries; for thousands or more, use a vector index (Redis vector search, pgvector, a
  vector database).
