# Project 1 — Support Bot With No Cache

A customer-support Q&A bot for a small online shop. Every question goes to the LLM with the whole
knowledge base (KB) in the prompt, even if the exact same question was answered a second ago.

```
question ──▶ API ──▶ LLM (KB in the prompt, ~1.6 s, ~530 prompt tokens) ──▶ answer
           (every single time)
```

Simple, and always fresh. But real support traffic **repeats itself**, and every repeat pays full price.

## Files

| File | What it does |
|---|---|
| `app.py` | The API: `POST /ask`, `GET /kb`, `GET/PUT /kb/{topic}` |
| `llm.py` | Asks the LLM; it replies in JSON with the answer, its main topic, and every topic it used. **Identical in Project 2.** |
| `kb.json` | The shop's facts: 8 topics (refunds, cancellations, shipping, ...). **Identical in Project 2.** |
| `questions.json`, `workload.py` | The question set and the repeatable 60-question stream. **Identical in Project 2.** |
| `scoreboard.py`, `loadtest.py` | Replays the stream and prints the scoreboard. |
| `stale_demo.py` | Changes the refund policy and checks that the answer changes too. **Identical in Project 2.** |
| `check_llm.py` | One real question, with latency and tokens. |

## Setup (once)

```powershell
cd D:\AI-design-system\Caching-AI-Design-System\project1-no-cache
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # fill LITELLM_BASE_URL, LITELLM_API_KEY, LITELLM_MODEL
.venv\Scripts\python check_llm.py
.venv\Scripts\python -m pytest
```

## Run

```powershell
# Terminal 1
.venv\Scripts\uvicorn app:app --port 8301
# Terminal 2
.venv\Scripts\python loadtest.py
.venv\Scripts\python stale_demo.py --url http://127.0.0.1:8301
```

## The question stream

`loadtest.py` replays **60 questions** (fixed seed 42, 3 at a time), the same 60 in both projects:
- **~40% exact repeats:** "What is your refund policy?", "  WHAT IS YOUR REFUND POLICY?? ", ...
- **~35% paraphrases:** "How do refunds work?", "Can I get my money back for an order?", ...
- **~25% one-offs**, including **near-miss traps** such as "What is your cancellation policy?", which looks like the refund question but isn't.

Each question has an expected topic. If the answer's main topic differs, the scoreboard counts it as **WRONG**.

## Experiment 1 — Baseline (measured 2026-10-18, `gpt-5.6-terra`)

| | |
|---|---|
| answered by the LLM | **60 / 60** |
| cache hit rate | 0% |
| LLM prompt tokens | **32,048** (about 534 per question) |
| LLM completion tokens | 2,750 |
| estimated cost* | **$0.0676** |
| latency p50 / p95 | 1.65 s / 1.97 s |
| wrong answers | 0 |
| total time | 34 s |

\* At the example prices in `.env` ($1.25 / $10 per 1M input / output tokens). Set your own.

**Observe:** about 40% of these questions had been asked before, word for word, and about 35% more
had been asked before in different words. All of them paid the full 1.6 s and about 534 prompt
tokens again.

**Provider prompt caching:** "of which provider-cached" stays 0. Providers like OpenAI only cache
long prompt prefixes (1,024+ tokens), and our prompt is about 530 tokens. With a larger KB you
would see this number grow without changing any code. It's a discount on *input tokens*, not
skipping the call.

## Stale demo: always FRESH

```
1) before the change  [llm] ... within 30 days of delivery ...
2) policy changed to 45 days
3) after the change   [llm] ... within 45 days of delivery ...
Result: FRESH
```

With no cache, a changed fact shows up immediately. This is the one thing "no cache" is great at,
and the thing Project 2 has to work to keep.

## Note
`gpt-5.6-terra` only allows its default temperature (it rejects `temperature=0`), so the
*wording* of answers varies from run to run. Hits, tokens and latency don't depend on wording.
