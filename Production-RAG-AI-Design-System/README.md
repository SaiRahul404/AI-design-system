# Production RAG

A retrieval-augmented generation service built the way production needs it: several kinds of sources,
asynchronous incremental ingestion, hybrid search with access control enforced at search time, a
cross-encoder reranker, answers that cite their sources or decline, a trace for every question, and an
evaluation harness that measures what each stage is worth.

Readable Python, no RAG framework: every concept (RRF, the ACL filter, the chunk diff, context ordering)
is in our code where you can read it.

## What "production" adds, and why

It was designed after reviewing a reference pipeline. It keeps that pipeline's good ideas
(structure-aware chunking, hybrid search, RRF, a grounded prompt, traces) and fixes its documented gaps:

| Gap in the reference | What this project does |
|---|---|
| No evaluation; chunk size guessed | Golden set, retrieval and answer metrics, ablation runner, chunk-size sweep (below) |
| Chunks up to 1,500 chars but clipped to 1,200 before the LLM | One `MAX_CHUNK_TOKENS` for chunking and context; nothing is ever clipped |
| A threshold over scores on different scales; keyword-only hits dropped | The reranker puts every candidate on one scale and orders them; keyword-only hits compete fairly. The score threshold was calibrated to 0 (see Calibration), so it no longer drops anything |
| BM25 re-score without IDF; Postgres search needs every word | Qdrant sparse BM25 with IDF over the whole corpus |
| `roles_allowed` stored but never enforced | Qdrant filter on tenant + roles in every search, with payload indexes |
| Random point IDs; whole collection rebuilt on re-upload | Re-uploading the same file name, URL or text title updates that document: content-hash chunk IDs mean only changed chunks are embedded and stale ones deleted; an unchanged file is skipped |
| Top 6 chunks sent anyway when nothing passes, and nothing checks the answer | The top excerpts still reach the LLM (measured to be the better trade-off here), but the decision to decline is enforced: the model must answer only from them or reply with a fixed message, and the citation check turns any answer citing nothing it was given into a decline |
| No check on answers | Citations validated; an answer citing nothing that was in the prompt becomes "not found" |
| Follow-up questions searched as-is | Multi-turn questions rewritten into standalone questions first |

## Architecture

```
          POST /sources/{id}/documents | /urls | /text
                         |
                 API (FastAPI :8501) --> Postgres: documents, jobs (queued)
                                                |
                                   worker.py (claims job, SKIP LOCKED)
                                                |
   connector.fetch -> parse -> normalize -> chunk -> diff vs stored chunks
                                                |
             embed new chunks (dense: OpenAI, cached) + sparse BM25 (fastembed)
                                                |
       Qdrant upsert new / delete stale points -+- Postgres chunk rows rewritten
                                                         document status = ready

   POST /query {tenant_id, roles, question, history}
     1 rewrite (only if history) -> 2 dense || sparse search (ACL filter) -> 3 RRF (k=60)
     -> 4 load texts -> 5 cross-encoder rerank top 30 -> 6 threshold
     -> 7 build context (per-doc cap, neighbours, token budget, edge ordering)
     -> 8 generate with [n] citations -> 9 validate citations -> trace saved
```

| Store | Holds |
|---|---|
| **Qdrant** (`:6335`) | One collection `chunks_v1` behind alias `chunks`. Per chunk: a `dense` vector (cosine) and a `bm25` sparse vector (IDF), plus `tenant_id`, `roles`, `source_id`, `doc_id` (indexed for filtering). |
| **Postgres** (`:5440`) | Source of truth: sources, documents, chunk text, the job queue, the embedding cache, query traces. |

## The stages, and where to read them

| Stage | File | What it does |
|---|---|---|
| Connectors | `connectors.py` | File, URL, pasted text behind one `fetch(kind, uri)`. URLs: http(s) only, private/loopback/link-local/metadata addresses refused (checked on every redirect hop), body streamed and cut off at 5 MB. 4xx / too large / wrong type are `PermanentError` (no retry); timeouts and 5xx retry. |
| Parsing | `parsing.py` | PDF via pymupdf4llm, DOCX via python-docx, HTML via trafilatura: all to Markdown, headings and tables kept. |
| Chunking | `chunking.py` | Heading starts a section; heading glued to its text; `Label:` records kept whole; paragraphs packed to 350 tokens; long text split at sentences, then words. |
| Job queue | `jobs.py`, `worker.py` | Postgres table, `FOR UPDATE SKIP LOCKED`, backoff 2/4/8 s, 3 attempts, one running job per document. Workers heartbeat after every embedding batch; a job with no heartbeat for 10 min is requeued, or failed if it is out of attempts (a file that crashes the worker cannot loop forever). Job status is per tenant. |
| Incremental ingest | `ingest.py` | Unchanged → skipped; roles-only change → payload update; changed → embed only new chunks, upsert before delete. |
| Embeddings | `embeddings.py` | OpenAI `text-embedding-3-small` with a Postgres cache; fastembed BM25 sparse vectors. Each chunk is embedded with a context header `Title > Section`. |
| Access control | `vectorstore.py: acl_filter()` | The only place search permissions are built: tenant must match AND roles must include the caller's role or `everyone`. It cannot be switched off from `.env` (only the eval ablation does it, in code). Uploads with an empty roles list are rejected rather than made public. |
| Retrieval | `retrieval.py` | Dense and sparse searches in parallel, RRF, cross-encoder rerank, threshold. |
| Context | `context.py` | Per-document cap, neighbouring chunks added (replaces overlap), token budget, best excerpt first and second-best last. |
| Answer | `answer.py` | Standalone-question rewrite, grounded prompt, citation validation, three abstention reasons. |
| Trace | `tracing.py` | Per-stage timings, list sizes, top scores, tokens; `GET /traces/{id}`. |

## Run it

```powershell
cd Production-RAG-AI-Design-System
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
docker compose up -d                       # Qdrant :6335, Postgres :5440 (+ rag_test database)
copy .env.example .env                     # fill OPENAI_API_KEY, LITELLM_BASE_URL, LITELLM_API_KEY
.venv\Scripts\python check_setup.py        # every dependency should print OK
.venv\Scripts\python -m uvicorn app:create_app --factory --port 8501
.venv\Scripts\python worker.py             # second terminal; run more copies to ingest faster
```

```bash
curl -X POST localhost:8501/sources -H 'content-type: application/json' \
     -d '{"tenant_id":"acme","name":"Handbooks","kind":"file"}'                     # -> {"id": SRC}
curl -X POST localhost:8501/sources/SRC/documents -F tenant_id=acme -F roles=everyone -F file=@handbook.pdf
curl "localhost:8501/jobs/JOB?tenant_id=acme"                                       # queued -> done
# upload handbook.pdf again (same name) -> same doc_id, "updated": true; only changed chunks re-embedded
curl -X POST localhost:8501/query -H 'content-type: application/json' \
     -d '{"tenant_id":"acme","roles":["employee"],"question":"How many days off do I get?"}'
curl "localhost:8501/traces/TRACE?tenant_id=acme"                                    # why it answered that
```

Tests: `pytest` (unit, no network) and `pytest -m integration` (needs `docker compose up`).

## Evaluation

`eval/` holds a synthetic corpus for a fictional company (15 documents: Markdown, text, HTML, a PDF and a
DOCX, three of them restricted to the `hr`, `security` or `engineering` role) and 50 golden questions:

| Category | Cases | Tests |
|---|---|---|
| paraphrase | 12 | different words from the document ("days off" vs "annual leave") |
| exact_id | 6 | invoice numbers, error codes (`INV-20931`, `NW-VPN-02`) |
| record | 6 | people-directory lookups, including acronyms ("Who is the CTO?") |
| multi_turn | 6 | follow-ups ("What about in London?") |
| unanswerable | 8 | not in the corpus: must decline |
| acl | 6 | restricted documents: 4 asked by the wrong role (must decline, must not leak), 2 by the right role |
| multi_doc | 6 | the answer needs two documents |

A retrieved chunk counts as relevant when it contains one of the case's evidence strings, so the labels
survive changes in chunk size. Metrics: **recall@5** (share of a case's evidence in the top 5),
**MRR**, **nDCG@10**, **faithfulness** and **correctness** (LLM judge, `gpt-5.6-sol`), **abstain acc**
(answerable answered, unanswerable declined), **cite valid**, **leak rate** (any candidate from a document
the caller may not see), latency. Retrieval metrics are taken on the candidates *before* the threshold.

```powershell
.venv\Scripts\python eval\run_eval.py                                 # full pipeline
.venv\Scripts\python eval\run_eval.py --ablate rerank --ablate hybrid # + one row per stage switched off
.venv\Scripts\python eval\run_eval.py --sweep-chunk 200,350,500
.venv\Scripts\python eval\compare_rerankers.py --tenant eval-oa_c350_h1 --models Xenova/ms-marco-MiniLM-L-6-v2
```

## Measured results

All numbers: 50 golden cases, real `text-embedding-3-small` embeddings, `gpt-5.6-terra` answers,
`gpt-5.6-sol` judge, measured on 2026-11-11. `$/q` shows 0 because LiteLLM prices are not configured
(`PRICE_*` in `.env`). The scoreboard also has `errors` and `judge err` columns: crashed cases and unscored answers
are counted there and excluded from the means (all runs below: 0). The threshold was chosen on the same 50 cases it is
scored on, so the 1.00s are in-sample.

### Calibration: the reranker threshold

The plan said "start the threshold at 0.2 and calibrate it". The calibration changed the design.

| reranker threshold | correct | abstain acc | faithful | answerable wrongly declined |
|---|---|---|---|---|
| 0.2 (planned start) | 0.70 | 0.78 | 1.00 | 11 |
| 0.05 | 0.75 | 0.82 | 1.00 | 9 |
| 0.01 | 0.83 | 0.88 | 1.00 | 6 |
| **0 (chosen)** | **1.00** | **1.00** | **1.00** | **0** |

Search found the right chunk for every question at every threshold (recall@5 = 1.00). The losses were
all `no_relevant_context`: the small cross-encoder (`ms-marco-MiniLM-L-6`, 80 MB) gave paraphrased
matches scores as low as 0.0001 ("keep my vacation for next year" vs "carried over"). It still ranks them
first, but its absolute score is not a reliable "is this relevant?" signal. A standalone comparison
(`eval/compare_rerankers.py`, every chunk scored against every question) showed the same for three other
small rerankers: at any threshold that keeps junk out, about a quarter of answerable questions lose their
chunk.

So the reranker now **orders** and the LLM **decides**: the top excerpts always reach the model, which must
answer only from them with citations or reply with the fixed "not found" message, and the citation check
rejects answers that cite nothing that was in the prompt. All 12 questions that must be declined still
were. The threshold remains a setting (`RERANK_MIN_SCORE`) for a stronger reranker or a noisier corpus.

### Full pipeline

One row per stage switched off (`run_eval.py --ablate ...`), everything else unchanged:

| config | recall@5 | MRR | nDCG@10 | faithful | correct | abstain acc | cite valid | leak rate | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| **full** | 1.00 | 0.93 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 2074 | 4013 |
| no-hybrid | 1.00 | 0.93 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 2074 | 3519 |
| no-rerank | 1.00 | **0.86** | **0.89** | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | **1122** | 2251 |
| no-headers | 1.00 | 0.93 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 2226 | 3427 |
| no-rewrite | 1.00 | 0.91 | 0.93 | 1.00 | **0.95** | **0.96** | 1.00 | 0.00 | 2156 | 3179 |
| no-acl | 1.00 | 0.93 | 0.94 | 1.00 | 1.00 | **0.92** | 1.00 | **0.96** | 2128 | 3695 |
| no-neighbours | 1.00 | 0.93 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 2110 | 3547 |

What each row says:

- **no-acl** is the starkest. Without the filter, 96% of questions pull a restricted chunk into their
  candidates, and all 4 "wrong role" questions were *answered* from the salary bands, the incident report
  or the on-call handbook (e.g. an `employee` asking for the L5 band got "150,000 to 180,000 USD [1]"). The prompt cannot be trusted to keep secrets; the filter at search time can.
- **no-rewrite**: 2 of the 6 follow-up questions ("What is her email address?" after asking about the
  Head of Procurement, "How much will it cost?" after asking about AirSense Pro) fail without the
  standalone rewrite: searched as-is they carry no subject, and the system declines instead of answering.
- **no-rerank**: the right chunk is still found but ranked lower (MRR 0.93 → 0.86). Answers stay correct
  because the LLM reads all 6 excerpts and picks the right one, and latency halves: the CPU cross-encoder
  costs about 1 s per question. On this corpus the reranker buys ranking quality, not answer quality.
- **no-hybrid, no-headers, no-neighbours** show **no difference here**. The corpus is small (70 chunks)
  and each search returns 30 candidates, so dense search alone already reaches every answer, and no
  answer sits across a chunk boundary. That is a property of this test set, not proof the stages are
  useless; the integration test `test_hybrid_finds_exact_id_dense_misses` shows the case keyword search
  exists for (an ID that vector search ranks out of a small candidate pool). A larger corpus is needed to
  measure them.

Per category (full pipeline): every category scores 1.00 on correctness and abstain accuracy. The lowest
ranking is in `acl` (MRR 0.75) because the role filter removes the best-matching restricted chunks.

### Chunk size

`run_eval.py --sweep-chunk 200,350,500`:

| MAX_CHUNK_TOKENS | chunks | largest chunk | recall@5 | MRR | correct | abstain acc | p50 ms |
|---|---|---|---|---|---|---|---|
| 200 | 70 | 171 tokens | 1.00 | 0.93 | 1.00 | 1.00 | 2885 |
| 350 | 70 | 171 tokens | 1.00 | 0.93 | 1.00 | 1.00 | 2892 |
| 500 | 70 | 171 tokens | 1.00 | 0.93 | 1.00 | 1.00 | 2512 |

**The sweep could not discriminate on this corpus, and the table shows why**: all three sizes produced the
same 70 chunks. The chunker splits at headings first, and every section in the test documents is shorter
than 200 tokens, so the size limit never applies. The tool works (it re-indexes per size and measures);
the corpus needs long, heading-free sections (policy chapters, transcripts) before chunk size can be
chosen from data. Until then 350 stays as the default, for the reason the reference gave: one topic,
one paragraph or clause, far below the embedding model's input limit.

## Known limits and next steps

- **The golden set is small and synthetic** (50 cases, 15 documents, 70 chunks, written by the same author
  as the pipeline). The numbers show the stages work and how they interact; they are not a benchmark. It
  is too easy to measure hybrid search, context headers, neighbours or chunk size (all scored the same as
  the full pipeline). Next: add long documents and hundreds of near-duplicate chunks, lower `CANDIDATES`,
  and grow the question set from real user questions and feedback.
- **No OCR**: a scanned PDF fails with "no extractable text". Docling or an OCR fallback is the next parser.
- **One Postgres connection** shared by the API threads; use a pool under real load.
- **Not in v1:** HyDE and acronym expansion (the eval shows no need yet on this corpus), semantic answer
  cache, prompt-injection and PII screening of documents, images and charts, multi-hop question
  decomposition, scheduled connector sync, a tool to migrate to a new embedding model (the alias is in
  place for it), a UI, authentication (the caller passes `tenant_id` and `roles`).
