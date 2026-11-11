# Production RAG (Design)

Date: 2026-11-11
Folder: `Production-RAG-AI-Design-System/` (API 8501, Postgres 5440, Qdrant 6335)

## Intent and why

The user is learning AI system design by building projects. Earlier RAG work (Event-Driven project 3) only
needed retrieval to be "good enough" for a demo. This project builds the RAG pipeline the way a production
system needs it: several kinds of sources, hybrid search, reranking, access control enforced at search time,
incremental re-indexing, answers that cite their sources or decline, and an evaluation harness that proves
what each stage is worth.

It was designed after reviewing a reference pipeline (OmneWave "How Our RAG Pipeline Works" and its study
guide). It keeps the reference's good ideas (structure-aware chunking, hybrid search, RRF, grounded prompt,
traces) and fixes its documented gaps:

| Reference gap | Fix here |
|---|---|
| No evaluation; chunk size guessed | Golden set + metrics + ablation runner + chunk-size sweep |
| Chunks 1,500 chars but clipped to 1,200 | One `MAX_CHUNK_TOKENS` used for chunking and context; never clipped |
| Threshold applied to scores on different scales; keyword-only hits dropped | Threshold applied only to the reranker score (one scale) |
| BM25 re-score without IDF; Postgres FTS needs every word | Qdrant sparse BM25 with IDF over the whole corpus, OR semantics |
| `roles_allowed` stored, never enforced | Qdrant payload filter on tenant + roles, with payload indexes, on every search |
| Random point IDs; whole collection rebuilt on re-upload | Content-hash chunk IDs; diff and upsert/delete only what changed |
| Top 6 sent anyway when nothing passes | Abstain with a fixed message |
| No answer checks | Citation validation; answers without a valid citation become abstentions |
| No multi-turn handling | Standalone-question rewrite when history is present |

**Single project.** No "naive vs production" pair; the ablation runner shows each stage's value instead.

## Goals

- Readable Python, concepts visible in the code (no LangChain/LlamaIndex).
- Sources v1: file upload (PDF, DOCX, MD, TXT, HTML), web URL, pasted text, behind one connector interface.
- Asynchronous ingestion with a Postgres job queue, retries and visible failures.
- Hybrid retrieval → RRF → cross-encoder rerank → threshold → context building → grounded answer.
- Per-query trace with stage timings, candidate counts, scores, tokens and estimated cost.
- Evaluation harness with retrieval, answer, safety and cost metrics, plus ablations.

## Non-goals (v1)

HyDE and acronym expansion (add later only if the ablation runner shows value), semantic answer cache,
prompt-injection / PII handling, images and charts, query decomposition and multi-hop, scheduled connector
sync, zero-downtime embedding migration tooling (the collection alias is in place, the migration tool is
not), web UI, auth (the caller passes `tenant_id` and `roles`; a real gateway would set them).

## Architecture

```
          POST /sources/{id}/documents | /urls | /text
                         │
                 API (FastAPI :8501) ──► Postgres: documents, jobs (queued)
                                                │
                                   worker.py (claims job, SKIP LOCKED)
                                                │
   connector.fetch → parse → normalize → chunk → diff vs stored chunks
                                                │
             embed new chunks (dense: OpenAI, cached) + sparse BM25 (fastembed)
                                                │
       Qdrant upsert new / delete stale points ─┴─ Postgres chunks rows updated
                                                         document status = ready

   POST /query {tenant_id, roles, question, history}
     1 rewrite (only if history) → 2 dense ∥ sparse search (ACL filter) → 3 RRF (k=60)
     → 4 load texts → 5 cross-encoder rerank top 30 → 6 threshold (abstain if none)
     → 7 build context (per-doc cap, neighbours, token budget, edge ordering)
     → 8 generate with [n] citations → 9 validate citations → trace saved
```

### Storage

**Qdrant** (`qdrant/qdrant` Docker, port 6335→6333). One collection `chunks_v1` reached through alias
`chunks`. Named vectors: `dense` (1536, cosine) and `bm25` (sparse, `modifier=IDF`). Payload:
`tenant_id`, `source_id`, `doc_id`, `roles` (list), `title`, `section_path`. Keyword payload indexes on
`tenant_id`, `source_id`, `doc_id`, `roles`. Point ID = UUID5 of the chunk ID.

Why one shared collection (not one per source as in the reference): Qdrant's recommended multi-tenant
pattern; the filter is applied in one place (`acl_filter()`), and integration tests prove a missing role
returns nothing.

**Postgres** (`postgres:16`, port 5440): the source of truth for text and state.

- `sources(id, tenant_id, name, kind, created_at)`, `kind` ∈ file | url | text
- `documents(id, source_id, tenant_id, title, uri, roles text[], indexed_roles text[], content_hash, parser, warnings jsonb, status, error, chunk_count, updated_at)`; `status` ∈ pending | processing | ready | failed
- `chunks(id, doc_id, ordinal, section_path, text, token_count)`; `id` = chunk ID
- `jobs(id, kind, doc_id, status, attempts, max_attempts, last_error, run_after, locked_at, created_at)`; `kind` ∈ ingest | delete; `status` ∈ queued | running | done | failed
- `embedding_cache(key, model, vector real[])`; `key` = sha256(model + text)
- `traces(id, created_at, tenant_id, request jsonb, stages jsonb, response jsonb, latency_ms, cost_usd)`

Uploaded files are kept in `data/uploads/<doc_id>/<filename>` so a job can be retried.

### Ingestion details

- **Connectors** (`connectors.py`): `fetch(document) -> RawDoc(bytes, filename, mime)`. File: read the
  stored upload. URL: httpx GET, 15 s timeout, 5 MB cap, HTML/PDF/text only. Text: the stored text.
- **Parsers** (`parsing.py`): PDF → `pymupdf4llm.to_markdown`; DOCX → `python-docx`, Heading styles become
  `#` lines; HTML → `trafilatura.extract(output_format="markdown")`; MD/TXT as-is. Fewer than 200 chars of
  text → warning `low_text` (no OCR in v1). Returns `Parsed(markdown, title, parser, warnings)`.
- **Normalize**: CRLF→LF, tabs→spaces, collapse runs of spaces, at most 2 blank lines, strip. Never change
  the words.
- **Chunker** (`chunking.py`), token-based (tiktoken `cl100k_base`), `MAX_CHUNK_TOKENS` default 350:
  headings (Markdown `#`) start a section and update the section path; a block with ≥2 distinct `Label:`
  lines is a record and is its own chunk; paragraphs are packed until the next would pass the limit; an
  over-long paragraph splits at sentence ends; an over-long sentence splits at the token limit. A heading is
  never the last line of a chunk.
- **Chunk ID** = first 32 hex of sha256(`doc_id \n section_path \n text`). Content-derived, so unchanged
  chunks keep their ID across re-ingestion.
- **Embedding text** = `"{title} > {section_path}\n\n{text}"` (context header) when `CONTEXT_HEADERS=true`,
  else `text`. The same text feeds the dense and sparse vectors.
- **Incremental update**: if `content_hash` and roles are unchanged → mark ready, skip. If only roles
  changed → `set_payload` on the document's points. Otherwise diff chunk IDs: embed and upsert new ones,
  delete stale ones, rewrite `chunks` rows (ordinals change), in that order (upsert before delete, so the
  document is never missing during re-ingestion).
- **Delete**: a `delete` job removes points by `doc_id` filter, then chunk rows, then the document row.
- **Jobs**: worker claims with `FOR UPDATE SKIP LOCKED`; failure → `attempts+1`, `run_after = now + 2^attempts s`;
  after `max_attempts` (3) → job `failed`, document `failed` with the error. A job stuck in `running` for
  more than 10 minutes is reclaimed.
- **Embeddings**: OpenAI `text-embedding-3-small`, batches of 64, cache-first, IPv4 option
  (`OPENAI_FORCE_IPV4`) as in Event-Driven project 3. Sparse: fastembed `Qdrant/bm25`.

### Query details

1. **Rewrite**: only when `history` is non-empty. `REWRITE_MODEL` (default `gpt-5.6-luna`) turns the last
   question into a standalone question. On error or empty output, use the original question.
2. **Search**: dense and sparse searches in parallel, each `CANDIDATES` (30), both with
   `acl_filter(tenant_id, roles, source_ids)`: `tenant_id` must match AND `roles` must contain any of the
   caller's roles or `"everyone"` AND (if given) `source_id` in `source_ids`.
3. **RRF**: score = Σ 1/(60 + rank), rank starting at 1. Implemented in our code, not Qdrant's fusion, so
   each list is visible in the trace.
4. **Load texts** for fused candidates from Postgres in one query.
5. **Rerank** the top `RERANK_TOP_N` (30) with fastembed `TextCrossEncoder` (`RERANK_MODEL`, default
   `Xenova/ms-marco-MiniLM-L-6-v2`, ~80 MB); score = sigmoid(logit) in 0..1.
6. **Threshold**: keep chunks with score ≥ `RERANK_MIN_SCORE` (initial 0.2, calibrated with the eval
   harness). None left → abstain, reason `no_relevant_context`.
7. **Context**: at most `MAX_PER_DOC` (3) chunks per document, at most `TOP_K` (6) chunks; add the
   neighbouring chunks (ordinal ±1) of each when `NEIGHBOURS=true` and the budget allows, merged into the
   same numbered block; total ≤ `CONTEXT_TOKEN_BUDGET` (3000). Order blocks: best first, second-best last,
   the rest in between.
8. **Generate** with `LITELLM_MODEL`; prompt rules: answer only from the blocks, cite `[n]` after each
   claim, if the blocks don't contain the answer reply exactly `ABSTAIN_MESSAGE`.
9. **Validate**: citations outside 1..n are removed and counted; an answer (other than the abstain
   message) with zero valid citations becomes an abstention with reason `no_valid_citations`. A reply equal to `ABSTAIN_MESSAGE` is an
   abstention with reason `model_abstained`.

`ABSTAIN_MESSAGE` = "I couldn't find this in the knowledge base."

Response: `{answer, abstained, reason, standalone_question, citations: [{n, doc_id, title, section_path, chunk_ids, snippet}], trace_id}`.

Every stage writes to the trace: duration, input/output counts, top scores, tokens. Cost is estimated from
token counts and per-million prices in `.env`.

### API

`POST /sources` · `GET /sources` · `POST /sources/{id}/documents` (multipart file + roles) ·
`POST /sources/{id}/urls` · `POST /sources/{id}/text` · `GET /documents/{id}` · `DELETE /documents/{id}` ·
`GET /jobs/{id}` · `POST /query` · `GET /traces/{id}` · `GET /health` (Postgres, Qdrant, models loaded).

## Evaluation harness

- **Corpus** (`eval/corpus/`, ~15 synthetic documents for the fictional company "Northwind Labs"): HR
  handbook, travel and expense policy, IT runbook, security policy, people directory (records), invoices
  with IDs, product FAQ, a restricted salary-bands document (role `hr`), a restricted incident report
  (role `security`), meeting notes; formats include MD, TXT, HTML, one PDF and one DOCX (generated by
  `eval/make_binary_docs.py`).
- **Golden set** (`eval/golden.jsonl`, ~50 cases): `id, category, question, history, roles, answerable,
  evidence` (list of exact substrings from the corpus; a retrieved chunk is relevant if it contains one —
  robust to chunk-size changes), `key_points` (facts a correct answer must state), `forbidden_docs`.
  Categories: paraphrase, exact_id, record, multi_turn, unanswerable, acl, multi_doc.
- **Metrics**: recall@5, MRR@10, nDCG@10 (binary relevance); faithfulness and correctness (LLM judge,
  `JUDGE_MODEL` default `gpt-5.6-sol`, JSON reply, 0..1); abstention accuracy (unanswerable → abstained,
  answerable → not); citation validity; ACL leak rate (any forbidden doc in retrieved candidates);
  latency p50/p95; tokens and cost per question.
- **Runner** (`eval/run_eval.py`): calls the pipeline in-process. Indexes the corpus into a collection per
  index configuration (chunk size, context headers), so ablations that change embeddings re-index once and
  are cached. `--ablate hybrid|rerank|headers|rewrite|acl|neighbours` and `--sweep-chunk 200,350,500`.
  Writes `eval/results/<timestamp>.json` and prints a scoreboard table. Paced with `--per-minute`
  (LiteLLM allows 100 calls/min).

## Environment constraints (from this machine)

- LiteLLM: chat models `gpt-5.6-terra/sol/luna` only; **never pass `temperature`** (rejected).
  Embeddings come from OpenAI directly (`OPENAI_API_KEY`).
- Ports 8401/8402, 5433, 6379-6382, 8001/8002, 8201-8203, 8301/8302 are taken. Use 8501, 5440, 6335.
- UTF-8 for every file read/write; `time.perf_counter()` for timing.
- Keys only in git-ignored `.env`; unit tests never call real APIs.

## Testing

- Unit tests (no Docker, no network): normalize, chunker, chunk IDs, parsers (small fixtures), RRF, ACL
  filter construction, context builder, citation validation, rewrite fallback, metrics, job backoff maths.
- Integration tests (`-m integration`, need `docker compose up`): fake deterministic embedder, real Qdrant
  and Postgres — ingest/skip-unchanged/incremental diff/roles-only change/delete, ACL isolation across
  tenants and roles, job retry → failed.
- End-to-end: the eval harness against the real models.

## Success criteria

- All unit and integration tests pass.
- Full pipeline on the golden set: recall@5 ≥ 0.9, abstention accuracy ≥ 0.9, ACL leak rate = 0,
  citation validity = 1.0, faithfulness ≥ 0.9. Measured numbers go in the README whatever they are.
- The ablation scoreboard shows the contribution of hybrid search, reranking, headers, rewrite and ACL.
- README explains each stage with the measured numbers.
