# Production RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one production-style RAG service: multi-source asynchronous ingestion, hybrid search with access control, reranking, cited answers or abstention, per-query traces, and an evaluation harness with ablations.

**Architecture:** FastAPI app (`app.py`) plus a worker (`worker.py`) sharing Postgres (state, text, jobs, cache, traces) and Qdrant (dense + sparse BM25 vectors, ACL payload). The ingestion path is connector → parser → chunker → diff → embed → upsert/delete. The query path is rewrite → dense ∥ sparse search with ACL filter → RRF → cross-encoder rerank → threshold → context builder → LLM → citation validation. Every external model sits behind a small class so tests swap in fakes.

**Tech Stack:** Python 3.11, FastAPI, uvicorn, psycopg 3 (`psycopg[binary]`), qdrant-client, fastembed (BM25 sparse + cross-encoder, ONNX), openai SDK (OpenAI embeddings + LiteLLM chat), tiktoken, pymupdf4llm, python-docx, trafilatura, httpx, python-multipart, python-dotenv, pytest. Docker: `qdrant/qdrant`, `postgres:16`.

**Spec:** `docs/superpowers/specs/2026-11-11-production-rag-design.md`

## Global Constraints

- All paths are relative to `D:\AI-design-system\Production-RAG-AI-Design-System\` (one self-contained project, flat module layout like the earlier projects; tests in `tests/`, eval in `eval/`).
- Work on branch `feat/production-rag` created from `master` (use a worktree; `feat/guardrails` is not merged and must not be touched).
- Ports: API **8501**, Postgres **5440**→5432, Qdrant **6335**→6333. Check free first with `netstat -ano | findstr ":8501 :5440 :6335"`. Never stop a process you didn't start.
- LiteLLM: `LITELLM_BASE_URL`, `LITELLM_API_KEY`; `ANSWER_MODEL` default `gpt-5.6-terra`, `REWRITE_MODEL` default `gpt-5.6-luna`, `JUDGE_MODEL` default `gpt-5.6-sol`. **Never pass `temperature`.** SDK `max_retries=0`, timeout `LLM_TIMEOUT_S` default 30.
- Embeddings: OpenAI direct, `OPENAI_API_KEY`, `EMBED_MODEL=text-embedding-3-small`, `EMBED_DIM=1536`, batch 64, `OPENAI_FORCE_IPV4` handled exactly like `Event-Driven-AI-Design-System/project3-rag-ingestion/embeddings.py:_default_client`.
- Defaults (env-overridable, names exact): `MAX_CHUNK_TOKENS=350`, `CONTEXT_HEADERS=true`, `CANDIDATES=30`, `RERANK_TOP_N=30`, `RERANK_MIN_SCORE=0.2`, `RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2`, `SPARSE_MODEL=Qdrant/bm25`, `TOP_K=6`, `MAX_PER_DOC=3`, `NEIGHBOURS=true`, `CONTEXT_TOKEN_BUDGET=3000`, `HYBRID=true`, `RERANK=true`, `REWRITE=true`, `ACL=true`, `RRF_K=60`, `MAX_QUESTION_CHARS=4000`, `UPLOAD_DIR=data/uploads`, `PRICE_ANSWER_IN_PER_M`, `PRICE_ANSWER_OUT_PER_M`, `PRICE_EMBED_PER_M=0.02` (prices default 0 when unset except embed).
- `ABSTAIN_MESSAGE = "I couldn't find this in the knowledge base."` (exact).
- Qdrant collection `chunks_v1`, alias `chunks`, vectors `dense` (cosine) and sparse `bm25` (`modifier=IDF`), keyword payload indexes on `tenant_id`, `source_id`, `doc_id`, `roles`. Point ID = `uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)`.
- The special role `"everyone"` makes a document visible to all roles in its tenant.
- No LangChain/LlamaIndex. Concepts visible in our code (RRF, filter, diff, context ordering).
- Files read/written as UTF-8. Timing with `time.perf_counter()`. Keys only in git-ignored `.env`; never logged.
- Unit tests never use network or Docker (fakes in `tests/fakes.py`). Integration tests are marked `@pytest.mark.integration` and need `docker compose up -d`; they use the fake dense embedder and fake reranker, the real fastembed BM25.
- Pin installed versions in `requirements.txt` once tests pass; start from the guardrails project pins for shared packages.

## Review Focus

1. **Empty roles list** (`roles=[]`) must see only `"everyone"` documents of its tenant, never everything (an empty `should` list is easy to turn into "no restriction"). Test `test_acl_filter_empty_roles_only_everyone` (Task 5, integration).
2. **The model writes citations as `[1, 3]`, `[1][2]`, `[ 2 ]` or `[7]` with 3 blocks** → the first three forms are parsed as valid; `[7]` is removed and counted invalid. Test `test_validate_citations_forms` (Task 8).
3. **A file with no extractable text** (blank PDF, image-only PDF) → document `failed` with error `no extractable text`, not `ready` with 0 chunks. Test `test_process_no_text_fails` (Task 6).
4. **A URL that returns 404, is over 5 MB or is an unsupported type** is a permanent error → job `failed` on the first attempt, no retries. Test `test_permanent_error_not_retried` (Task 6).
5. **The same document is re-uploaded while its ingest job is still running** → the second job is not claimed until the first finishes (one running job per document). Test `test_claim_skips_doc_with_running_job` (Task 6).

---

### Task 1: Scaffold, config, Docker services

**Files:**
- Create: `requirements.txt`, `pytest.ini` (`pythonpath = .`, `testpaths = tests`, `markers = integration: needs docker compose services`, `addopts = -m "not integration"`), `docker-compose.yml` (qdrant 6335:6333 with volume, postgres:16 5440:5432 db `rag` user/pass `rag`/`rag`, plus init script creating db `rag_test`), `.env.example`, `.gitignore` (`.env`, `data/`, `eval/results/`, `__pycache__/`), `config.py`, `check_setup.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` (frozen dataclass, one field per Global Constraints default, plus `database_url`, `qdrant_url`, `collection_alias="chunks"`, `collection_name="chunks_v1"`, `openai_api_key`, `litellm_base_url`, `litellm_api_key`, `answer_model`, `rewrite_model`, `judge_model`, `llm_timeout_s`); `get_settings(**overrides) -> Settings` (loads `.env` next to `config.py`, env vars, then overrides; booleans accept `1/true/yes/on`); `Settings.replace(**changes) -> Settings` (via `dataclasses.replace`).
- `check_setup.py`: prints OK/FAIL for Postgres, Qdrant, OpenAI embedding (1 call), LiteLLM chat (1 call), fastembed model downloads.

- [ ] **Step 1: Write failing tests** `test_defaults` (with an empty env: `max_chunk_tokens == 350`, `rerank_min_score == 0.2`, `hybrid is True`, `qdrant_url == "http://localhost:6335"`), `test_env_bool_parsing` (`HYBRID=off` → False, `RERANK=1` → True), `test_overrides_win` (`get_settings(top_k=2).top_k == 2`). Use `monkeypatch` to clear/set env.
- [ ] **Step 2:** `pytest tests/test_config.py -v` → FAIL (no module `config`).
- [ ] **Step 3:** Implement `config.py`; write the other scaffold files.
- [ ] **Step 4:** `pytest -v` → PASS. `docker compose up -d`, then `python check_setup.py` → Postgres and Qdrant OK (model/key checks may FAIL until `.env` is filled; report what printed).
- [ ] **Step 5:** Commit `feat(rag): scaffold, config and docker services`.

### Task 2: Normalize and structure-aware chunker

**Files:**
- Create: `chunking.py`
- Test: `tests/test_chunking.py`

**Interfaces:**
- Produces: `normalize(text: str) -> str`; `count_tokens(text: str) -> int` (tiktoken `cl100k_base`, encoder cached); `chunk_id(doc_id: str, section_path: str, text: str) -> str` (first 32 hex of sha256 of `f"{doc_id}\n{section_path}\n{text}"`); `@dataclass(frozen=True) Chunk(id: str, ordinal: int, section_path: str, text: str, token_count: int)`; `chunk_markdown(doc_id: str, markdown: str, max_tokens: int) -> list[Chunk]`; `embedding_text(title: str, chunk: Chunk, headers: bool) -> str` (`f"{title} > {chunk.section_path}\n\n{chunk.text}"` when headers and section_path, `f"{title}\n\n{chunk.text}"` when headers and no section path, else `chunk.text`).
- Rules (spec "Chunker"): Markdown `#`..`######` lines are headings; section_path = heading texts joined with `" > "` by level; the heading line is included at the top of the first chunk of its section; record = block (between blank lines) with ≥2 distinct `^[A-Z][\w ]{0,30}:` labels, always its own chunk; paragraphs packed while total ≤ max_tokens; an over-long block splits at `(?<=[.!?])\s+`; an over-long sentence splits by token windows of max_tokens. Ordinals are 0..n-1.

- [ ] **Step 1: Write failing tests:**
  - `test_normalize` — `"a\r\nb\t c   d\n\n\n\n\ne "` → `"a\nb c d\n\n\ne"`.
  - `test_reference_example_three_chunks` — the spec's Leave Policy / Priya record / Travel Policy text with `max_tokens=350` → 3 chunks; chunk 1 starts with `"# Leave Policy"`, chunk 2 contains all of `"Name: Priya Sharma"`, `"Role: HR Business Partner"`, `"Email: priya@acme.com"` and nothing else; chunk 3 has `section_path == "Travel Policy"`.
  - `test_nested_section_path` — `# A` / `## B` / text → section_path `"A > B"`.
  - `test_no_chunk_exceeds_limit` — 40 random paragraphs plus one 1,000-token sentence, `max_tokens=100` → every `count_tokens(c.text) <= 100`.
  - `test_heading_never_last_line` — every chunk's last non-empty line is not a heading.
  - `test_chunk_ids_stable_and_content_based` — same input twice → same IDs; changing one paragraph changes only that chunk's ID.
  - `test_embedding_text_headers` — headers on/off outputs as in Interfaces.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement `chunking.py`.
- [ ] **Step 4:** `pytest tests/test_chunking.py -v` → PASS.
- [ ] **Step 5:** Commit `feat(rag): normalize and structure-aware chunker`.

### Task 3: Connectors and parsers

**Files:**
- Create: `connectors.py`, `parsing.py`
- Test: `tests/test_parsing.py`, `tests/test_connectors.py`

**Interfaces:**
- Produces: `class PermanentError(Exception)` (in `connectors.py`; errors that must not be retried); `@dataclass RawDoc(data: bytes, filename: str, mime: str | None)`; `fetch_file(path: Path) -> RawDoc`; `fetch_url(url: str, client: httpx.Client | None = None, timeout_s: float = 15, max_bytes: int = 5_000_000) -> RawDoc` (4xx, oversize, or mime not in html/pdf/text/markdown → `PermanentError`; 5xx/timeouts propagate as normal exceptions so they retry); `fetch(kind: str, uri: str) -> RawDoc` (`file`/`text` → `fetch_file(Path(uri))`, `url` → `fetch_url(uri)`).
- `@dataclass Parsed(markdown: str, title: str, parser: str, warnings: list[str])`; `parse(raw: RawDoc) -> Parsed` choosing by extension then mime: `.pdf` → `pymupdf4llm.to_markdown` on a PyMuPDF document opened from bytes (parser `pymupdf4llm`); `.docx` → python-docx, paragraphs with style `Heading N` become `#`*N lines, tables become Markdown pipe tables (parser `python-docx`); `.html/.htm` or html mime → `trafilatura.extract(..., output_format="markdown", include_tables=True)` (parser `trafilatura`); `.md/.txt` → UTF-8 decode (`errors="replace"`, parser `text`); else `PermanentError("unsupported format: ...")`. Title = first `#` heading, else HTML `<title>`, else filename stem. Output passes through `normalize`. Fewer than 200 chars → warning `low_text`.

- [ ] **Step 1: Write failing tests** (fixtures built in the test with python-docx and PyMuPDF, no checked-in binaries): `test_parse_markdown_title`, `test_parse_docx_headings_and_table` (a `Heading 1` "Benefits" → `# Benefits`; a 2×2 table → a line containing `|`), `test_parse_pdf_text` (one page "Invoice INV-20931 total 4,200 USD" → markdown contains `INV-20931`), `test_parse_html_strips_nav` (body text kept, `<nav>` text gone, title from `<title>`), `test_low_text_warning`, `test_unsupported_format_permanent`; `test_fetch_url_404_permanent`, `test_fetch_url_too_large_permanent`, `test_fetch_url_500_retryable` (raises something that is not `PermanentError`) using `httpx.MockTransport`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement both modules.
- [ ] **Step 4:** `pytest tests/test_parsing.py tests/test_connectors.py -v` → PASS.
- [ ] **Step 5:** Commit `feat(rag): connectors and parsers`.

### Task 4: Model clients (dense, sparse, reranker, LLM) and fakes

**Files:**
- Create: `embeddings.py`, `reranker.py`, `llm.py`, `tests/fakes.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces:
  - `class DenseEmbedder(settings, client=None, cache=None)`: `.model: str`, `.dim: int`, `embed(texts: list[str]) -> list[list[float]]` (cache-first via `cache.get_many(model, keys) -> dict[str, list[float]]` and `cache.put_many(model, dict[str, list[float]])`, key = sha256 of `model + "\n" + text`; misses sent in batches of 64; order preserved; `.last_tokens: int` for cost).
  - `@dataclass Sparse(indices: list[int], values: list[float])`; `class SparseEmbedder(model_name: str)`: `embed(texts) -> list[Sparse]` (fastembed `embed`), `embed_query(text) -> Sparse` (fastembed `query_embed`).
  - `class Reranker(model_name: str)`: `score(query: str, texts: list[str]) -> list[float]` = sigmoid of fastembed `TextCrossEncoder.rerank` logits.
  - `@dataclass ChatResult(content: str, prompt_tokens: int, completion_tokens: int)`; `class LLM(settings, client=None)`: `chat(model: str, messages: list[dict], max_tokens: int = 600) -> ChatResult` (content may be a list of parts: join the text parts); `json_call(model, messages, max_tokens=400) -> tuple[dict, ChatResult]` (`response_format={"type": "json_object"}`; strip ```` ``` ```` fences; invalid JSON → `ValueError`).
  - `tests/fakes.py`: `FakeDense(dim=1536)` (deterministic: hash words into buckets, L2-normalised, so shared words give similar vectors), `FakeReranker(scores: dict[str, float] | None)` (word-overlap ratio when no mapping), `FakeLLM(replies: list[str | Exception])` (records calls), `FakeCache` (dict-backed).

- [ ] **Step 1: Write failing tests:** `test_dense_uses_cache_and_batches` (fake OpenAI client via `SimpleNamespace`; 130 texts with 10 cached → 2 API calls with 64 and 56 inputs; output order matches input), `test_llm_never_sends_temperature` (inspect the kwargs the fake client received), `test_llm_joins_content_parts` (content `[{"type":"text","text":"a"},{"type":"text","text":"b"}]` → `"ab"`), `test_json_call_strips_fences`, `test_json_call_bad_json_raises`, `test_fake_dense_similarity` (shared-word texts score higher cosine than unrelated).
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement. (`SparseEmbedder`/`Reranker` are thin wrappers; they are exercised in Task 5 integration tests and `check_setup.py`.)
- [ ] **Step 4:** `pytest tests/test_models.py -v` → PASS.
- [ ] **Step 5:** Commit `feat(rag): model clients and test fakes`.

### Task 5: Storage — Postgres repository and Qdrant vector store with ACL filter

**Files:**
- Create: `db.py`, `schema.sql`, `vectorstore.py`, `tests/conftest.py` (integration fixtures: `pg` → connection to `rag_test` with all tables truncated; `store` → `VectorStore` on collection `test_chunks_v1` / alias `test_chunks`, dropped and recreated, `dim=64`; `sparse` → real `SparseEmbedder`)
- Test: `tests/test_vectorstore_unit.py`, `tests/test_storage_integration.py`

**Interfaces:**
- Produces (`db.py`, psycopg 3 with `dict_row`, each function commits its own transaction unless a `conn.transaction()` is open):
  `connect(database_url: str) -> psycopg.Connection`; `init_schema(conn)` (runs `schema.sql`, idempotent: `CREATE TABLE IF NOT EXISTS`, tables exactly as in the spec "Storage" section; `chunks` has index on `(doc_id, ordinal)`);
  `create_source(conn, tenant_id, name, kind) -> str`; `list_sources(conn, tenant_id) -> list[dict]`; `get_source(conn, source_id) -> dict | None`;
  `create_document(conn, source_id, tenant_id, title, uri, roles) -> str` (status `pending`); `get_document(conn, doc_id) -> dict | None`; `update_document(conn, doc_id, **fields)`;
  `get_chunk_ids(conn, doc_id) -> set[str]`; `replace_chunks(conn, doc_id, chunks: list[Chunk])`; `get_chunks(conn, ids: list[str]) -> dict[str, dict]` (id → row incl. title from documents); `get_neighbours(conn, doc_id, ordinals: list[int]) -> dict[int, str]`; `delete_document_rows(conn, doc_id)`;
  `class PgEmbeddingCache(conn)` with `get_many`/`put_many` per Task 4; `save_trace(conn, trace: dict) -> str`; `get_trace(conn, trace_id) -> dict | None`.
- Produces (`vectorstore.py`): `@dataclass PointIn(chunk_id: str, dense: list[float], sparse: Sparse, payload: dict)`; `@dataclass Hit(chunk_id: str, doc_id: str, score: float)`; `point_id(chunk_id) -> str`; `acl_filter(tenant_id: str, roles: list[str], source_ids: list[str] | None = None, enforce: bool = True) -> models.Filter` (`must`: tenant_id match; if enforce: `roles` MatchAny of `roles + ["everyone"]`; if source_ids: `source_id` MatchAny); `class VectorStore(client: QdrantClient, alias: str, collection: str, dim: int)` with `ensure_collection()` (create collection + alias + payload indexes if missing), `upsert(points: list[PointIn])` (batches of 64, `chunk_id` stored in payload), `delete_chunks(chunk_ids: list[str])`, `delete_doc(doc_id)`, `set_roles(doc_id, roles)`, `search_dense(vector, flt, limit) -> list[Hit]`, `search_sparse(sparse: Sparse, flt, limit) -> list[Hit]` (both via `query_points` with `using="dense"`/`"bm25"`).

- [ ] **Step 1: Write failing tests:**
  - Unit: `test_acl_filter_shape` (roles `["hr"]` → MatchAny any=`["hr","everyone"]`; tenant condition present), `test_acl_filter_not_enforced_keeps_tenant`, `test_point_id_deterministic`.
  - Integration: `test_schema_idempotent` (init twice), `test_replace_chunks_and_neighbours`, `test_embedding_cache_roundtrip`, `test_acl_isolation` (index points for tenant A role `hr`, tenant A `everyone`, tenant B `everyone`; search as A/`["eng"]` → only the A/everyone point; as A/`["hr"]` → both A points; as B → only B), **`test_acl_filter_empty_roles_only_everyone`** (Review Focus 1), `test_delete_doc_and_set_roles`, `test_sparse_finds_exact_id` (only one point contains `INV-20931`; sparse search for it ranks that point first).
- [ ] **Step 2:** run unit tests → FAIL; `pytest -m integration tests/test_storage_integration.py` → FAIL.
- [ ] **Step 3:** Implement `schema.sql`, `db.py`, `vectorstore.py`, `conftest.py`.
- [ ] **Step 4:** `pytest -v` and `pytest -m integration -v` → PASS.
- [ ] **Step 5:** Commit `feat(rag): postgres repository and qdrant store with acl filter`.

### Task 6: Ingestion, job queue and worker

**Files:**
- Create: `ingest.py`, `jobs.py`, `worker.py`
- Test: `tests/test_jobs_unit.py`, `tests/test_ingest_integration.py`

**Interfaces:**
- Consumes: Tasks 2–5.
- Produces:
  - `jobs.py`: `backoff_seconds(attempts: int) -> int` (= `2 ** attempts`); `enqueue(conn, kind: str, doc_id: str) -> int`; `claim(conn) -> dict | None` (oldest `queued` job with `run_after <= now()` whose doc has no `running` job; sets `running`, `locked_at`, `attempts+1`; `FOR UPDATE SKIP LOCKED`); `complete(conn, job_id)`; `fail(conn, job_id, error: str, permanent: bool) -> str` (returns new status: `queued` with `run_after = now() + backoff_seconds(attempts)` or `failed` when permanent or `attempts >= max_attempts`); `reclaim_stale(conn, older_than_s: int = 600) -> int`.
  - `ingest.py`: `@dataclass IngestResult(doc_id: str, outcome: str, added: int, removed: int, kept: int)` with outcome ∈ `skipped | roles_updated | indexed`; `class Ingestor(conn, store, dense, sparse, settings)` with `process(doc_id: str) -> IngestResult` and `delete(doc_id: str)`. Algorithm (spec "Incremental update"): fetch → parse → content_hash = sha256(markdown) → skip / roles-only / full diff; zero chunks → `PermanentError("no extractable text")`; upsert new points before deleting stale ones; then `replace_chunks`; then `update_document(status="ready", content_hash, parser, warnings, chunk_count, title)`. The roles to index are read from the documents row (`documents.roles`); the hash compare also compares a stored `indexed_roles` copy (add `indexed_roles text[]` to the documents table in `schema.sql`).
  - `worker.py`: `run_once(conn, ingestor) -> bool` (claim one job; ingest/delete; on exception call `fail(..., permanent=isinstance(e, PermanentError))` and when the result is `failed` set the document `failed` with the error; returns whether a job was handled); `main()` loops `reclaim_stale` every 60 s and `run_once`, sleeping 1 s when idle; logs one line per job.

- [ ] **Step 1: Write failing tests:**
  - Unit: `test_backoff_seconds` (1→2, 2→4, 3→8).
  - Integration: `test_ingest_then_skip_unchanged` (second `process` → `skipped`, no new upserts), `test_incremental_diff` (edit one paragraph of a 5-chunk doc → `added == 1`, `removed == 1`, `kept == 4`; Qdrant point count for the doc stays 5; ordinals in Postgres are 0..4), `test_roles_only_change` (→ `roles_updated`; a search as the new role finds it, the old role does not), `test_delete_propagates` (no points, no chunk rows, no document row), **`test_process_no_text_fails`** (Review Focus 3, via `run_once`: document `failed`, error contains `no extractable text`), **`test_permanent_error_not_retried`** (Review Focus 4: URL doc with a 404 MockTransport → job `failed` after 1 attempt), `test_transient_error_retries_then_fails` (3 failures → `failed`, attempts 3), **`test_claim_skips_doc_with_running_job`** (Review Focus 5), `test_reclaim_stale`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement. `Ingestor` takes a `fetch` callable defaulting to `connectors.fetch` so tests inject the MockTransport.
- [ ] **Step 4:** `pytest -v` and `pytest -m integration -v` → PASS.
- [ ] **Step 5:** Commit `feat(rag): incremental ingestion, job queue and worker`.

### Task 7: Retrieval — hybrid search, RRF, rerank, threshold

**Files:**
- Create: `retrieval.py`, `trace.py`
- Test: `tests/test_retrieval_unit.py`, `tests/test_retrieval_integration.py`

**Interfaces:**
- Consumes: Tasks 4–5.
- Produces:
  - `trace.py`: `class Trace(tenant_id: str, request: dict)`: `stage(name: str)` context manager recording `ms` (perf_counter) into `stages[name]`; `note(stage: str, **data)`; `add_tokens(kind: str, prompt: int, completion: int)` with kind ∈ `rewrite|answer|embed`; `to_dict(settings) -> dict` (adds `latency_ms`, `cost_usd` from the PRICE_* settings).
  - `retrieval.py`: `rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]` (sorted desc, ties by first appearance); `@dataclass Candidate(chunk_id, doc_id, title, section_path, text, ordinal, dense_rank: int | None, sparse_rank: int | None, rrf: float, rerank_score: float | None)`; `class Retriever(conn, store, dense, sparse, reranker, settings)` with `retrieve(query: str, tenant_id: str, roles: list[str], source_ids: list[str] | None, trace: Trace) -> list[Candidate]`.
  - `retrieve` steps (spec "Query details" 2–6): dense ∥ sparse via `ThreadPoolExecutor(2)` (sparse skipped when `not settings.hybrid`), each `settings.candidates`, filter `acl_filter(..., enforce=settings.acl)`; RRF with `settings.rrf_k`; `db.get_chunks`; when `settings.rerank`: score the top `rerank_top_n` with `"{title} > {section_path}\n\n{text}"`, sort by score, keep `>= rerank_min_score`; when not: keep the top `top_k * 2` by RRF with `rerank_score=None`. Notes to the trace: list sizes, top 5 of each list with scores, kept count.

- [ ] **Step 1: Write failing tests:**
  - Unit: `test_rrf_reference_example` (`[["a","b","c"],["c","x","a"]]` with k=60 → `a` first with score `1/61 + 1/63`), `test_rrf_single_list_order_kept`, `test_retrieve_threshold_drops_all` (fake store/reranker with all scores 0.1 → `[]`), `test_retrieve_no_rerank_keeps_top_k_times_two`, `test_retrieve_dense_only_when_hybrid_off` (sparse search not called).
  - Integration: `test_hybrid_finds_exact_id_dense_misses` (the FakeDense does not rank the `INV-20931` chunk in the top 3, the fused list does), `test_retrieve_respects_acl` (an `hr` chunk never returned for role `eng`, even when it is the best match).
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `pytest -v` and `pytest -m integration -v` → PASS.
- [ ] **Step 5:** Commit `feat(rag): hybrid retrieval with rrf, rerank and threshold`.

### Task 8: Answering — rewrite, context builder, prompt, citation validation

**Files:**
- Create: `context.py`, `answer.py`
- Test: `tests/test_context.py`, `tests/test_answer.py`

**Interfaces:**
- Consumes: `Candidate`, `Trace` (Task 7), `LLM` (Task 4), `db.get_neighbours`, `db.save_trace`.
- Produces:
  - `context.py`: `@dataclass Block(n: int, doc_id: str, title: str, section_path: str, chunk_ids: list[str], text: str, score: float)`; `build_context(cands: list[Candidate], neighbours: Callable[[str, list[int]], dict[int, str]], settings) -> list[Block]` (per-doc cap `max_per_doc`, at most `top_k`; with `settings.neighbours`, prepend ordinal−1 and append ordinal+1 texts if not already selected and budget allows; stop adding when `count_tokens` total would pass `context_token_budget`; never clip a chunk); `order_for_prompt(blocks: list[Block]) -> list[Block]` (best first, second best last, rest in score order between; then `n` renumbered 1..len).
  - `answer.py`: `ABSTAIN_MESSAGE`; `rewrite_question(llm, settings, question: str, history: list[dict]) -> tuple[str, ChatResult | None]` (history items `{"role": "user"|"assistant", "content": str}`; only last 6 turns used; any exception or empty reply → `(question, None)`); `build_messages(question: str, blocks: list[Block]) -> list[dict]` (system prompt with the rules in spec step 8; blocks formatted `[n] {title} > {section_path}\n{text}`); `validate_citations(answer: str, n_blocks: int) -> tuple[str, list[int], int]` (returns cleaned answer, sorted unique valid numbers, invalid count; accepts `[1]`, `[1, 3]`, `[1][2]`, `[ 2 ]`; invalid numbers removed from the text); `@dataclass QueryRequest(tenant_id: str, roles: list[str], question: str, history: list[dict] = [], source_ids: list[str] | None = None)`; `class RagService(conn, retriever, llm, settings)` with `query(req: QueryRequest) -> dict` returning the spec's response shape, saving the trace.

- [ ] **Step 1: Write failing tests:**
  - `test_context_per_doc_cap` (5 candidates from one doc, `max_per_doc=3` → 3 blocks), `test_context_budget_never_clips` (each block text equals a full chunk text), `test_context_neighbours_merged` (ordinal 4 selected → its block text is chunk 3 + chunk 4 + chunk 5 in order, `chunk_ids` has 3 IDs), `test_order_for_prompt` (scores .9,.8,.7,.6 → order .9,.7,.6,.8 with n=1..4).
  - **`test_validate_citations_forms`** (Review Focus 2), `test_rewrite_skipped_without_history` (FakeLLM not called), `test_rewrite_falls_back_on_error`, `test_query_abstains_when_no_candidates` (no LLM answer call; `reason == "no_relevant_context"`), `test_query_no_valid_citations_becomes_abstain` (FakeLLM replies "Leave is 24 days." → `abstained`, reason `no_valid_citations`), `test_query_model_abstain_message` (reply exactly `ABSTAIN_MESSAGE` → `abstained`, reason `model_abstained`), `test_query_happy_path_citations` (reply "24 days [1]." → citations list has n=1 with doc title and `snippet` = first 200 chars).
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement (`RagService.query` uses a fake `Retriever` in tests).
- [ ] **Step 4:** `pytest -v` → PASS.
- [ ] **Step 5:** Commit `feat(rag): context builder, grounded answers and citation checks`.

### Task 9: HTTP API

**Files:**
- Create: `app.py`, `services.py` (`build_services(settings) -> Services` wiring connection, store, models, ingestor, retriever, rag service; models loaded once)
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: Tasks 5–8.
- Produces: `create_app(services: Services | None = None) -> FastAPI` with the endpoints in the spec "API" section. Upload: multipart `file` + form `roles` (comma-separated, default `everyone`) → saves to `UPLOAD_DIR/<doc_id>/<filename>`, `create_document`, `enqueue("ingest")`, returns `202 {doc_id, job_id}`. Text: JSON `{title, text, roles}` stored as `<doc_id>/text.md`. URL: JSON `{url, roles}`. `DELETE /documents/{id}` → enqueue `delete`, 202. `POST /query` body = `QueryRequest` fields; question over `MAX_QUESTION_CHARS` or empty → 422. A source of another tenant → 404 for uploads; for queries, `source_ids` are always intersected with the caller's tenant by the ACL filter. Run: `uvicorn app:create_app --factory --port 8501`.

- [ ] **Step 1: Write failing tests** (marked `integration`; TestClient over `Services` built from the integration fixtures plus `FakeDense`, `FakeReranker`, `FakeLLM`): `test_upload_creates_doc_and_job`, `test_query_validation_422` (empty and 4,001-char questions), `test_upload_to_other_tenant_source_404`, `test_query_returns_trace_id_and_trace_readable`, `test_health_reports_components`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `pytest -m integration tests/test_api.py -v` → PASS. Manual check: start API + worker with a real `.env`, upload `eval/corpus` later in Task 10 — for now upload one MD file with `curl`, poll `GET /jobs/{id}` to `done`, ask one question, open `GET /traces/{id}`. Report the outputs.
- [ ] **Step 5:** Commit `feat(rag): http api`.

### Task 10: Evaluation corpus and golden set

**Files:**
- Create: `eval/corpus/*` (~15 documents per spec "Evaluation harness", fictional company Northwind Labs; include long sections so chunking matters, a people directory of ≥10 records, ≥8 invoices with IDs like `INV-20931`, `salary-bands.md` with roles `hr`, `incident-2026-03.md` with roles `security`), `eval/corpus/manifest.json` (`[{file, title, roles}]`), `eval/make_binary_docs.py` (writes `it-runbook.pdf` with PyMuPDF and `travel-expense-policy.docx` with python-docx from embedded text, so their content is known), `eval/golden.jsonl`
- Test: `tests/test_golden.py`

**Interfaces:**
- Produces: golden case schema (spec): `{"id", "category", "question", "history", "roles", "answerable", "evidence": [str], "key_points": [str], "forbidden_docs": [str]}`. About 50 cases: paraphrase 12, exact_id 6, record 6, multi_turn 6, unanswerable 8, acl 6, multi_doc 6. Paraphrase questions must use different words from the evidence (e.g. "days off" vs "annual leave").

- [ ] **Step 1: Write failing tests:** `test_golden_schema` (every line parses, required keys, category in the allowed set), `test_evidence_exists_in_corpus` (every evidence string appears verbatim in the text of some corpus document after `parse` + `normalize`, including the PDF/DOCX), `test_unanswerable_have_no_evidence`, `test_acl_cases_name_restricted_docs` (each acl case's `forbidden_docs` lists a doc whose manifest roles exclude the case roles), `test_category_counts` (≥ the numbers above minus 1 each).
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Write the corpus, manifest, generator and golden set; run `python eval/make_binary_docs.py`.
- [ ] **Step 4:** `pytest tests/test_golden.py -v` → PASS.
- [ ] **Step 5:** Commit `feat(rag): eval corpus and golden set`.

### Task 11: Metrics, judge and eval runner with ablations

**Files:**
- Create: `eval/metrics.py`, `eval/judge.py`, `eval/run_eval.py`, `eval/scoreboard.py`
- Test: `tests/test_metrics.py`, `tests/test_scoreboard.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `metrics.py`: `is_relevant(text: str, evidence: list[str]) -> bool` (case-insensitive substring); `recall_at_k(rels: list[bool], k: int) -> float` (1.0 if any relevant in top k); `mrr(rels: list[bool], k: int = 10) -> float`; `ndcg(rels: list[bool], k: int = 10, n_relevant: int | None = None) -> float` (binary gains, ideal = min(n_relevant or count, k) ones); `percentile(values: list[float], p: float) -> float`.
  - `judge.py`: `judge_answer(llm, settings, question, answer, blocks, key_points) -> dict` → `{"faithfulness": float, "correctness": float}` via one `json_call` on `JUDGE_MODEL`; invalid JSON or out-of-range → `{"faithfulness": None, "correctness": None, "error": ...}` (counted, not crashing the run).
  - `run_eval.py` CLI: `--ablate` (repeatable: `hybrid|rerank|headers|rewrite|acl|neighbours`, each sets the matching setting False), `--sweep-chunk 200,350,500`, `--per-minute` (default 20 questions/min), `--limit N`, `--no-judge`. For each configuration: index key = `f"c{max_chunk_tokens}_h{int(context_headers)}"`; collection `eval_<key>_v1` / alias `eval_<key>`, tenant `eval-<key>`; ingest the manifest once per key (skip if all docs `ready` with matching hash) by calling `Ingestor.process` in-process; then run every case through `RagService.query` and record retrieval rels on the **candidates before the threshold** (trace note) plus answer metrics. ACL leak = any candidate whose `doc_id` maps to a `forbidden_docs` file. Writes `eval/results/<YYYYmmdd-HHMMSS>.json`.
  - `scoreboard.py`: `render(results: list[dict]) -> str` — a fixed-width table, one row per configuration: `config | recall@5 | MRR | nDCG@10 | faithful | correct | abstain acc | cite valid | leak rate | p50 ms | p95 ms | $/q`.

- [ ] **Step 1: Write failing tests:** `test_recall_mrr_ndcg_values` (rels `[F,T,F,T]`: recall@1=0, recall@5=1, MRR=0.5, nDCG@10 with 2 relevant = (1/log2(3) + 1/log2(5)) / (1 + 1/log2(3)) ≈ 0.651), `test_is_relevant_case_insensitive`, `test_percentile`, `test_scoreboard_columns` (header contains every column name above; None renders as `-`).
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `pytest -v` → PASS. Smoke: `python eval/run_eval.py --limit 5 --no-judge` → prints a one-row scoreboard.
- [ ] **Step 5:** Commit `feat(rag): eval metrics, judge and ablation runner`.

### Task 12: Measure, calibrate, document

**Files:**
- Create: `README.md`, `eval/results/` (git-ignored; copy the final scoreboards as text into the README)
- Modify: `config.py` and `.env.example` defaults only if calibration changes them

- [ ] **Step 1:** Full run: `python eval/run_eval.py` → record the scoreboard.
- [ ] **Step 2:** Ablations: `--ablate hybrid`, `--ablate rerank`, `--ablate headers`, `--ablate rewrite`, `--ablate acl`, `--ablate neighbours` (one row each). Chunk sweep: `--sweep-chunk 200,350,500`.
- [ ] **Step 3:** Calibrate `RERANK_MIN_SCORE`: from the full run's trace notes, list rerank scores of relevant vs irrelevant top candidates and of unanswerable questions; choose the value maximising abstention accuracy without lowering recall@5 below the full-run value. If `MAX_CHUNK_TOKENS` or the threshold change, rerun Step 1.
- [ ] **Step 4:** Compare with the spec's success criteria. Any miss: write it in the README as measured, with the likely cause; do not tune the golden set to pass.
- [ ] **Step 5:** README: what production RAG adds and why (the reference-gap table from the spec), architecture diagram (spec), how to run (docker compose, `.env`, worker, API, eval), each stage with its measured ablation delta, the chunk-sweep table, calibration notes, known limits and v2 list (spec non-goals).
- [ ] **Step 6:** `pytest -v` and `pytest -m integration -v` → PASS. Pin versions in `requirements.txt` (`pip freeze` filtered to direct deps).
- [ ] **Step 7:** Commit `docs(rag): measured results and README`.
