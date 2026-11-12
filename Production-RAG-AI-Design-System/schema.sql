-- Postgres is the source of truth for text and state. Qdrant only holds vectors + filter fields.
-- Idempotent: safe to run on every start.

CREATE TABLE IF NOT EXISTS sources (
    id          text PRIMARY KEY DEFAULT gen_random_uuid()::text,
    tenant_id   text NOT NULL,
    name        text NOT NULL,
    kind        text NOT NULL CHECK (kind IN ('file', 'url', 'text')),
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS sources_tenant ON sources (tenant_id);

CREATE TABLE IF NOT EXISTS documents (
    id             text PRIMARY KEY DEFAULT gen_random_uuid()::text,
    source_id      text NOT NULL REFERENCES sources (id) ON DELETE CASCADE,
    tenant_id      text NOT NULL,
    title          text NOT NULL DEFAULT '',
    uri            text NOT NULL,
    roles          text[] NOT NULL DEFAULT '{everyone}',
    indexed_roles  text[],                 -- roles currently written to Qdrant (detects roles-only changes)
    content_hash   text,                   -- sha256 of the parsed Markdown (detects unchanged re-uploads)
    parser         text,
    warnings       jsonb NOT NULL DEFAULT '[]',
    status         text NOT NULL DEFAULT 'pending'
                   CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
    error          text,
    chunk_count    int NOT NULL DEFAULT 0,
    updated_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS documents_source ON documents (source_id);

CREATE TABLE IF NOT EXISTS chunks (
    id           text PRIMARY KEY,         -- content hash: unchanged chunks keep their id
    doc_id       text NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ordinal      int NOT NULL,
    section_path text NOT NULL DEFAULT '',
    text         text NOT NULL,
    token_count  int NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc_ordinal ON chunks (doc_id, ordinal);

CREATE TABLE IF NOT EXISTS jobs (
    id            bigserial PRIMARY KEY,
    kind          text NOT NULL CHECK (kind IN ('ingest', 'delete')),
    doc_id        text NOT NULL,           -- no FK: a delete job outlives its document row
    status        text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts      int NOT NULL DEFAULT 0,
    max_attempts  int NOT NULL DEFAULT 3,
    last_error    text,
    run_after     timestamptz NOT NULL DEFAULT now(),
    locked_at     timestamptz,
    created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS jobs_claim ON jobs (status, run_after);

CREATE TABLE IF NOT EXISTS embedding_cache (
    key     text PRIMARY KEY,              -- sha256(model + text)
    model   text NOT NULL,
    vector  real[] NOT NULL
);

CREATE TABLE IF NOT EXISTS traces (
    id          text PRIMARY KEY DEFAULT gen_random_uuid()::text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    tenant_id   text NOT NULL,
    request     jsonb NOT NULL,
    stages      jsonb NOT NULL,
    response    jsonb NOT NULL,
    latency_ms  int NOT NULL,
    cost_usd    double precision NOT NULL DEFAULT 0
);

-- v1.1 (review fixes): jobs are scoped to a tenant; documents have a stable name per source so a
-- re-upload of the same file / URL / text title updates the document instead of duplicating it.
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS tenant_id text;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS name text;
CREATE INDEX IF NOT EXISTS documents_source_name ON documents (source_id, name);
