"""All settings in one place, read from the environment (and .env next to this file).

Every pipeline knob and every stage switch lives here, so the eval harness can run
ablations with `get_settings().replace(hybrid=False)` instead of editing code.
"""

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

from dotenv import load_dotenv

_TRUE = {"1", "true", "yes", "on"}
# Never read from the environment: a stray ACL=false in .env must not turn off role filtering in
# production. Only code can override these (the eval ablation runner uses settings.replace(acl=False)).
_CODE_ONLY = {"acl"}


@dataclass(frozen=True)
class Settings:
    # infrastructure
    database_url: str = "postgresql://rag:rag@localhost:5440/rag"
    test_database_url: str = "postgresql://rag:rag@localhost:5440/rag_test"
    qdrant_url: str = "http://localhost:6335"
    collection_alias: str = "chunks"
    collection_name: str = "chunks_v1"
    upload_dir: str = "data/uploads"

    # embeddings (OpenAI direct)
    openai_api_key: str = ""
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 1536

    # chat (LiteLLM)
    litellm_base_url: str = ""
    litellm_api_key: str = ""
    answer_model: str = "gpt-5.6-terra"
    rewrite_model: str = "gpt-5.6-luna"
    judge_model: str = "gpt-5.6-sol"
    llm_timeout_s: float = 30.0

    # local models
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # pipeline knobs
    max_chunk_tokens: int = 350
    context_headers: bool = True
    candidates: int = 30
    rrf_k: int = 60
    rerank_top_n: int = 30
    rerank_min_score: float = 0.0  # calibrated: see README "Calibration"
    top_k: int = 6
    max_per_doc: int = 3
    neighbours: bool = True
    context_token_budget: int = 3000
    max_question_chars: int = 4000

    # stage switches (ablations)
    hybrid: bool = True
    rerank: bool = True
    rewrite: bool = True
    acl: bool = True

    # cost estimate, USD per million tokens
    price_answer_in_per_m: float = 0.0
    price_answer_out_per_m: float = 0.0
    price_embed_per_m: float = 0.02

    def replace(self, **changes) -> "Settings":
        return replace(self, **changes)


def _load_env_file() -> None:
    load_dotenv(Path(__file__).parent / ".env")


def _convert(raw: str, kind: type):
    raw = raw.strip()
    if kind is bool:
        return raw.lower() in _TRUE
    if kind is int:
        return int(raw)
    if kind is float:
        return float(raw)
    return raw


def get_settings(**overrides) -> Settings:
    """Defaults, then environment variables (UPPER_CASE field names), then overrides."""
    _load_env_file()
    values = {}
    for f in fields(Settings):
        if f.name in _CODE_ONLY:
            continue
        raw = os.getenv(f.name.upper())
        if raw is not None and raw.strip() != "":
            kind = type(f.default)
            values[f.name] = _convert(raw, kind)
    values.update(overrides)
    return Settings(**values)
