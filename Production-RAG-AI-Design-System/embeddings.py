"""Two kinds of vectors for every chunk and every question.

  Dense  (OpenAI text-embedding-3-small): captures meaning, so "days off" finds "annual leave".
  Sparse (BM25 via fastembed):            one weight per word, so "INV-20931" finds exactly that invoice.
                                           Qdrant applies the IDF part, so rare words count more.

Dense embeddings cost money and time, so they are cached by a hash of (model, text): re-ingesting an
unchanged chunk, or asking the same question twice, never calls the API again.
"""

import hashlib
import os
import threading
from dataclasses import dataclass

import httpx
import openai

BATCH = 64

_client = None
_client_lock = threading.Lock()


def _default_client(api_key: str, timeout_s: float):
    """ONE OpenAI client per process (keeps the HTTPS connection open). Same IPv4 fix as Event-Driven project 3."""
    global _client
    with _client_lock:
        if _client is None:
            # Some networks stall ~10 s on IPv6 before falling back to IPv4; OPENAI_FORCE_IPV4=true skips that.
            force_ipv4 = os.getenv("OPENAI_FORCE_IPV4", "").strip().lower() in ("1", "true", "yes", "on")
            http_client = httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0")) if force_ipv4 else None
            _client = openai.OpenAI(api_key=api_key, max_retries=0, timeout=timeout_s, http_client=http_client)
    return _client


def cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


class DenseEmbedder:
    def __init__(self, settings, client=None, cache=None):
        self.model = settings.embed_model
        self.dim = settings.embed_dim
        self.cache = cache
        self.last_tokens = 0
        if client is None:
            if not settings.openai_api_key:
                raise RuntimeError("Missing required setting: OPENAI_API_KEY (set it in .env)")
            client = _default_client(settings.openai_api_key, settings.llm_timeout_s)
        self.client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [cache_key(self.model, t) for t in texts]
        found = self.cache.get_many(self.model, list(set(keys))) if self.cache else {}
        missing = [(k, t) for k, t in dict(zip(keys, texts)).items() if k not in found]
        self.last_tokens = 0
        new: dict[str, list[float]] = {}
        for start in range(0, len(missing), BATCH):
            batch = missing[start:start + BATCH]
            resp = self.client.embeddings.create(model=self.model, input=[t for _, t in batch])
            for (k, _), item in zip(batch, sorted(resp.data, key=lambda d: d.index)):
                new[k] = list(item.embedding)
            usage = getattr(resp, "usage", None)
            self.last_tokens += getattr(usage, "total_tokens", 0) or 0
        if new and self.cache:
            self.cache.put_many(self.model, new)
        found.update(new)
        return [found[k] for k in keys]


@dataclass
class Sparse:
    indices: list[int]
    values: list[float]


class SparseEmbedder:
    def __init__(self, model_name: str):
        from fastembed import SparseTextEmbedding

        self.model = SparseTextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> list[Sparse]:
        return [Sparse(e.indices.tolist(), e.values.tolist()) for e in self.model.embed(texts)]

    def embed_query(self, text: str) -> Sparse:
        e = next(iter(self.model.query_embed(text)))
        return Sparse(e.indices.tolist(), e.values.tolist())
