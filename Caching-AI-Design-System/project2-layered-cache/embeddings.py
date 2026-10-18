"""Embeddings: turn a question into a vector of numbers that captures its MEANING.

Questions with similar meaning get vectors that point in similar directions,
which is what the semantic cache compares. Called directly on OpenAI
(`text-embedding-3-small`, ~$0.02 per 1M tokens) because the LiteLLM proxy
has no embedding model.
"""

import os
import threading
from pathlib import Path

import httpx
import openai
from dotenv import load_dotenv

# ONE client per process: it keeps the HTTPS connection open between calls.
# A new client per call meant a new connection per call (~20 s each on this machine's network).
_client = None
_client_lock = threading.Lock()


def _default_client(api_key: str):
    global _client
    with _client_lock:
        if _client is None:
            # Some networks stall ~10 s on IPv6 before falling back to IPv4; OPENAI_FORCE_IPV4=true skips that.
            force_ipv4 = os.getenv("OPENAI_FORCE_IPV4", "").strip().lower() in ("1", "true", "yes", "on")
            http_client = httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0")) if force_ipv4 else None
            _client = openai.OpenAI(api_key=api_key, max_retries=0, timeout=30,  # no base_url -> api.openai.com
                                    http_client=http_client)
    return _client


def embed(text: str, client=None, model: str | None = None) -> tuple[list[float], int]:
    """Return (vector, tokens used)."""
    load_dotenv(Path(__file__).parent / ".env")
    model = model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    if client is None:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing required setting: OPENAI_API_KEY (set it in .env)")
        client = _default_client(api_key)
    response = client.embeddings.create(model=model, input=text)
    return response.data[0].embedding, response.usage.total_tokens
