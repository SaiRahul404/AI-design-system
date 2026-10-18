"""Embeddings: turn a question into a vector of numbers that captures its MEANING.

Questions with similar meaning get vectors that point in similar directions,
which is what the semantic cache compares. Called directly on OpenAI
(`text-embedding-3-small`, ~$0.02 per 1M tokens) because the LiteLLM proxy
has no embedding model.
"""

import os
from pathlib import Path

import openai
from dotenv import load_dotenv


def embed(text: str, client=None, model: str | None = None) -> tuple[list[float], int]:
    """Return (vector, tokens used)."""
    load_dotenv(Path(__file__).parent / ".env")
    model = model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    if client is None:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing required setting: OPENAI_API_KEY (set it in .env)")
        client = openai.OpenAI(api_key=api_key, max_retries=0, timeout=10)  # no base_url -> api.openai.com
    response = client.embeddings.create(model=model, input=text)
    return response.data[0].embedding, response.usage.total_tokens
