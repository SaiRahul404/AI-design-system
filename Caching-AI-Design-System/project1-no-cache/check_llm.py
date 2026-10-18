"""Sanity check: one real question through the LLM, with latency and token usage.

Run: .venv\\Scripts\\python check_llm.py
"""

import json
import time
from pathlib import Path

from llm import answer, get_settings

kb_path = Path(__file__).parent / "kb.json"
kb = json.loads(kb_path.read_text(encoding="utf-8")) if kb_path.exists() else {
    "refunds": "Refunds are issued to the original payment method within 30 days of delivery."
}

settings = get_settings()
print(f"Model: {settings.model}  (base URL and key loaded from .env)")
start = time.perf_counter()
result = answer("How long do I have to ask for a refund?", kb, settings=settings)
print(f"latency      : {time.perf_counter() - start:.2f}s")
print(f"tokens       : prompt {result.prompt_tokens} (provider-cached {result.cached_prompt_tokens}), "
      f"completion {result.completion_tokens}")
print(f"primary topic: {result.primary_topic}   topics: {result.topics}")
print(f"answer       : {result.answer}")
