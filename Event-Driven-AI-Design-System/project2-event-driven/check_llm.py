"""Sanity check: can we reach the LLM, and how long does one call take?

Run: .venv\\Scripts\\python check_llm.py
"""

import time

from llm import get_settings, summarize

TEXT = (
    "Event-driven systems decouple producers from consumers using a message broker. "
    "Producers publish events and move on; consumers process them at their own pace."
)

settings = get_settings()
print(f"Model: {settings.model}  (base URL and key loaded from .env)")
for i in range(1, 4):
    start = time.perf_counter()
    summary = summarize(TEXT, settings=settings)
    print(f"call {i}: {time.perf_counter() - start:.2f}s  ->  {summary}")
