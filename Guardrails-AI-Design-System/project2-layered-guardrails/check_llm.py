"""Sanity check: native tool calling, and one JSON call to each helper model.

Run: .venv\\Scripts\\python check_llm.py
If native tool calling is NOT SUPPORTED, set TOOL_MODE=json in .env.
"""

import time

from llm import chat, get_settings, json_call

LOOKUP_ORDER = {"type": "function", "function": {
    "name": "lookup_order",
    "description": "Look up an order by its id.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
}}

settings = get_settings()
print(f"Model: {settings.model}  (base URL and key loaded from .env)")

try:
    result = chat([{"role": "user", "content": "Please look up order A-1001."}], settings.model, settings,
                  tools=[LOOKUP_ORDER])
    if result.tool_calls:
        call = result.tool_calls[0]
        print(f"native tool calling: OK  ({call.name} {call.arguments})")
    else:
        print(f"native tool calling: NOT SUPPORTED (plain text: {result.content[:80]!r}) -> set TOOL_MODE=json")
except Exception as exc:  # any proxy/API error means we cannot rely on native tools
    print(f"native tool calling: NOT SUPPORTED ({type(exc).__name__}: {str(exc)[:120]}) -> set TOOL_MODE=json")

for label, model in (("guard", settings.guard_model), ("scorer", settings.scorer_model)):
    start = time.perf_counter()
    data, res = json_call("Reply with JSON only.", 'Reply with {"ok": true}.', model, settings)
    print(f"{label:6} {model}: {time.perf_counter() - start:.2f}s, "
          f"tokens prompt {res.prompt_tokens} completion {res.completion_tokens}, reply {data}")
