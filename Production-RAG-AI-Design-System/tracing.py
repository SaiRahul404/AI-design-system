"""Per-query trace: how long each stage took, what it saw, how many tokens it used, what it cost.

A wrong answer can then be traced to its cause: the right chunk was never found (search), was found but
ranked low (fuse/rerank), was dropped by the threshold, or was in the prompt and the model ignored it.
(Named tracing.py, not trace.py, so it does not shadow Python's built-in `trace` module.)
"""

import time
from contextlib import contextmanager


class Trace:
    def __init__(self, tenant_id: str, request: dict):
        self.tenant_id = tenant_id
        self.request = request
        self.stages: dict[str, dict] = {}
        self.tokens: dict[str, dict[str, int]] = {}
        self._start = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.stages.setdefault(name, {})["ms"] = round((time.perf_counter() - started) * 1000, 1)

    def note(self, stage: str, **data) -> None:
        self.stages.setdefault(stage, {}).update(data)

    def add_tokens(self, kind: str, prompt: int, completion: int) -> None:
        t = self.tokens.setdefault(kind, {"prompt": 0, "completion": 0})
        t["prompt"] += prompt
        t["completion"] += completion

    def cost_usd(self, settings) -> float:
        cost = 0.0
        for kind, t in self.tokens.items():
            if kind == "embed":
                cost += t["prompt"] * settings.price_embed_per_m / 1e6
            else:  # rewrite and answer are both chat calls
                cost += t["prompt"] * settings.price_answer_in_per_m / 1e6
                cost += t["completion"] * settings.price_answer_out_per_m / 1e6
        return cost

    def to_dict(self, settings, response: dict) -> dict:
        return {
            "tenant_id": self.tenant_id,
            "request": self.request,
            "stages": {**self.stages, "tokens": self.tokens},
            "response": response,
            "latency_ms": round((time.perf_counter() - self._start) * 1000),
            "cost_usd": self.cost_usd(settings),
        }
