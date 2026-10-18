"""Scoreboard: turn load-test results into comparable numbers.

IDENTICAL in project1 and project2 so the two scoreboards line up.
"""

import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class AskResult:
    source: str  # "llm" | "exact" | "semantic"
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    embedding_tokens: int = 0
    embedding_calls: int = 0
    wrong: bool = False       # served answer's primary_topic != the question's expected topic
    error: bool = False       # request failed (non-200)
    cache_error: bool = False  # cache/embedding failed and the app fell back to the LLM


@dataclass
class Prices:
    input_per_1m: float
    output_per_1m: float
    embed_per_1m: float


def prices_from_env() -> Prices:
    load_dotenv(Path(__file__).parent / ".env")
    return Prices(
        input_per_1m=float(os.getenv("PRICE_INPUT_PER_1M", "1.25")),
        output_per_1m=float(os.getenv("PRICE_OUTPUT_PER_1M", "10.00")),
        embed_per_1m=float(os.getenv("PRICE_EMBED_PER_1M", "0.02")),
    )


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(p / 100 * len(ordered)), 1) - 1]


def summarize(results: list[AskResult], wall_time_s: float, prices: Prices) -> dict:
    ok = [r for r in results if not r.error]

    def count(source):
        return sum(1 for r in ok if r.source == source)

    def latencies(source=None):
        return [r.latency_s for r in ok if source is None or r.source == source]

    def total(field):
        return sum(getattr(r, field) for r in results)

    prompt, completion, embedding = total("prompt_tokens"), total("completion_tokens"), total("embedding_tokens")
    hits = count("exact") + count("semantic")
    return {
        "requests": len(results),
        "llm": count("llm"),
        "exact": count("exact"),
        "semantic": count("semantic"),
        "errors": len(results) - len(ok),
        "hit_rate": hits / len(ok) if ok else None,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_prompt_tokens": total("cached_prompt_tokens"),
        "embedding_calls": total("embedding_calls"),
        "embedding_tokens": embedding,
        "cost_usd": (prompt * prices.input_per_1m + completion * prices.output_per_1m
                     + embedding * prices.embed_per_1m) / 1_000_000,
        "p50_s": percentile(latencies(), 50),
        "p95_s": percentile(latencies(), 95),
        "p50_llm_s": percentile(latencies("llm"), 50),
        "p50_exact_s": percentile(latencies("exact"), 50),
        "p50_semantic_s": percentile(latencies("semantic"), 50),
        "wrong": sum(1 for r in ok if r.wrong),
        "cache_errors": sum(1 for r in results if r.cache_error),
        "wall_time_s": wall_time_s,
    }


ROWS = [
    ("requests", "requests", "int"),
    ("answered by LLM", "llm", "int"),
    ("answered by exact cache", "exact", "int"),
    ("answered by semantic cache", "semantic", "int"),
    ("failed requests", "errors", "int"),
    ("cache hit rate", "hit_rate", "pct"),
    ("LLM prompt tokens", "prompt_tokens", "int"),
    ("  of which provider-cached", "cached_prompt_tokens", "int"),
    ("LLM completion tokens", "completion_tokens", "int"),
    ("embedding calls", "embedding_calls", "int"),
    ("embedding tokens", "embedding_tokens", "int"),
    ("estimated cost", "cost_usd", "usd"),
    ("latency p50 (s)", "p50_s", "sec"),
    ("latency p95 (s)", "p95_s", "sec"),
    ("latency p50 llm (s)", "p50_llm_s", "sec"),
    ("latency p50 exact (s)", "p50_exact_s", "sec"),
    ("latency p50 semantic (s)", "p50_semantic_s", "sec"),
    ("WRONG answers", "wrong", "int"),
    ("cache errors (fell back)", "cache_errors", "int"),
    ("total wall time (s)", "wall_time_s", "sec"),
]


def format_scoreboard(title: str, stats: dict) -> str:
    lines = ["", f"=== {title} SCOREBOARD ===".center(44), "-" * 44]
    for label, key, kind in ROWS:
        value = stats.get(key)
        if value is None:
            shown = "-"
        elif kind == "pct":
            shown = f"{value:.0%}"
        elif kind == "usd":
            shown = f"${value:.4f}"
        elif kind == "sec":
            shown = f"{value:.3f}"
        else:
            shown = str(value)
        lines.append(f"{label:<30}{shown:>14}")
    lines.append("-" * 44)
    return "\n".join(lines)
