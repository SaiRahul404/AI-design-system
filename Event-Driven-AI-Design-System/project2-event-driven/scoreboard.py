"""Scoreboard: turn load-test results into comparable numbers.

IDENTICAL in project1 and project2 so the two scoreboards line up.
"""

import math
from dataclasses import dataclass


@dataclass
class RequestResult:
    outcome: str  # "ok" | "error" | "timeout" | "failed_dlq" | "lost"
    latency_s: float | None
    accept_latency_s: float | None = None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def summarize_results(results: list[RequestResult], wall_time_s: float) -> dict:
    def count(outcome):
        return sum(1 for r in results if r.outcome == outcome)

    ok_latencies = [r.latency_s for r in results if r.outcome == "ok" and r.latency_s is not None]
    accept = [r.accept_latency_s for r in results if r.accept_latency_s is not None]
    return {
        "sent": len(results),
        "succeeded": count("ok"),
        "failed": count("error"),
        "timed_out": count("timeout"),
        "dead_lettered": count("failed_dlq"),
        # Lost = the work is gone with no record anywhere (errors, timeouts, vanished jobs).
        # Dead-lettered jobs are NOT lost: they are parked for inspection/replay.
        "lost": count("error") + count("timeout") + count("lost"),
        "p50_s": percentile(ok_latencies, 50),
        "p95_s": percentile(ok_latencies, 95),
        "accept_p50_s": percentile(accept, 50),
        "accept_p95_s": percentile(accept, 95),
        "wall_time_s": wall_time_s,
    }


ROWS = [
    ("requests sent", "sent"),
    ("succeeded", "succeeded"),
    ("failed (error)", "failed"),
    ("timed out", "timed_out"),
    ("dead-lettered (kept)", "dead_lettered"),
    ("LOST (no record)", "lost"),
    ("latency p50 (s)", "p50_s"),
    ("latency p95 (s)", "p95_s"),
    ("accept p50 (s)", "accept_p50_s"),
    ("accept p95 (s)", "accept_p95_s"),
    ("total wall time (s)", "wall_time_s"),
]


def format_scoreboard(title: str, stats: dict) -> str:
    lines = ["", f"=== {title} SCOREBOARD ===".center(38), "-" * 38]
    for label, key in ROWS:
        value = stats.get(key)
        if value is None:
            shown = "-"
        elif isinstance(value, float):
            shown = f"{value:.3f}"
        else:
            shown = str(value)
        lines.append(f"{label:<26}{shown:>12}")
    lines.append("-" * 38)
    return "\n".join(lines)
