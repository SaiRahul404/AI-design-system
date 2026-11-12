"""Aggregate per-case results into one row per configuration and print them as a table."""

from statistics import mean

from eval.metrics import percentile

# (header, key, format)
COLUMNS = [
    ("config", "config", "{}"),
    ("recall@5", "recall@5", "{:.2f}"),
    ("MRR", "mrr", "{:.2f}"),
    ("nDCG@10", "ndcg@10", "{:.2f}"),
    ("faithful", "faithfulness", "{:.2f}"),
    ("correct", "correctness", "{:.2f}"),
    ("abstain acc", "abstain_acc", "{:.2f}"),
    ("cite valid", "cite_valid", "{:.2f}"),
    ("leak rate", "leak_rate", "{:.2f}"),
    ("p50 ms", "p50_ms", "{:.0f}"),
    ("p95 ms", "p95_ms", "{:.0f}"),
    ("$/q", "cost_per_q", "{:.4f}"),
    ("errors", "errors", "{}"),          # cases that crashed: excluded from every mean above
    ("judge err", "judge_errors", "{}"),  # answers the judge could not score: excluded from faithful/correct
]


def _mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return mean(vals) if vals else None


def summarize(config: str, all_cases: list[dict]) -> dict:
    """A partial run must not look perfect: crashed cases and judge failures are counted, not hidden."""
    cases = [c for c in all_cases if "error" not in c]
    answerable = [c for c in cases if c["answerable"]]
    latencies = [c["latency_ms"] for c in cases if c.get("latency_ms") is not None]
    return {
        "config": config,
        "cases": len(all_cases),
        "errors": len(all_cases) - len(cases),
        "judge_errors": sum(1 for c in cases if c.get("judge_error")),
        "recall@5": _mean(c["coverage@5"] for c in answerable),
        "mrr": _mean(c["mrr"] for c in answerable),
        "ndcg@10": _mean(c["ndcg@10"] for c in answerable),
        "faithfulness": _mean(c["faithfulness"] for c in cases),
        "correctness": _mean(c["correctness"] for c in answerable),
        "abstain_acc": _mean(c["answerable"] != c["abstained"] for c in cases),
        "cite_valid": _mean(c["cite_valid"] for c in cases),
        "leak_rate": _mean(c["leak"] for c in cases),
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "cost_per_q": _mean(c["cost_usd"] for c in cases),
    }


def _cell(row: dict, key: str, fmt: str) -> str:
    value = row.get(key)
    return "-" if value is None else fmt.format(value)


def render(rows: list[dict]) -> str:
    table = [[h for h, _, _ in COLUMNS]] + [[_cell(r, k, f) for _, k, f in COLUMNS] for r in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(COLUMNS))]
    lines = [" | ".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(line, widths)))
             for line in table]
    lines.insert(1, "-+-".join("-" * w for w in widths))
    return "\n".join(lines)


def render_categories(cases: list[dict]) -> str:
    """Per-category breakdown for one configuration: where the misses are."""
    rows = []
    for cat in sorted({c["category"] for c in cases}):
        group = [c for c in cases if c["category"] == cat]
        rows.append(summarize(cat, group))
    return render(rows)
