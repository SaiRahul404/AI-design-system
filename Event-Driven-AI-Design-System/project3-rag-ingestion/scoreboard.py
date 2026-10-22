"""Scoreboard math for ingest.py: how long until each stage had finished every document."""

STAGES = ("extract", "embed", "index")


def summarize(docs: list[dict], start: float, accepted_in_s: float) -> dict:
    summary = {"total": len(docs), "accepted_in_s": accepted_in_s}
    for stage in STAGES:
        times = [float(d[f"{stage}_done_at"]) for d in docs if d.get(f"{stage}_done_at")]
        summary[f"{stage}_s"] = round(max(times) - start, 1) if times else None
    summary["searchable"] = sum(d.get("status") == "searchable" for d in docs)
    summary["failed"] = sum(d.get("status") == "failed" for d in docs)
    return summary


def format_scoreboard(summary: dict) -> str:
    def seconds(value):
        return "-" if value is None else f"{value:.1f} s"

    rows = [
        ("documents sent", str(summary["total"])),
        ("all accepted in", seconds(summary["accepted_in_s"])),
        ("extract finished all at", seconds(summary["extract_s"])),
        ("embed finished all at", seconds(summary["embed_s"])),
        ("index finished all at", seconds(summary["index_s"])),
        ("ready to search", str(summary["searchable"])),
        ("failed (dead-lettered)", str(summary["failed"])),
    ]
    width = max(len(label) for label, _ in rows)
    lines = ["=" * (width + 12), *(f"{label:<{width}}  {value:>8}" for label, value in rows), "=" * (width + 12)]
    return "\n".join(lines)
