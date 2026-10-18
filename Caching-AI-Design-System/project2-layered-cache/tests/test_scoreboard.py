import pytest

from scoreboard import AskResult, Prices, format_scoreboard, percentile, summarize

PRICES = Prices(input_per_1m=1.25, output_per_1m=10.0, embed_per_1m=0.02)


def test_percentile_nearest_rank():
    values = [float(v) for v in range(1, 11)]

    assert percentile(values, 50) == 5.0
    assert percentile(values, 95) == 10.0
    assert percentile([], 50) is None


def test_summarize_counts_sources_and_hit_rate():
    results = [
        AskResult("llm", 2.0), AskResult("llm", 2.0),
        AskResult("exact", 0.01), AskResult("semantic", 0.3),
        AskResult("llm", 0.0, error=True),
    ]

    stats = summarize(results, wall_time_s=5.0, prices=PRICES)

    assert (stats["requests"], stats["llm"], stats["exact"], stats["semantic"], stats["errors"]) == (5, 2, 1, 1, 1)
    assert stats["hit_rate"] == 0.5


def test_summarize_cost():
    results = [AskResult("llm", 1.0, prompt_tokens=1_000_000, completion_tokens=100_000,
                         embedding_tokens=1_000_000, embedding_calls=1)]

    stats = summarize(results, wall_time_s=1.0, prices=PRICES)

    assert stats["cost_usd"] == pytest.approx(2.27)


def test_summarize_counts_wrong():
    results = [AskResult("llm", 1.0, wrong=True), AskResult("semantic", 0.2, wrong=True), AskResult("exact", 0.0)]

    assert summarize(results, wall_time_s=1.0, prices=PRICES)["wrong"] == 2


def test_format_scoreboard_dash_for_none():
    stats = summarize([AskResult("llm", 1.0)], wall_time_s=1.0, prices=PRICES)

    table = format_scoreboard("NO CACHE", stats)

    assert "NO CACHE" in table
    line = next(row for row in table.splitlines() if "latency p50 exact" in row)
    assert line.rstrip().endswith("-")
