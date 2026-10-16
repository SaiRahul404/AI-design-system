from scoreboard import RequestResult, format_scoreboard, percentile, summarize_results


def test_percentile_nearest_rank():
    values = [float(v) for v in range(1, 11)]

    assert percentile(values, 50) == 5.0
    assert percentile(values, 95) == 10.0
    assert percentile([], 50) is None


def test_summarize_results_sync_counts():
    results = [
        RequestResult("ok", 1.0),
        RequestResult("ok", 2.0),
        RequestResult("ok", 3.0),
        RequestResult("error", 0.5),
        RequestResult("timeout", None),
    ]

    stats = summarize_results(results, wall_time_s=4.0)

    assert stats["sent"] == 5
    assert stats["succeeded"] == 3
    assert stats["failed"] == 1
    assert stats["timed_out"] == 1
    assert stats["lost"] == 2
    assert stats["p50_s"] == 2.0


def test_format_scoreboard_shows_dash_for_none():
    stats = summarize_results([RequestResult("ok", 1.0)], wall_time_s=1.0)

    table = format_scoreboard("SYNC", stats)

    assert "SYNC" in table
    accept_line = next(line for line in table.splitlines() if "accept p50" in line)
    assert accept_line.rstrip().endswith("-")


def test_summarize_results_event_counts():
    results = [RequestResult("ok", 2.0, accept_latency_s=0.01) for _ in range(3)]
    results.append(RequestResult("failed_dlq", None, accept_latency_s=0.01))

    stats = summarize_results(results, wall_time_s=5.0)

    assert stats["dead_lettered"] == 1
    assert stats["lost"] == 0
    assert stats["accept_p50_s"] == 0.01
