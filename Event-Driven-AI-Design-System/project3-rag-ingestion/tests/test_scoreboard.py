from scoreboard import format_scoreboard, summarize

START = 1000.0


def test_summarize_stage_times():
    docs = [
        {"status": "searchable", "extract_done_at": "1000.1", "embed_done_at": "1004.0", "index_done_at": "1004.1"},
        {"status": "searchable", "extract_done_at": "1000.2", "embed_done_at": "1009.96", "index_done_at": "1010.0"},
    ]
    s = summarize(docs, START, accepted_in_s=0.4)
    assert s == {"total": 2, "accepted_in_s": 0.4, "extract_s": 0.2, "embed_s": 10.0, "index_s": 10.0,
                 "searchable": 2, "failed": 0}


def test_summarize_counts_failed_and_handles_missing_stages():
    docs = [
        {"status": "failed"},
        {"status": "failed", "extract_done_at": "1000.5"},
    ]
    s = summarize(docs, START, accepted_in_s=0.1)
    assert s["failed"] == 2
    assert s["searchable"] == 0
    assert s["extract_s"] == 0.5
    assert s["embed_s"] is None and s["index_s"] is None


def test_format_scoreboard_shows_dash_for_none():
    text = format_scoreboard({"total": 1, "accepted_in_s": 0.1, "extract_s": 0.5, "embed_s": None, "index_s": None,
                              "searchable": 0, "failed": 1})
    assert "-" in text.splitlines()[[i for i, line in enumerate(text.splitlines()) if "embed" in line][0]]
    assert "failed" in text
