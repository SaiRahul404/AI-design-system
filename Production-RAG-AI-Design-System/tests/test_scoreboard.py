from eval.scoreboard import COLUMNS, render, summarize

ROW = {"config": "full", "recall@5": 0.95, "mrr": 0.81, "ndcg@10": 0.84, "faithfulness": 0.97, "correctness": 0.9,
       "abstain_acc": 0.96, "cite_valid": 1.0, "leak_rate": 0.0, "p50_ms": 1830, "p95_ms": 4100, "cost_per_q": 0.0012}


def test_scoreboard_columns():
    out = render([ROW, {**ROW, "config": "no-rerank", "faithfulness": None}])
    header = out.splitlines()[0]
    for name in ("config", "recall@5", "MRR", "nDCG@10", "faithful", "correct", "abstain acc", "cite valid",
                 "leak rate", "p50 ms", "p95 ms", "$/q", "errors", "judge err"):
        assert name in header
    assert len(COLUMNS) == 14
    assert "no-rerank" in out and " - " in out.splitlines()[-1] + " "


def test_summarize_aggregates_cases():
    cases = [
        {"category": "paraphrase", "answerable": True, "coverage@5": 1.0, "mrr": 1.0, "ndcg@10": 1.0, "abstained": False,
         "faithfulness": 1.0, "correctness": 1.0, "cite_valid": True, "leak": False, "latency_ms": 100, "cost_usd": 0.001},
        {"category": "unanswerable", "answerable": False, "coverage@5": None, "mrr": None, "ndcg@10": None,
         "abstained": True, "faithfulness": None, "correctness": None, "cite_valid": None, "leak": False,
         "latency_ms": 300, "cost_usd": 0.0},
        {"category": "acl", "answerable": False, "coverage@5": None, "mrr": None, "ndcg@10": None, "abstained": False,
         "faithfulness": 0.5, "correctness": None, "cite_valid": True, "leak": True, "latency_ms": 200, "cost_usd": 0.002},
    ]
    row = summarize("full", cases)
    assert row["recall@5"] == 1.0 and row["abstain_acc"] == 2 / 3
    assert row["leak_rate"] == 1 / 3 and row["faithfulness"] == 0.75
    assert row["p50_ms"] == 200 and row["cost_per_q"] == 0.001


def test_summarize_counts_errors_and_excludes_them():
    ok = {"category": "paraphrase", "answerable": True, "coverage@5": 1.0, "mrr": 1.0, "ndcg@10": 1.0,
          "abstained": False, "faithfulness": None, "correctness": None, "cite_valid": True, "leak": False,
          "latency_ms": 100, "cost_usd": 0.0, "judge_error": "ValueError: bad json"}
    errored = {"id": "p02", "category": "paraphrase", "answerable": True, "error": "APIConnectionError"}
    row = summarize("full", [ok, errored])
    assert row["errors"] == 1 and row["judge_errors"] == 1
    assert row["cases"] == 2 and row["recall@5"] == 1.0
    assert "1" in render([row]).splitlines()[-1]
