import math

import pytest

from eval.judge import judge_answer
from eval.metrics import coverage_at_k, is_relevant, mrr, ndcg, percentile, recall_at_k
from config import get_settings
from tests.fakes import FakeLLM

R = [False, True, False, True]


def test_recall_mrr_ndcg_values():
    assert recall_at_k(R, 1) == 0.0
    assert recall_at_k(R, 5) == 1.0
    assert mrr(R) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg(R, 10, n_relevant=2) == pytest.approx(expected)
    assert expected == pytest.approx(0.651, abs=1e-3)
    assert ndcg([False, False], 10) == 0.0


def test_is_relevant_case_and_whitespace_insensitive():
    assert is_relevant("Invoice ID:\n  inv-20931\nVendor", ["Invoice ID: INV-20931"])
    assert not is_relevant("Invoice ID: INV-20932", ["Invoice ID: INV-20931"])


def test_coverage_at_k_counts_each_evidence():
    texts = ["within 1 hour by calling", "unrelated", "Role: IT Support Lead"]
    assert coverage_at_k(texts, ["within 1 hour", "Role: IT Support Lead"], 5) == 1.0
    assert coverage_at_k(texts, ["within 1 hour", "Role: IT Support Lead"], 2) == 0.5


def test_percentile():
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([5], 95) == 5
    assert percentile([], 50) is None


def test_judge_parses_scores():
    llm = FakeLLM(['{"faithfulness": 1.0, "correctness": 0.5, "reason": "one key point missing"}'])
    out = judge_answer(llm, get_settings(), "q", "a [1]", ["excerpt"], ["k1", "k2"])
    assert out == {"faithfulness": 1.0, "correctness": 0.5}
    assert "excerpt" in llm.calls[0]["messages"][-1]["content"]


def test_judge_bad_output_is_recorded_not_raised():
    out = judge_answer(FakeLLM(['{"faithfulness": 3, "correctness": 0.5}']), get_settings(), "q", "a", [], [])
    assert out["faithfulness"] is None and out["correctness"] is None and "error" in out
    out = judge_answer(FakeLLM(["not json"]), get_settings(), "q", "a", [], [])
    assert out["faithfulness"] is None and "error" in out
