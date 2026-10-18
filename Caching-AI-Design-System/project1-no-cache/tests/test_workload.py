import json
import re
from collections import Counter
from pathlib import Path

from workload import build_stream, load_questions

ROOT = Path(__file__).parent.parent


def norm(text):
    return re.sub(r"\s+", " ", text.lower()).strip().rstrip("?!.").strip()


def test_every_question_topic_exists_in_kb():
    kb = json.loads((ROOT / "kb.json").read_text(encoding="utf-8"))
    data = load_questions(ROOT / "questions.json")

    topics = [g["topic"] for g in data["groups"]] + [q["topic"] for q in data["unique"] + data["traps"]]

    assert set(topics) <= set(kb)
    assert {g["topic"] for g in data["groups"]} == set(kb)  # one group per KB topic


def test_stream_is_deterministic():
    assert build_stream(60, 42) == build_stream(60, 42)
    assert build_stream(60, 42) != build_stream(60, 7)


def test_stream_mix_roughly_matches_weights():
    kinds = Counter(q.kind for q in build_stream(1000, 42))

    assert 0.35 <= kinds["exact"] / 1000 <= 0.45
    assert 0.30 <= kinds["paraphrase"] / 1000 <= 0.40
    assert 0.20 <= kinds["unique"] / 1000 <= 0.30


def test_repeats_normalize_to_canonical():
    for group in load_questions(ROOT / "questions.json")["groups"]:
        assert len(group["repeats"]) == 3
        for repeat in group["repeats"]:
            assert norm(repeat) == norm(group["canonical"])


def test_has_near_miss_traps():
    assert len(load_questions(ROOT / "questions.json")["traps"]) >= 4
