"""The eval set must be trustworthy before any number from it means anything."""

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from connectors import RawDoc
from parsing import parse

EVAL = Path(__file__).parent.parent / "eval"
CATEGORIES = {"paraphrase": 12, "exact_id": 6, "record": 6, "multi_turn": 6, "unanswerable": 8, "acl": 6, "multi_doc": 6}
KEYS = {"id", "category", "question", "history", "roles", "answerable", "evidence", "key_points", "forbidden_docs"}


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


@lru_cache(maxsize=1)
def _manifest() -> dict[str, dict]:
    return {d["file"]: d for d in json.loads((EVAL / "corpus" / "manifest.json").read_text(encoding="utf-8"))}


@lru_cache(maxsize=1)
def _corpus_text() -> dict[str, str]:
    out = {}
    for name in _manifest():
        path = EVAL / "corpus" / name
        out[name] = _squash(parse(RawDoc(path.read_bytes(), name, None)).markdown)
    return out


def _cases() -> list[dict]:
    lines = (EVAL / "golden.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_manifest_files_exist():
    assert len(_manifest()) >= 15
    for name in _manifest():
        assert (EVAL / "corpus" / name).exists(), name


def test_golden_schema():
    cases = _cases()
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        assert KEYS <= set(c), c["id"]
        assert c["category"] in CATEGORIES, c["id"]
        assert isinstance(c["roles"], list) and isinstance(c["history"], list)
        for turn in c["history"]:
            assert turn["role"] in ("user", "assistant")


def test_evidence_exists_in_corpus():
    corpus = _corpus_text()
    for c in _cases():
        for ev in c["evidence"]:
            assert any(_squash(ev) in text for text in corpus.values()), f"{c['id']}: {ev!r}"


def test_answerable_cases_have_evidence_and_key_points():
    for c in _cases():
        if c["answerable"]:
            assert c["evidence"] and c["key_points"], c["id"]
        else:
            assert c["evidence"] == [], c["id"]


def test_unanswerable_have_no_evidence():
    for c in _cases():
        if c["category"] == "unanswerable":
            assert c["answerable"] is False and c["evidence"] == []


def test_acl_cases_name_restricted_docs():
    manifest = _manifest()
    denied = 0
    for c in _cases():
        for doc in c["forbidden_docs"]:
            roles = set(manifest[doc]["roles"])
            assert "everyone" not in roles and not roles & set(c["roles"]), f"{c['id']} {doc}"
        if c["category"] == "acl" and c["forbidden_docs"]:
            denied += 1
            assert c["answerable"] is False, c["id"]
    assert denied >= 4


def test_category_counts():
    counts = Counter(c["category"] for c in _cases())
    for cat, n in CATEGORIES.items():
        assert counts[cat] >= n - 1, (cat, counts[cat])
