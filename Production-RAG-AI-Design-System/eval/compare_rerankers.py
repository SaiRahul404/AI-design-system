"""Compare cross-encoder rerankers on the golden set, independent of the search stage.

For every case, score the question against EVERY corpus chunk the caller may see. Then:
  hit@1          share of answerable cases whose best-scoring chunk is relevant (ranking quality)
  keep@t         share of answerable cases whose best RELEVANT chunk scores >= t (recall after threshold)
  false@t        share of unanswerable cases whose best chunk scores >= t (junk that would reach the LLM)
A good model + threshold has high hit@1 and keep@t with low false@t.

  python eval/compare_rerankers.py --tenant eval-oa_c350_h1 --models Xenova/ms-marco-MiniLM-L-6-v2,jinaai/jina-reranker-v1-turbo-en
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import db  # noqa: E402
from config import get_settings  # noqa: E402
from eval.metrics import is_relevant  # noqa: E402
from reranker import Reranker  # noqa: E402

THRESHOLDS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tenant", required=True, help="an eval tenant already indexed by run_eval.py")
    p.add_argument("--models", required=True)
    args = p.parse_args()

    conn = db.connect(get_settings().database_url)
    chunks = conn.execute(
        """SELECT c.id, c.text, c.section_path, d.title, d.roles FROM chunks c JOIN documents d ON d.id = c.doc_id
           WHERE d.tenant_id = %s""", (args.tenant,)).fetchall()
    if not chunks:
        print(f"no chunks for tenant {args.tenant}; run eval/run_eval.py first")
        return 1
    cases = [json.loads(x) for x in (ROOT / "eval" / "golden.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    print(f"{len(chunks)} chunks, {len(cases)} cases")

    for model in args.models.split(","):
        rr = Reranker(model)
        hits, keep_scores, false_scores, started = 0, [], [], time.perf_counter()
        for case in cases:
            q = case["question"] if not case["history"] else f"{case['history'][0]['content']} {case['question']}"
            allowed = set(case["roles"]) | {"everyone"}
            visible = [c for c in chunks if set(c["roles"]) & allowed]
            texts = [f"{c['title']} > {c['section_path']}\n\n{c['text']}" for c in visible]
            scores = rr.score(q, texts)
            ranked = sorted(zip(scores, visible), key=lambda x: -x[0])
            if case["answerable"]:
                rel = [s for s, c in ranked if is_relevant(c["text"], case["evidence"])]
                keep_scores.append(max(rel) if rel else 0.0)
                hits += is_relevant(ranked[0][1]["text"], case["evidence"])
            else:
                false_scores.append(ranked[0][0])
        n_ans = len(keep_scores)
        secs = (time.perf_counter() - started) / len(cases)
        print(f"\n{model}  hit@1={hits / n_ans:.2f}  {secs * 1000:.0f} ms/question (all {len(chunks)} chunks)")
        print("  threshold  keep  false")
        for t in THRESHOLDS:
            keep = sum(s >= t for s in keep_scores) / n_ans
            false = sum(s >= t for s in false_scores) / max(len(false_scores), 1)
            print(f"  {t:>9}  {keep:.2f}  {false:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
