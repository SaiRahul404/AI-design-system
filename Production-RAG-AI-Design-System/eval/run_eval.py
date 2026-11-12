"""Evaluation runner: index the corpus, run every golden case through the real pipeline, score it.

  python eval/run_eval.py                                  full pipeline, one row
  python eval/run_eval.py --ablate rerank --ablate hybrid  full + one row per stage switched off
  python eval/run_eval.py --sweep-chunk 200,350,500        one row per chunk size
  options: --limit N  --no-judge  --per-minute 20  --dense fake (no OpenAI key: hashed vectors, smoke test only)

Each index configuration (dense model, chunk size, context headers) gets its own Qdrant collection and
tenant, built once and reused: ablations that don't change embeddings share an index.
Retrieval metrics are computed on the candidates BEFORE the reranker threshold (the trace records them),
so they measure search; answer metrics measure the whole pipeline.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import db  # noqa: E402
from answer import QueryRequest  # noqa: E402
from config import get_settings  # noqa: E402
from eval.judge import judge_answer  # noqa: E402
from eval.metrics import coverage_at_k, is_relevant, mrr, ndcg  # noqa: E402
from eval.scoreboard import render, render_categories, summarize  # noqa: E402
from services import build_services  # noqa: E402

EVAL = ROOT / "eval"
ABLATIONS = {"hybrid": "hybrid", "rerank": "rerank", "headers": "context_headers", "rewrite": "rewrite",
             "acl": "acl", "neighbours": "neighbours"}


def load_cases(limit: int | None) -> list[dict]:
    lines = (EVAL / "golden.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    return cases[:limit] if limit else cases


def load_manifest() -> list[dict]:
    return json.loads((EVAL / "corpus" / "manifest.json").read_text(encoding="utf-8"))


def ensure_corpus(svc, tenant: str) -> dict[str, str]:
    """Index every manifest document for this tenant (unchanged documents are skipped). Returns doc_id -> file."""
    conn = svc.conn
    src = next((r for r in db.list_sources(conn, tenant) if r["name"] == "eval-corpus"), None)
    source_id = src["id"] if src else db.create_source(conn, tenant, "eval-corpus", "file")
    existing = {r["uri"]: r["id"] for r in conn.execute("SELECT id, uri FROM documents WHERE source_id = %s", (source_id,))}
    doc_files = {}
    for entry in load_manifest():
        uri = str(EVAL / "corpus" / entry["file"])
        doc_id = existing.get(uri) or db.create_document(conn, source_id, tenant, entry["title"], uri, entry["roles"])
        db.update_document(conn, doc_id, roles=entry["roles"])
        result = svc.ingestor.process(doc_id)
        doc_files[doc_id] = entry["file"]
        if result.outcome != "skipped":
            print(f"  indexed {entry['file']}: {result.outcome} +{result.added} -{result.removed}")
    return doc_files


def forbidden_for(roles: list[str]) -> set[str]:
    allowed = set(roles) | {"everyone"}
    return {e["file"] for e in load_manifest() if not set(e["roles"]) & allowed}


def run_case(svc, tenant, case, doc_files, judge, judge_llm) -> dict:
    out = svc.rag.query(QueryRequest(tenant, case["roles"], case["question"], case["history"]))
    trace = db.get_trace(svc.conn, out["trace_id"])
    stages = trace["stages"]
    cands = stages.get("rerank", {}).get("candidates", [])
    rows = db.get_chunks(svc.conn, [c["chunk_id"] for c in cands])
    texts = [rows[c["chunk_id"]]["text"] for c in cands if c["chunk_id"] in rows]
    retrieved_files = {doc_files.get(c["doc_id"]) for c in cands}

    result = {"id": case["id"], "category": case["category"], "answerable": case["answerable"],
              "abstained": out["abstained"], "reason": out["reason"], "answer": out["answer"],
              "leak": bool(retrieved_files & forbidden_for(case["roles"])),
              "latency_ms": trace["latency_ms"], "cost_usd": trace["cost_usd"],
              "coverage@5": None, "mrr": None, "ndcg@10": None,
              "faithfulness": None, "correctness": None, "cite_valid": None, "trace_id": out["trace_id"]}
    if case["answerable"]:
        rels = [is_relevant(t, case["evidence"]) for t in texts]
        result.update({"coverage@5": coverage_at_k(texts, case["evidence"], 5), "mrr": mrr(rels),
                       "ndcg@10": ndcg(rels, 10, n_relevant=len(case["evidence"]))})
    if "validate" in stages and "invalid" in stages["validate"]:
        result["cite_valid"] = stages["validate"]["invalid"] == 0
    if out["abstained"]:
        if case["answerable"]:
            result["correctness"] = 0.0
    elif judge:
        block_ids = [cid for b in stages.get("context", {}).get("blocks", []) for cid in b["chunk_ids"]]
        block_rows = db.get_chunks(svc.conn, block_ids)
        excerpts = [block_rows[c]["text"] for c in block_ids if c in block_rows]
        scores = judge_answer(judge_llm, svc.settings, out["standalone_question"], out["answer"], excerpts,
                              case["key_points"])
        result["faithfulness"] = scores["faithfulness"]
        if case["answerable"]:
            result["correctness"] = scores["correctness"]
        if "error" in scores:
            result["judge_error"] = scores["error"]
    return result


def configurations(args, base) -> list[tuple[str, object]]:
    if args.sweep_chunk:
        return [(f"chunk={n}", base.replace(max_chunk_tokens=int(n))) for n in args.sweep_chunk.split(",")]
    configs = [("full", base)]
    for name in args.ablate or []:
        configs.append((f"no-{name}", base.replace(**{ABLATIONS[name]: False})))
    return configs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ablate", action="append", choices=sorted(ABLATIONS))
    parser.add_argument("--sweep-chunk")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--per-minute", type=float, default=20)
    parser.add_argument("--dense", choices=["openai", "fake"], default="openai")
    args = parser.parse_args()

    base = get_settings()
    shared = {}
    if args.dense == "fake":
        from tests.fakes import FakeDense
        shared["dense"] = FakeDense(256)
        base = base.replace(embed_dim=256)
    cases = load_cases(args.limit)
    results, all_cases = [], {}
    conn = db.connect(base.database_url)
    db.init_schema(conn)
    for name, settings in configurations(args, base):
        key = f"{'fake' if args.dense == 'fake' else 'oa'}_c{settings.max_chunk_tokens}_h{int(settings.context_headers)}"
        settings = settings.replace(collection_alias=f"eval_{key}", collection_name=f"eval_{key}_v1")
        svc = build_services(settings, conn=conn, **shared)
        shared.update(sparse=svc.sparse, reranker=svc.reranker, llm=svc.llm)
        if args.dense == "openai":
            shared["dense"] = svc.dense
        tenant = f"eval-{key}"
        print(f"[{name}] index {key}")
        doc_files = ensure_corpus(svc, tenant)
        case_results = []
        for i, case in enumerate(cases, start=1):
            started = time.perf_counter()
            try:
                r = run_case(svc, tenant, case, doc_files, judge=not args.no_judge, judge_llm=svc.llm)
            except Exception as exc:  # noqa: BLE001 - one failing case must not stop the run
                error = f"{type(exc).__name__}: {str(exc)[:150]}"
                print(f"  {case['id']}: ERROR {error}")
                case_results.append({"id": case["id"], "category": case["category"],
                                     "answerable": case["answerable"], "error": error})
                continue
            case_results.append(r)
            flag = "abstain" if r["abstained"] else "answer"
            print(f"  {i:>2}/{len(cases)} {case['id']} {flag:<7} cov={r['coverage@5']} leak={r['leak']}")
            wait = 60.0 / args.per_minute - (time.perf_counter() - started)
            if wait > 0 and i < len(cases):
                time.sleep(wait)
        results.append(summarize(name, case_results))
        all_cases[name] = case_results

    print("\n" + render(results))
    print("\nBy category (" + results[0]["config"] + "):\n" + render_categories(all_cases[results[0]["config"]]))
    out_dir = EVAL / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"args": vars(args), "summary": results, "cases": all_cases}, indent=2, default=str),
                    encoding="utf-8")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
