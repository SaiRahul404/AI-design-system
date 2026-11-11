"""LLM judge for answer quality (a stronger model grades the answering model).

  faithfulness  share of the answer's factual claims supported by the excerpts it was given (0..1).
                Low faithfulness = hallucination.
  correctness   share of the case's key points the answer states (0..1).

A judge reply that is not valid JSON or out of range is recorded as an error, never crashes the run.
"""

JUDGE_SYSTEM = """You grade answers from a retrieval-augmented assistant. Reply with a JSON object only:
{"faithfulness": <0..1>, "correctness": <0..1>, "reason": "<one short sentence>"}
faithfulness = fraction of the factual claims in the ANSWER that are directly supported by the EXCERPTS.
  Citation markers like [1] are not claims. An answer with no factual claims scores 1.
correctness = fraction of the KEY POINTS that the ANSWER states (same meaning counts, wording may differ).
  If there are no key points, score 1."""


def judge_answer(llm, settings, question: str, answer: str, excerpts: list[str], key_points: list[str]) -> dict:
    numbered = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(excerpts, start=1)) or "(none)"
    points = "\n".join(f"- {k}" for k in key_points) or "(none)"
    user = f"QUESTION:\n{question}\n\nEXCERPTS:\n{numbered}\n\nANSWER:\n{answer}\n\nKEY POINTS:\n{points}"
    try:
        data, _ = llm.json_call(settings.judge_model, [{"role": "system", "content": JUDGE_SYSTEM},
                                                       {"role": "user", "content": user}], max_tokens=300)
        f, c = float(data["faithfulness"]), float(data["correctness"])
        if not (0 <= f <= 1 and 0 <= c <= 1):
            raise ValueError(f"score out of range: {f}, {c}")
        return {"faithfulness": f, "correctness": c}
    except Exception as exc:  # noqa: BLE001 - a judge failure is a measurement gap, not a crash
        return {"faithfulness": None, "correctness": None, "error": f"{type(exc).__name__}: {str(exc)[:150]}"}
