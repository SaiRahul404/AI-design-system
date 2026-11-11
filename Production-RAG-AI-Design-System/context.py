"""Context building: turn ranked candidates into the numbered excerpts the LLM reads.

  * At most MAX_PER_DOC chunks per document and TOP_K overall, so one long document can't crowd out others.
  * Total size is capped at CONTEXT_TOKEN_BUDGET. A chunk that doesn't fit is skipped, never clipped.
  * Neighbours: the chunks just before and after each selected chunk are added to the same excerpt when
    the budget allows. This replaces chunk overlap: a fact cut at a chunk boundary is still read whole.
  * Ordering: models attend best to the start and end of a long prompt ("lost in the middle"), so the
    best excerpt goes first, the second best last, the rest in between.
"""

from dataclasses import dataclass, field

from chunking import count_tokens


@dataclass
class Block:
    n: int
    doc_id: str
    title: str
    section_path: str
    chunk_ids: list[str]
    text: str
    score: float
    ordinals: list[int] = field(default_factory=list)
    match_text: str = ""  # the chunk that matched the question (text may also hold its neighbours)


def build_context(cands, neighbours, settings) -> list[Block]:
    """`neighbours(doc_id, ordinals) -> {ordinal: {"id", "text"}}`."""
    blocks: list[Block] = []
    per_doc: dict[str, int] = {}
    used = 0
    for c in cands:
        if len(blocks) >= settings.top_k:
            break
        if per_doc.get(c.doc_id, 0) >= settings.max_per_doc:
            continue
        cost = count_tokens(c.text)
        if used + cost > settings.context_token_budget:
            continue
        score = c.rerank_score if c.rerank_score is not None else c.rrf
        blocks.append(Block(0, c.doc_id, c.title, c.section_path, [c.chunk_id], c.text, score, [c.ordinal], c.text))
        per_doc[c.doc_id] = per_doc.get(c.doc_id, 0) + 1
        used += cost

    if settings.neighbours:
        taken = {(b.doc_id, o) for b in blocks for o in b.ordinals}
        for b in blocks:  # best block first, so the budget goes to the most relevant neighbours
            ordinal = b.ordinals[0]
            found = neighbours(b.doc_id, [ordinal - 1, ordinal + 1])
            for side in (ordinal - 1, ordinal + 1):
                n = found.get(side)
                if n is None or (b.doc_id, side) in taken:
                    continue
                cost = count_tokens(n["text"])
                if used + cost > settings.context_token_budget:
                    continue
                if side < ordinal:
                    b.text = f"{n['text']}\n\n{b.text}"
                    b.chunk_ids.insert(0, n["id"])
                    b.ordinals.insert(0, side)
                else:
                    b.text = f"{b.text}\n\n{n['text']}"
                    b.chunk_ids.append(n["id"])
                    b.ordinals.append(side)
                taken.add((b.doc_id, side))
                used += cost
    return blocks


def order_for_prompt(blocks: list[Block]) -> list[Block]:
    ranked = sorted(blocks, key=lambda b: -b.score)
    ordered = ranked if len(ranked) < 3 else [ranked[0], *ranked[2:], ranked[1]]
    for i, b in enumerate(ordered, start=1):
        b.n = i
    return ordered
