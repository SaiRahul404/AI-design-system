from config import get_settings
from context import Block, build_context, order_for_prompt
from retrieval import Candidate


def _cand(cid, doc, ordinal, score, text=None):
    return Candidate(cid, doc, f"Title {doc}", "Sec", text or f"chunk {cid} text.", ordinal, 1, 1, 0.01, score)


def _no_neighbours(doc_id, ordinals):
    return {}


def test_context_per_doc_cap():
    cands = [_cand(f"c{i}", "d1", i, 0.9 - i / 10) for i in range(5)]
    blocks = build_context(cands, _no_neighbours, get_settings(max_per_doc=3, neighbours=False))
    assert [b.chunk_ids for b in blocks] == [["c0"], ["c1"], ["c2"]]


def test_context_top_k():
    cands = [_cand(f"c{i}", f"d{i}", 0, 0.9 - i / 100) for i in range(10)]
    assert len(build_context(cands, _no_neighbours, get_settings(top_k=6, neighbours=False))) == 6


def test_context_budget_never_clips():
    long_text = "word " * 200  # ~200 tokens each
    cands = [_cand(f"c{i}", f"d{i}", 0, 0.9, text=long_text.strip()) for i in range(5)]
    blocks = build_context(cands, _no_neighbours, get_settings(context_token_budget=450, neighbours=False))
    assert len(blocks) == 2
    assert all(b.text == long_text.strip() for b in blocks)


def test_context_neighbours_merged():
    cands = [_cand("c4", "d1", 4, 0.9)]
    neighbours = {3: {"id": "c3", "text": "chunk three."}, 5: {"id": "c5", "text": "chunk five."}}
    blocks = build_context(cands, lambda doc, ords: {o: neighbours[o] for o in ords if o in neighbours},
                           get_settings(neighbours=True))
    assert blocks[0].text == "chunk three.\n\nchunk c4 text.\n\nchunk five."
    assert blocks[0].chunk_ids == ["c3", "c4", "c5"]


def test_neighbour_already_selected_not_duplicated():
    cands = [_cand("c4", "d1", 4, 0.9), _cand("c5", "d1", 5, 0.8)]
    neighbours = {3: {"id": "c3", "text": "three."}, 4: {"id": "c4", "text": "x"}, 5: {"id": "c5", "text": "y"},
                  6: {"id": "c6", "text": "six."}}
    blocks = build_context(cands, lambda doc, ords: {o: neighbours[o] for o in ords if o in neighbours},
                           get_settings(neighbours=True))
    all_ids = [cid for b in blocks for cid in b.chunk_ids]
    assert sorted(all_ids) == ["c3", "c4", "c5", "c6"]


def test_order_for_prompt():
    blocks = [Block(0, f"d{i}", "t", "s", [f"c{i}"], "x", score) for i, score in enumerate([0.9, 0.8, 0.7, 0.6])]
    ordered = order_for_prompt(blocks)
    assert [b.score for b in ordered] == [0.9, 0.7, 0.6, 0.8]
    assert [b.n for b in ordered] == [1, 2, 3, 4]
