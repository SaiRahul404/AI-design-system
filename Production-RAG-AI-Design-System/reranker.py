"""Cross-encoder reranker: reads the question and each candidate chunk TOGETHER and scores the pair.

Vector search (a bi-encoder) compares a question vector with chunk vectors made separately, so it judges
"same topic". A cross-encoder sees both texts at once, so it can judge "actually answers the question".
It is too slow to run over the whole corpus, so it only reorders the ~30 fused candidates.

The model returns raw logits; sigmoid maps them to 0..1 so one threshold (RERANK_MIN_SCORE) works.
"""

import math


class Reranker:
    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        logits = list(self.model.rerank(query, texts))
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits]
