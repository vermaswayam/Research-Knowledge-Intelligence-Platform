# Cross-encoder reranker: score (query, passage) pairs for finer ranking.

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_model = None


def get_reranker():
    global _model
    if _model is None:
        _model = CrossEncoder(MODEL_NAME)
    return _model


def rerank(query, hits, top_k=3):
    if not hits:
        return []

    pairs = [(query, hit["text"]) for hit in hits]
    scores = get_reranker().predict(pairs)

    reranked = []
    for hit, score in zip(hits, scores):
        updated = dict(hit)
        updated["score"] = float(score)
        reranked.append(updated)

    reranked.sort(key=lambda h: h["score"], reverse=True)
    return reranked[:top_k]
