# Top-K chunk retrieval: vector, BM25, hybrid (RRF), or hybrid + reranker.A cross-encoder takes query + passage together and directly predicts how relevant the passage is to the query.

from retrieval.bm25_index import BM25Index
from retrieval.hybrid import hybrid_search
from retrieval.reranker import rerank

CANDIDATE_K = 20


def _ensure_bm25(store, bm25_index):
    if bm25_index is not None:
        if bm25_index.count() != store.count() and store.count() > 0:
            bm25_index.build(store.get_all_chunks())
        return bm25_index
    index = BM25Index()
    if store.count() > 0:
        index.build(store.get_all_chunks())
    return index


def retrieve(query, store, top_k=3, bm25_index=None, mode="hybrid_rerank"):
    """Retrieve chunks. Modes: vector, bm25, hybrid, hybrid_rerank (default)."""
    query = query.strip()
    if not query:
        return []

    if mode == "vector":
        return store.query(query, top_k=top_k)

    bm25_index = _ensure_bm25(store, bm25_index)

    if mode == "bm25":
        return bm25_index.query(query, top_k=top_k)

    candidate_k = max(top_k * 3, CANDIDATE_K)
    fused = hybrid_search(query, store, bm25_index=bm25_index, candidate_k=candidate_k)

    if mode == "hybrid":
        return fused[:top_k]

    if mode == "hybrid_rerank":
        return rerank(query, fused, top_k=top_k)

    return store.query(query, top_k=top_k)
