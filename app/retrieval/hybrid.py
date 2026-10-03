# Hybrid retrieval: fuse BM25 (sparse) + vector (dense) with Reciprocal Rank Fusion.

from retrieval.bm25_index import BM25Index

_bm25_cache = {"count": -1, "index": None}


def get_bm25_index(store):
    global _bm25_cache
    count = store.count()
    if _bm25_cache["count"] != count:
        index = BM25Index()
        if count > 0:
            index.build(store.get_all_chunks())
        else:
            index.clear()
        _bm25_cache = {"count": count, "index": index}
    return _bm25_cache["index"]


def reciprocal_rank_fusion(rankings, rrf_k=60):
    scores = {}
    chunk_by_id = {}

    for ranking in rankings:
        for rank, chunk in enumerate(ranking):
            chunk_id = chunk["id"]
            chunk_by_id[chunk_id] = chunk
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank + 1)

    ordered_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    hits = []
    for chunk_id in ordered_ids:
        hit = dict(chunk_by_id[chunk_id])
        hit["score"] = scores[chunk_id]
        hits.append(hit)
    return hits


def hybrid_search(query, store, bm25_index=None, candidate_k=20):
    bm25_index = bm25_index or get_bm25_index(store)
    vector_hits = store.query(query, top_k=candidate_k)
    bm25_hits = bm25_index.search(query, top_k=candidate_k)
    return reciprocal_rank_fusion([vector_hits, bm25_hits])
