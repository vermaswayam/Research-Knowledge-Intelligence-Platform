# Top-K chunk retrieval (same idea as Phase 4 semantic_search.py, backed by Chroma).


def retrieve(query, store, top_k=3):
    return store.query(query, top_k=top_k)
