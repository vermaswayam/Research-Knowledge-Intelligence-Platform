# Phase 4: Semantic search — find the most similar documents by cosine similarity.
# Run: python experiments/embeddings_search/semantic_search.py

import numpy as np
from sentence_transformers import SentenceTransformer, util

from embed_documents import (
    DOCUMENTS,
    EMBEDDINGS_PATH,
    MODEL_NAME,
    embed_documents,
    save_embeddings,
)

# Demo queries phrased differently from the stored document wording on purpose.
DEMO_QUERIES = [
    "How does attention let tokens interact in a language model?",
    "Ground LLM answers using retrieved document chunks",
    "Find related papers when the user does not use the exact same keywords",
    "Train a pretrained BERT model on a small custom dataset",
]


def load_embeddings(model):
    if EMBEDDINGS_PATH.exists():
        data = np.load(EMBEDDINGS_PATH, allow_pickle=True)
        return list(data["titles"]), list(data["texts"]), data["embeddings"]

    print(f"No cache found at {EMBEDDINGS_PATH}; embedding documents now...")
    embeddings = embed_documents(model, DOCUMENTS)
    save_embeddings(EMBEDDINGS_PATH, DOCUMENTS, embeddings)
    titles = [doc["title"] for doc in DOCUMENTS]
    texts = [doc["text"] for doc in DOCUMENTS]
    return titles, texts, embeddings


def search(query, model, doc_embeddings, titles, texts, top_k=2):
    query_embedding = model.encode(
        query, convert_to_numpy=True, normalize_embeddings=True
    )
    scores = util.cos_sim(query_embedding, doc_embeddings)[0].cpu().numpy()
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        results.append(
            {
                "rank": rank,
                "title": titles[idx],
                "text": texts[idx],
                "score": float(scores[idx]),
            }
        )
    return results


def main():
    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    titles, texts, doc_embeddings = load_embeddings(model)

    for query in DEMO_QUERIES:
        print("\n" + "=" * 72)
        print(f"Query: {query}")
        for hit in search(query, model, doc_embeddings, titles, texts, top_k=2):
            print(f"\n  #{hit['rank']}  score={hit['score']:.3f}  [{hit['title']}]")
            print(f"      {hit['text'][:120]}...")


if __name__ == "__main__":
    main()
