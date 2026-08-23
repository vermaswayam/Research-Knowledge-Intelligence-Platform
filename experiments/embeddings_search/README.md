# Phase 4: Semantic Search with Embeddings

Two small files. You embed short research-style passages with a **pretrained** sentence-transformer model, then retrieve the best matches for a natural-language query using **cosine similarity** — the same core idea Phase 5's RAG retriever will use (before adding Chroma and an LLM).

## Files

- `embed_documents.py` — load `all-MiniLM-L6-v2`, embed 8 sample documents, save vectors to `document_embeddings.npz`
- `semantic_search.py` — load cached embeddings (or create them), run demo queries, print top-2 matches

## Run

```bash
# from project root, with venv active
pip install sentence-transformers
python experiments/embeddings_search/embed_documents.py
python experiments/embeddings_search/semantic_search.py
```

The first run downloads the model (~90 MB). `semantic_search.py` can also create the cache automatically if you skip step 1.

## What happens

1. Each document becomes a fixed-size vector (384 numbers for this model).
2. The query is embedded with the **same** model into the same vector space.
3. Cosine similarity scores every document; higher score = closer meaning.
4. Top matches are returned even when the query uses different words than the stored text (e.g. "Ground LLM answers using retrieved chunks" matches the RAG passage).

## Key ideas (interview gold)

### Embeddings = meaning as numbers

Phase 3 classified text with a label head. Here the model outputs a **dense vector** where similar meanings sit near each other. That is the representation retrieval systems search over.

### Why `all-MiniLM-L6-v2`

Small, fast, good enough for demos and for Phase 5 chunk retrieval. It is a fine-tuned MiniLM encoder trained with contrastive learning so cosine similarity reflects semantic closeness.

### Cosine similarity

Measures the angle between two vectors: `dot(a, b) / (||a|| * ||b||)`. We set `normalize_embeddings=True` so vectors have length 1 and cosine similarity becomes a simple dot product.

### Semantic vs keyword search

Keyword search needs overlapping words. Semantic search matches paraphrases — critical for RAG when users ask questions in plain language but papers use technical wording.

## How this connects to Phase 5

| Phase 4 (here) | Phase 5 (RAG app) |
|----------------|-------------------|
| 8 hand-written snippets | Thousands of PDF chunks |
| NumPy array in memory | Chroma vector database |
| Print top matches | Feed top-K chunks into Groq LLM prompt |
| Same embedding model | Same embedding model |

Phase 4 is retrieval without generation. Phase 5 adds PDF ingestion, persistent storage, and answer synthesis with citations.

## What's next

Phase 5: full RAG app — parse PDFs, chunk text, store in Chroma, retrieve, call Groq, return answers with source citations.
