# Semantic Search with Embeddings

I embed short research-style passages with a pretrained sentence-transformer model, then retrieve the best matches for a natural-language query using **cosine similarity** — the same core idea the RAG app's retriever uses.

## Files

- `embed_documents.py` — load `all-MiniLM-L6-v2`, embed 8 sample documents, save vectors to `document_embeddings.npz`
- `semantic_search.py` — load cached embeddings (or create them), run sample queries, print top matches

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

## Core concepts

### Embeddings = meaning as numbers

The classifier experiment predicted a label. Here the model outputs a **dense vector** where similar meanings sit near each other. Retrieval systems search over these vectors.

### Why `all-MiniLM-L6-v2`

Small, fast, and effective for chunk retrieval. It is a fine-tuned MiniLM encoder trained with contrastive learning so cosine similarity reflects semantic closeness.

### Cosine similarity

Measures the angle between two vectors: `dot(a, b) / (||a|| * ||b||)`. With `normalize_embeddings=True`, vectors have length 1 and cosine similarity becomes a simple dot product.

### Semantic vs keyword search

Keyword search needs overlapping words. Semantic search matches paraphrases — important for RAG when users ask questions in plain language but papers use technical wording.

## Connection to the RAG app

| This experiment | RAG app |
|-----------------|---------|
| 8 hand-written snippets | Thousands of PDF chunks |
| NumPy array in memory | Chroma vector database |
| Print top matches | Feed top-K chunks into Groq LLM prompt |
| Same embedding model | Same embedding model (`all-MiniLM-L6-v2`) |

This is retrieval without generation. The RAG app adds PDF ingestion, persistent storage, hybrid search, reranking, and answer synthesis with citations.

## Related

See `app/` for the full RAG pipeline.
