# RAG Evaluation Suite

Measure retrieval and generation quality against a **test Q&A set** — questions with known relevant documents and reference answers — using standard metrics.

## Files

- `golden_qa.json` — 6 hand-labeled questions tied to the 3 sample PDFs
- `metrics.py` — pure functions: Recall@K, Precision@K, MRR, NDCG, token F1, faithfulness
- `evaluate.py` — runs retrieval (and optionally generation) and prints a report

## Setup

```bash
# from project root, venv active
# ingest all 3 sample PDFs if you haven't already
python app/ingest_pdf.py data/sample_papers/rag_overview.pdf
python app/ingest_pdf.py data/sample_papers/transformers.pdf
python app/ingest_pdf.py data/sample_papers/vector_search.pdf
```

## Run

```bash
# retrieval metrics only (no API key needed)
python evaluation/evaluate.py

# also score LLM answers (needs GROQ_API_KEY in .env)
python evaluation/evaluate.py --with-generation

# change top-K (default 3)
python evaluation/evaluate.py --k 5
```

## What gets measured

### Retrieval

| Metric | What it tells you |
|--------|-------------------|
| **Recall@K** | Of all relevant documents, what fraction appear in the top-K results? |
| **Precision@K** | Of the top-K results, how many are actually relevant? |
| **MRR** | How high does the *first* relevant document rank? (1/rank, averaged) |
| **NDCG@K** | Like MRR but rewards having *multiple* relevant docs ranked high |

Relevance is judged by **source filename** (e.g. a RAG question should retrieve `rag_overview.pdf`).

### Generation (optional, `--with-generation`)

| Metric | What it tells you |
|--------|-------------------|
| **Answer relevance** | Token F1 between the LLM answer and the reference answer |
| **Faithfulness** | What fraction of answer words appear in the retrieved chunks? (proxy for "grounded in context") |

These are simplified heuristics suitable for a small test set. Production systems typically use LLM-as-judge or human labeling.

## Example output

```
Loaded 6 golden Q&A pairs. Chroma has 5 chunks.

======================================================================
RETRIEVAL METRICS  (K=3, 6 questions)
======================================================================

Q: What is retrieval-augmented generation?
   Retrieved: ['rag_overview.pdf', 'rag_overview.pdf', 'vector_search.pdf']
   Recall@3=1.00  Precision@3=0.67  MRR=1.00  NDCG@3=1.00

...

----------------------------------------------------------------------
Averages:  Recall@3=1.00  Precision@3=0.61  MRR=1.00  NDCG@3=0.95
```

## Core concepts

| Concept | Plain English |
|---------|---------------|
| **Test set** | Small labeled dataset of (question, relevant docs, reference answer) |
| **Recall vs Precision** | Recall = "did we find everything relevant?"; Precision = "is what we returned actually relevant?" |
| **MRR** | Penalizes burying the right document at rank 5 instead of rank 1 |
| **NDCG** | Ranking-aware metric — being right at #1 beats being right at #3 |
| **Faithfulness** | Is the answer supported by retrieved context, or did the LLM hallucinate? |
| **Answer relevance** | Does the answer actually address the question? |

## Compare retrieval modes

Hybrid search (BM25 + vector) and the cross-encoder reranker can be compared side by side:

```bash
python evaluation/evaluate.py --compare-modes
```

That prints Recall@K, MRR, and NDCG for `vector`, `hybrid`, and `hybrid_rerank` on the same test set.
