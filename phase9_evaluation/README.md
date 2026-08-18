# Phase 9: RAG Evaluation Suite

How do you know your RAG system actually works? You measure it against a **golden Q&A set** — questions with known relevant documents and reference answers — and compute standard retrieval and generation metrics.

## Files

- `golden_qa.json` — 6 hand-labeled questions tied to the 3 sample PDFs
- `metrics.py` — pure functions: Recall@K, Precision@K, MRR, NDCG, token F1, faithfulness
- `evaluate.py` — runs retrieval (and optionally generation) and prints a report

## Setup

```bash
# from project root, venv active
# ingest all 3 sample PDFs if you haven't already
python phase5_rag_app/ingest_pdf.py data/sample_papers/rag_overview.pdf
python phase5_rag_app/ingest_pdf.py data/sample_papers/transformers.pdf
python phase5_rag_app/ingest_pdf.py data/sample_papers/vector_search.pdf
```

## Run

```bash
# retrieval metrics only (no API key needed)
python phase9_evaluation/evaluate.py

# also score LLM answers (needs GROQ_API_KEY in .env)
python phase9_evaluation/evaluate.py --with-generation

# change top-K (default 3)
python phase9_evaluation/evaluate.py --k 5
```

## What gets measured

### Retrieval (vector search only)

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

These are simplified heuristics — good enough for demos and interviews. Production systems use LLM-as-judge or human labeling.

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

## Key ideas (interview gold)

| Concept | Plain English |
|---------|---------------|
| **Golden set** | Small labeled dataset of (question, relevant docs, reference answer) |
| **Recall vs Precision** | Recall = "did we find everything relevant?"; Precision = "is what we returned actually relevant?" |
| **MRR** | Penalizes burying the right document at rank 5 instead of rank 1 |
| **NDCG** | Ranking-aware metric — being right at #1 beats being right at #3 |
| **Faithfulness** | Is the answer supported by retrieved context, or did the LLM hallucinate? |
| **Answer relevance** | Does the answer actually address the question? |

## How this connects to the project

```
Phase 4  →  cosine similarity search (no metrics)
Phase 5  →  full RAG pipeline (no metrics)
Phase 9  →  measure whether retrieval + generation actually work
```

Phase 6 (hybrid BM25 + vector) and Phase 7 (reranker) would show up here as **before/after comparisons** — run the same golden set and watch Recall@K and MRR improve. That comparison is deferred for now; this phase uses vector-only retrieval.

## What's next

Phases 6–7 (hybrid search, reranker) and Phase 10 (LoRA fine-tuning) are deferred. When built, re-run this same golden set to quantify improvements.
