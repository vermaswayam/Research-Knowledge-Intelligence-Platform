# AI Research & Knowledge Intelligence Platform

A staged learning project that builds a document Q&A system (RAG) from first principles — starting with a PyTorch neural net, then a transformer from scratch, then a full retrieval + LLM pipeline.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full roadmap and decisions.

## Quick start

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Phase 1 — digits classifier
python phase1_deep_learning_basics/train_digits.py

# Phase 2 — tiny transformer (sequence reverse)
python phase2_transformer_from_scratch/train_toy_task.py

# Phase 3 — BERT document classifier fine-tuning
python phase3_document_classifier/classify.py

# Phase 4 — embeddings + semantic search
python phase4_embeddings_search/embed_documents.py
python phase4_embeddings_search/semantic_search.py

# Phase 5 — RAG app (needs GROQ_API_KEY in .env)
python data/sample_papers/create_sample_pdfs.py   # one-time
python phase5_rag_app/ingest_pdf.py data/sample_papers/rag_overview.pdf
streamlit run phase5_rag_app/ui/app.py
```

> **Note:** The `venv/` folder contains installed Python packages.
> It has thousands of files — that is normal. It is NOT your project code.
> Ignore it. It is already in `.gitignore`.

## Phases

| Phase | Folder | What it teaches | Status |
|-------|--------|-----------------|--------|
| 1 | `phase1_deep_learning_basics/` | Neural network with PyTorch | Done |
| 2 | `phase2_transformer_from_scratch/` | Transformer architecture (PyTorch) | Done |
| 3 | `phase3_document_classifier/` | BERT fine-tuning (Hugging Face) | Done |
| 4 | `phase4_embeddings_search/` | Semantic search with embeddings | Done |
| 5 | `phase5_rag_app/` | Full RAG app with citations | Done |
| 5.5 | `phase5_rag_app/mcp_server.py` | MCP tools for Cursor / Claude | Done |
| 8 | `phase8_agent/` | LangGraph agent with tools | Done |
| 9 | `phase9_evaluation/` | RAG evaluation metrics (Recall@K, MRR, faithfulness) | Done |

Each phase has its own README with concept explanations.

```bash
# Phase 5.5 — MCP server (needs ingested PDFs + GROQ_API_KEY for ask_question)
mcp dev phase5_rag_app/mcp_server.py

# Phase 8 — LangGraph agent (needs GROQ_API_KEY + ingested PDFs for search_documents)
python phase8_agent/agent.py "What is RAG according to my papers?"

# Phase 9 — evaluation suite (retrieval only; add --with-generation for LLM scoring)
python phase9_evaluation/evaluate.py
python phase9_evaluation/evaluate.py --with-generation
```
