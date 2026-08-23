# AI Research & Knowledge Intelligence Platform

CHECK OUT THE APP: https://research-knowledge-intelligence-platform-nyc9wgkadnuhzysclgs7y.streamlit.app/

A document Q&A system (RAG) built from first principles — PyTorch basics, transformers, embeddings, then a full retrieval + LLM pipeline with agent and evaluation.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full roadmap and learning milestones.

## Project structure

```
app/              # Main RAG application (ingestion, retrieval, generation, UI, API)
agent/            # LangGraph agent with tools
evaluation/       # RAG metrics and golden Q&A set
experiments/      # Learning exercises (neural net, transformer, classifier, embeddings)
data/             # Sample PDFs for testing
```

## Quick start

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# RAG app (needs GROQ_API_KEY in .env)
python data/sample_papers/create_sample_pdfs.py   # one-time
python app/ingest_pdf.py data/sample_papers/rag_overview.pdf
streamlit run app/ui/app.py
```

> **Note:** The `venv/` folder contains installed Python packages — not your project code. It is in `.gitignore`.

## Components

| Folder | Purpose | Status |
|--------|---------|--------|
| `app/` | Full RAG app with citations (Streamlit + FastAPI + MCP) | Done |
| `agent/` | LangGraph agent with tools | Done |
| `evaluation/` | Recall@K, MRR, faithfulness metrics | Done |
| `experiments/neural_net_basics/` | PyTorch neural network | Done |
| `experiments/transformer_from_scratch/` | Transformer from scratch | Done |
| `experiments/document_classifier/` | BERT fine-tuning | Done |
| `experiments/embeddings_search/` | Semantic search demo | Done |

Each folder has its own README with concept explanations.

```bash
# MCP server (needs ingested PDFs + GROQ_API_KEY)
mcp dev app/mcp_server.py

# Agent CLI
python agent/agent.py "What is RAG according to my papers?"

# Evaluation
python evaluation/evaluate.py
python evaluation/evaluate.py --with-generation

# Learning experiments
python experiments/neural_net_basics/train_digits.py
python experiments/transformer_from_scratch/train_toy_task.py
python experiments/document_classifier/classify.py
python experiments/embeddings_search/embed_documents.py
python experiments/embeddings_search/semantic_search.py
```
