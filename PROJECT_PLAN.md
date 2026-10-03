# AI Research & Knowledge Intelligence Platform - Project Plan

> Reference document for any agent (Cursor/Composer) or human picking up this project.
> This captures what has been decided so far and what to build next. Keep this file
> updated as phases are completed (check off todos, note deviations from the plan).

## What this project is

A system where a user uploads research papers / technical PDFs and asks questions.
The system retrieves relevant passages, reasons over them with an LLM, and returns
an answer with citations back to the source documents (a Retrieval-Augmented
Generation / RAG system).

## Who this is for

The user is a **beginner**. They will **not write the code themselves** - the agent
writes it, and then explains it to them (concept + key lines + how it connects to
ML/DL/Transformers/RAG interview topics). Each phase should be small, runnable, and
followed by a short walkthrough/README before moving on. Do not jump ahead multiple
phases at once without checking in.

## Locked-in decisions

- **Vector DB**: Chroma (embedded in Python, no separate server).
- **LLM for answer generation**: Groq API (free tier) - e.g. `llama-3.1-8b-instant`
  or `llama-3.3-70b-versatile`. Chosen because it's free, fast, and needs only an API
  key (no local GPU). Isolate the call behind a single `generate_answer(prompt)`
  function so the provider can be swapped later (e.g. Google Gemini free tier, or a
  local Ollama model) without touching the rest of the pipeline.
- **Language/stack**: Python, PyTorch, Hugging Face `transformers`,
  `sentence-transformers`, Chroma, BM25, FastAPI, Streamlit.
- Build order is **staged**: from-scratch fundamentals first (Phases 1-2), then real
  transformer models (Phase 3-4), then the actual RAG product (Phase 5), then
  retrieval upgrades (Phases 6-7), agent + evaluation (Phases 8-9), LoRA fine-tuning
  (Phase 10). Deployment extras stay deferred — see below.

## Project structure

```
PLAC PROJ/
  app/                     # main RAG application (product)
    ingestion/             # PDF -> text -> chunks
    vectorstore/           # Chroma wrapper
    retrieval/             # top-K retrieval (vector, hybrid, reranker)
      bm25_index.py        # BM25 keyword index
      hybrid.py            # RRF fusion of vector + BM25
      reranker.py          # cross-encoder reranker
      retriever.py         # retrieve() — default mode hybrid_rerank
    generation/            # Groq LLM + citations
    api/                   # FastAPI: /upload, /ask
    ui/                    # Streamlit UI
    tools.py               # shared tools (MCP + agent)
    mcp_server.py
    ingest_pdf.py
  agent/                   # LangGraph ReAct agent
  evaluation/              # golden Q&A + metrics
  experiments/             # learning exercises (formerly phased tutorials)
    neural_net_basics/
    transformer_from_scratch/
    document_classifier/
    embeddings_search/
  data/sample_papers/
  requirements.txt
  README.md
  PROJECT_PLAN.md
```

## Build order / milestones

### Milestone 1 - Phase 1: Neural network with PyTorch ✅ DONE
- Define a simple feedforward network using `nn.Module`, `nn.Linear`, ReLU.
- Standard PyTorch training loop: forward -> loss -> backward -> optimizer step.
- Train on `sklearn.datasets.load_digits` (handwritten digits 0-9).
- Deliverable: training loss decreasing + ~95% test accuracy, 2 small files only.

### Milestone 2 - Phase 2: Transformer from scratch (PyTorch) ✅ DONE
- Consolidated into 2 files (same beginner style as Phase 1): `transformer.py` +
  `train_toy_task.py` instead of many tiny modules.
- Embeddings -> positional encoding (sin/cos) -> scaled dot-product self-attention
  -> multi-head attention -> feed-forward -> full transformer block (residual +
  layer norm).
- Toy task: reverse a length-4 digit sequence. ~18k params; loss drops; ~100% acc
  by ~200 epochs.
- Deliverable: working training loop with decreasing loss; README explaining Q/K/V,
  multi-head attention, positional encoding, encoder vs decoder, causal masking.

### Milestone 3 - Phase 3 & 4: Real transformer models (Hugging Face)
- Phase 3 ✅ DONE: fine-tuned `distilbert-base-uncased` as a document classifier
  on a 40-example labeled set (AI / Finance / Healthcare / Security categories)
  using Hugging Face `Trainer`. Test accuracy 1.00 on held-out examples; correctly
  classified a brand-new unseen sentence. One file: `classify.py`.
- Phase 4 ✅ DONE: `sentence-transformers` (`all-MiniLM-L6-v2`) embeddings +
  cosine-similarity semantic search over 8 sample research-style snippets.
  Two files: `embed_documents.py` (embed + cache to `.npz`) and
  `semantic_search.py` (top-K retrieval demo with paraphrased queries).

### Milestone 4 - Phase 5: The actual RAG app (v1 product) ✅ DONE
- Ingest PDFs (`pypdf`) -> chunk with overlap + metadata (source file, page number).
- Embed chunks with `sentence-transformers`, store in Chroma.
- Retrieve top-K chunks by similarity.
- Build a prompt from retrieved chunks, call Groq's free Llama model, return an
  answer with citations mapping back to source file/page.
- Expose via a small FastAPI backend (`/upload`, `/ask`) and a simple Streamlit UI.
- Deliverable: upload a few research PDFs, ask a question, get an answer with
  traceable citations. This is the resume-worthy "working project" milestone.
- Built: `app/` with ingestion, Chroma store, retriever, Groq
  `answer_generator.py`, FastAPI (`api/main.py`), Streamlit (`ui/app.py`), CLI
  ingest script, and 3 sample PDFs under `data/sample_papers/`.

### Milestone 4.5 - Phase 5.5: MCP server (optional, small) ✅ DONE
- Wrap the Phase 5 pipeline as an MCP server using the official `mcp` Python SDK
  (stdio transport) - no new retrieval/generation logic, just a thin tool layer
  over `retrieval/retriever.py` and `generation/answer_generator.py`.
- Exactly 2 tools:
  - `search_documents(query, k)` -> top-K chunks with source file/page metadata.
  - `ask_question(query)` -> full RAG answer with citations.
- No resources, no prompt templates - keep it minimal.
- Deliverable: run with `mcp dev app/mcp_server.py` and connect from
  Claude Desktop or Cursor's MCP settings to ask questions about the uploaded
  papers directly from a chat client. Skippable without blocking Phase 6+.
- Built: `app/mcp_server.py` with `MCPServer` + stdio transport;
  dependency `mcp[cli]` in `requirements.txt`.

## Roadmap after Milestone 4/4.5 (in scope for the 4-day interview timeline)

- **Phase 6**: Hybrid search - BM25 (sparse) + vector (dense) combined via
  Reciprocal Rank Fusion. ✅ DONE — `app/retrieval/bm25_index.py`,
  `app/retrieval/hybrid.py`; `retrieve(..., mode="hybrid")`. Documented in
  `app/README.md` (Retrieval section).
- **Phase 7**: Cross-encoder reranker on top of hybrid retrieval results.
  ✅ DONE — `app/retrieval/reranker.py`; default mode `hybrid_rerank`.
  Documented in `app/README.md` (Retrieval section). Standalone walkthrough
  folders removed — logic lives only under `app/retrieval/`.
- **Phase 8**: Agent with tools (`search_documents`, `search_web`, `calculate`,
  `summarize`) orchestrated with LangGraph. Reuses the same tool definitions
  from Phase 5.5's MCP server instead of redefining `search_documents`/
  `ask_question` from scratch. ✅ DONE — `agent/agent.py` +
  shared `app/tools.py`; MCP server updated to import from tools.
- **Phase 9**: Evaluation suite - Recall@K, Precision@K, MRR, NDCG for retrieval;
  faithfulness/answer relevance for generation. ✅ DONE — `evaluation/` with
  6-question golden set, `metrics.py`, and `evaluate.py` (`--compare-modes` for
  vector vs hybrid vs hybrid+rerank; `--with-generation` for Groq answer scoring).

## Deferred roadmap (extras — out of scope for now)

- **Phase 10**: Fine-tune a small transformer with LoRA/PEFT, compare base vs
  fine-tuned. ✅ DONE — `experiments/lora_finetuning/lora_classify.py`
  (DistilBERT + LoRA on the Phase 3 classifier task; prints trainable param
  fraction and base vs LoRA test accuracy).
- **Later still**: MLflow experiment tracking, Docker, AWS deployment,
  Prometheus/Grafana monitoring.

## Dependencies (grow incrementally per phase)

- Phase 1: `torch`, `numpy`, `scikit-learn`
- Phase 2: `torch`
- Phase 3-4: `transformers`, `datasets`, `sentence-transformers`
- Phase 5: `chromadb`, `pypdf`, `fastapi`, `uvicorn`, `streamlit`, `groq`,
  `python-dotenv`
- Phase 5.5: `mcp` (official Python MCP SDK)
- Phase 6: `rank_bm25`
- Phase 7: `sentence-transformers` (CrossEncoder — same package as Phase 4)
- Phase 8: `langgraph`, `langchain-groq`, `langchain-core`, `duckduckgo-search`
- Phase 10: `peft`

## Timeline

- Interview is in ~15 days from 2026-08-11. Core timeline (Phases 3–5, 5.5, 8, 9)
  targets **4 days** of paced learning. Phases 6–7 (hybrid search + reranker) are
  now built on top of the working RAG app. Phase 10 (LoRA fine-tuning) is done;
  deployment extras (Docker, MLflow, AWS) remain deferred.
- Resume bullets should only claim what's actually built and runnable at the time
  (see "Who this is for" / working agreement below) - update the resume text as
  each phase lands, not before.

## Open items / what's needed from the user

- A free `GROQ_API_KEY` from console.groq.com, needed before Milestone 4 (not
  before).

## Working agreement

- The user does not write code themselves; the agent writes it and then explains
  concept + code + interview relevance before moving on.
- Build and run one phase fully before starting the next.
- **Keep code very small and simple** — a beginner should be able to read every file
  in a few minutes. Prefer 1-2 short files per phase over many abstract modules.
  No over-engineering, no long docstrings in code, no typing-heavy patterns.
- The `venv/` folder is auto-generated by Python (installed packages). It is NOT
  part of the project — ignore it. It is listed in `.gitignore`.
