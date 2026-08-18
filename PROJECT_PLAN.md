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
  `sentence-transformers`, Chroma, BM25 (later), FastAPI, Streamlit.
- Build order is **staged**: from-scratch fundamentals first (Phases 1-2), then real
  transformer models (Phase 3-4), then the actual RAG product (Phase 5). Phases 6-10
  (hybrid search, reranker, agent, evaluation, fine-tuning) are deferred until
  Phase 5 works end-to-end - see "Deferred roadmap" below. Don't build those early.

## Project structure

```
PLAC PROJ/
  phase1_deep_learning_basics/
    neural_net.py          # PyTorch nn.Module: Linear + ReLU + Linear
    train_digits.py        # standard PyTorch training loop on digits dataset
    README.md              # what each concept means + results
  phase2_transformer_from_scratch/
    transformer.py         # attention + multi-head + pos encoding + block + model
    train_toy_task.py      # train tiny transformer to reverse digit sequences
    README.md
  phase3_document_classifier/
    classify.py            # HF BERT + classification head, fine-tune on small dataset
    README.md
  phase4_embeddings_search/
    embed_documents.py     # sentence-transformers embeddings
    semantic_search.py     # cosine similarity search demo
    README.md
  phase5_rag_app/          # the actual "product" - v1 deliverable
    ingestion/
      pdf_parser.py         # PDF -> raw text (pypdf)
      chunker.py            # text -> overlapping chunks + metadata
    vectorstore/
      chroma_store.py       # wraps Chroma: add / query
    retrieval/
      retriever.py          # top-K retrieval
    generation/
      answer_generator.py   # builds prompt from chunks, calls Groq, extracts citations
    api/
      main.py                # FastAPI: /upload, /ask endpoints
    ui/
      app.py                 # Streamlit UI: upload PDFs, ask questions, show answer + sources
    mcp_server.py            # MCP server: exposes search_documents/ask_question as tools
    tools.py                 # shared tool implementations (MCP + Phase 8 agent)
    README.md
  phase8_agent/              # LangGraph agent with tools
    agent.py                 # ReAct agent: search_documents, search_web, calculate, summarize
    README.md
  phase9_evaluation/         # RAG evaluation suite
    golden_qa.json           # labeled Q&A set (6 questions, 3 sample PDFs)
    metrics.py               # Recall@K, Precision@K, MRR, NDCG, faithfulness, token F1
    evaluate.py              # run retrieval (+ optional generation) metrics
    README.md
  data/sample_papers/       # a few sample PDFs for testing
  requirements.txt
  .env.example                # GROQ_API_KEY=...
  README.md                   # top-level project overview + how to run each phase
  PROJECT_PLAN.md             # this file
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
- Built: `phase5_rag_app/` with ingestion, Chroma store, retriever, Groq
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
- Deliverable: run with `mcp dev phase5_rag_app/mcp_server.py` and connect from
  Claude Desktop or Cursor's MCP settings to ask questions about the uploaded
  papers directly from a chat client. Skippable without blocking Phase 6+.
- Built: `phase5_rag_app/mcp_server.py` with `MCPServer` + stdio transport;
  dependency `mcp[cli]` in `requirements.txt`.

## Roadmap after Milestone 4/4.5 (in scope for the 4-day interview timeline)

- **Phase 8**: Agent with tools (`search_documents`, `search_web`, `calculate`,
  `summarize`) orchestrated with LangGraph. Reuses the same tool definitions
  from Phase 5.5's MCP server instead of redefining `search_documents`/
  `ask_question` from scratch. ✅ DONE — `phase8_agent/agent.py` +
  shared `phase5_rag_app/tools.py`; MCP server updated to import from tools.
- **Phase 9**: Evaluation suite - Recall@K, Precision@K, MRR, NDCG for retrieval;
  faithfulness/answer relevance for generation. A simplified version (small
  golden Q&A set, vector-only, no hybrid/reranker comparison) is enough for the
  interview timeline. ✅ DONE — `phase9_evaluation/` with 6-question golden set,
  `metrics.py`, and `evaluate.py` (retrieval by default; `--with-generation`
  for Groq-based answer scoring).

## Deferred roadmap (out of scope for the interview timeline)

- **Phase 6**: Hybrid search - BM25 (sparse) + vector (dense) combined via
  Reciprocal Rank Fusion.
- **Phase 7**: Cross-encoder reranker on top of hybrid retrieval results.
- **Phase 10**: Fine-tune a small transformer with LoRA/PEFT, compare base vs
  fine-tuned.
- **Later still**: MLflow experiment tracking, Docker, AWS deployment,
  Prometheus/Grafana monitoring.

## Dependencies (grow incrementally per phase)

- Phase 1: `torch`, `numpy`, `scikit-learn`
- Phase 2: `torch`
- Phase 3-4: `transformers`, `datasets`, `sentence-transformers`
- Phase 5: `chromadb`, `pypdf`, `fastapi`, `uvicorn`, `streamlit`, `groq`,
  `python-dotenv`
- Phase 5.5: `mcp` (official Python MCP SDK)
- Phase 8: `langgraph`, `langchain-groq`, `langchain-core`, `duckduckgo-search`

## Timeline

- Interview is in ~15 days from 2026-08-11. Target: finish Phases 3, 4, 5, and 5.5
  (document classifier, embeddings search, RAG app, MCP server) plus Phase 8
  (LangGraph agent) and Phase 9 (evaluation suite) within **4 days**, paced so
  each phase is actually understood and explainable in an interview - not rushed
  into unexplainable code. This means Phases 6-7 (hybrid search, reranker) and
  Phase 10 (fine-tuning) stay deferred/out of scope for the interview timeline.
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
