# AI Research & Knowledge Intelligence Platform

**Live demo:** https://research-knowledge-intelligence-platform-nyc9wgkadnuhzysclgs7y.streamlit.app/

An end-to-end AI knowledge system for technical documents: upload PDFs, index them, retrieve relevant passages, and generate grounded answers with citations. The repository also includes a tool-using agent, an MCP server, a retrieval evaluation suite, and supporting ML experiments built from fundamentals to applied GenAI.

This project was built in stages: PyTorch basics, transformer internals, semantic search, then a full Retrieval-Augmented Generation (RAG) product with hybrid retrieval, reranking, agent workflows, and evaluation.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the build roadmap and milestone history.

## What this project does

- Ingests technical PDFs and converts them into searchable chunks with source metadata.
- Stores semantic embeddings in Chroma and maintains a sparse BM25 index for keyword retrieval.
- Answers natural-language questions using retrieved passages and a hosted LLM, with inline citations mapped back to file and page.
- Supports multiple interfaces: Streamlit UI, FastAPI backend, CLI ingestion, MCP tools, and a LangGraph research agent.
- Measures retrieval and answer quality with an evaluation harness and a small golden Q&A set.

## Core capabilities

- **Grounded RAG Q&A**: answers are generated from retrieved passages instead of relying only on model memory.
- **Hybrid retrieval**: combines dense vector retrieval with BM25 sparse retrieval.
- **Reranking**: cross-encoder rescoring improves passage ordering before generation.
- **Citations**: answers include numbered references tied to source file and page.
- **Agent workflows**: a LangGraph ReAct agent can search documents, search the web, calculate, and summarize.
- **MCP integration**: the same retrieval and ask logic is exposed as MCP tools for compatible clients.
- **Evaluation**: compare retrieval modes and measure relevance/faithfulness.
- **Learning track**: foundational experiments explain the ML ideas behind the product.

## High-level architecture

```text
PDF Upload
  -> Text extraction (pypdf)
  -> Chunking with overlap
  -> Embedding + metadata storage in Chroma
  -> Sparse indexing with BM25

User Question
  -> Vector retrieval + BM25 retrieval
  -> Reciprocal Rank Fusion (RRF)
  -> Cross-encoder reranking
  -> Prompt assembly from top chunks
  -> Groq-hosted LLM generation
  -> Answer with citations
```

### Main request paths

1. **Ingest path**
   - `app/ingest_pdf.py`
   - `app/ingestion/pdf_parser.py`
   - `app/ingestion/chunker.py`
   - `app/vectorstore/chroma_store.py`
   - `app/retrieval/bm25_index.py`

2. **Question-answering path**
   - `app/retrieval/retriever.py`
   - `app/retrieval/hybrid.py`
   - `app/retrieval/reranker.py`
   - `app/generation/answer_generator.py`

3. **Tool/agent path**
   - `app/tools.py`
   - `app/mcp_server.py`
   - `agent/agent.py`

## Repository structure

```text
app/
  api/                  FastAPI backend (`/upload`, `/ask`)
  generation/           Prompt building, Groq calls, citation extraction
  ingestion/            PDF parsing and chunking
  retrieval/            BM25, hybrid search, reranker, retrieval entry point
  ui/                   Streamlit app + interactive learning demos
  vectorstore/          Chroma wrapper for persistent semantic search
  ingest_pdf.py         CLI ingestion entry point
  mcp_server.py         MCP server exposing search and ask tools
  tools.py              Shared tool implementations used by MCP and agent

agent/
  agent.py              LangGraph ReAct agent with document, web, math, summary tools

evaluation/
  evaluate.py           Retrieval and generation evaluation runner
  metrics.py            Recall@K, Precision@K, MRR, NDCG, token-F1, faithfulness
  golden_qa.json        Small labeled test set

experiments/
  neural_net_basics/            Feed-forward classifier in PyTorch
  transformer_from_scratch/     Minimal transformer implementation
  document_classifier/          DistilBERT fine-tuning example
  embeddings_search/            Sentence-transformer semantic search
  lora_finetuning/              LoRA/PEFT adaptation demo

data/
  sample_papers/        Sample PDFs for local testing
```

## Technical design

### Ingestion

- `pypdf` extracts text page by page.
- Pages are split into overlapping chunks so context is not lost at boundaries.
- Each chunk stores:
  - chunk id
  - chunk text
  - source filename
  - page number
- Chunks are written to:
  - **Chroma** for semantic retrieval
  - **BM25** index for keyword retrieval

### Retrieval

The default retrieval mode is `hybrid_rerank`.

1. Retrieve candidates from Chroma using sentence embeddings.
2. Retrieve candidates from BM25 using token-based ranking.
3. Fuse both rankings with **Reciprocal Rank Fusion (RRF)**.
4. Rerank the fused candidates with a **cross-encoder**.
5. Return the top-K passages for prompt construction.

Supported modes in `retrieve()`:

- `vector`: semantic retrieval only
- `bm25`: keyword retrieval only
- `hybrid`: vector + BM25 fused with RRF
- `hybrid_rerank`: hybrid retrieval followed by cross-encoder reranking

### Generation

- Retrieved chunks are inserted into a grounded prompt.
- The generator instructs the LLM to answer using only the provided passages.
- Citations like `[1]`, `[2]` are extracted and mapped back to source/page metadata.
- The LLM call is isolated behind `generate_answer()` so the provider can be swapped later.

### Agent and tool reuse

The project separates core retrieval/generation logic from tool wrappers:

- `app/tools.py` contains reusable document search, ask, web search, calculation, and summarization tools.
- `app/mcp_server.py` exposes a subset of those capabilities through MCP.
- `agent/agent.py` wraps the same tools with LangGraph/LangChain for tool-using reasoning.

This avoids duplicating the RAG pipeline across clients.

## Tech stack

### Core AI / ML

- Python
- PyTorch
- Hugging Face `transformers`
- `sentence-transformers`
- `peft`
- Groq API

### Retrieval / storage

- ChromaDB
- BM25 (`rank_bm25`)
- Local persistent storage for embeddings and metadata

### Interfaces / orchestration

- FastAPI
- Streamlit
- LangGraph
- LangChain Core
- MCP Python SDK

### Utilities

- `pypdf`
- `python-dotenv`
- `duckduckgo-search`
- `scikit-learn`

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
copy .env.example .env
```

Add your key to `.env`:

```env
GROQ_API_KEY=your_key_here
```

## Quick start

### Option A: Run the Streamlit app

```bash
python data/sample_papers/create_sample_pdfs.py
python app/ingest_pdf.py data/sample_papers/rag_overview.pdf
python app/ingest_pdf.py data/sample_papers/transformers.pdf
python app/ingest_pdf.py data/sample_papers/vector_search.pdf
streamlit run app/ui/app.py
```

### Option B: Run the FastAPI backend

```bash
uvicorn app.api.main:app --reload
```

Available endpoints:

- `GET /` -> health check and current chunk count
- `POST /upload` -> upload a PDF file
- `POST /ask` -> ask a question with optional `top_k` and retrieval `mode`

Example request:

```bash
curl -X POST http://127.0.0.1:8000/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What is RAG?\",\"top_k\":3,\"mode\":\"hybrid_rerank\"}"
```

### Option C: Ingest a PDF from CLI

```bash
python app/ingest_pdf.py path/to/file.pdf
```

## MCP server

Expose the knowledge base as MCP tools:

```bash
mcp dev app/mcp_server.py
```

Tools exposed:

- `search_documents(query, k=3)`
- `ask_question(query)`

This allows compatible AI clients to query the same indexed documents without building another API wrapper.

## Agent

Run the LangGraph research agent:

```bash
python agent/agent.py "What is RAG according to my papers?"
```

Available tools:

- `search_documents`
- `search_web`
- `calculate`
- `summarize`

The agent is useful when the question needs more than the fixed RAG pipeline, especially when combining uploaded documents with public web context.

## Evaluation

The repository includes a lightweight RAG evaluation harness.

Run retrieval evaluation:

```bash
python evaluation/evaluate.py
```

Compare retrieval modes:

```bash
python evaluation/evaluate.py --compare-modes
```

Evaluate generation too:

```bash
python evaluation/evaluate.py --with-generation
```

Metrics implemented:

- Recall@K
- Precision@K
- MRR
- NDCG
- Answer relevance (token-level F1 proxy)
- Faithfulness to retrieved context

## Learning and experimentation

This repo is also designed as a learning progression toward AI engineering:

- `experiments/neural_net_basics/`: basic feed-forward training in PyTorch
- `experiments/transformer_from_scratch/`: attention, positional encoding, and transformer blocks
- `experiments/document_classifier/`: DistilBERT classification workflow
- `experiments/embeddings_search/`: semantic search with sentence embeddings
- `experiments/lora_finetuning/`: parameter-efficient fine-tuning with LoRA

The Streamlit app includes a **How it works** page that connects these experiments back to the production RAG pipeline.

## Current scope and limitations

- Optimized for local development and project-scale experimentation, not large-scale production deployment.
- Uses embedded/local components (for example, Chroma persistence on disk) instead of distributed infrastructure.
- Evaluation is intentionally lightweight and suited for a small test corpus.
- Citation grounding depends on retrieval quality and the model following prompt instructions.

## Documentation map

- `README.md`: top-level project overview
- `PROJECT_PLAN.md`: milestone roadmap and design decisions
- `app/README.md`: detailed RAG pipeline documentation
- `agent/README.md`: LangGraph agent details
- `evaluation/README.md`: evaluation methodology and commands

## Resume-style summary

This project demonstrates:

- end-to-end RAG system design
- hybrid retrieval and reranking
- LLM application engineering
- agent/tool orchestration
- evaluation-driven iteration
- ML fundamentals through applied transformer workflows
