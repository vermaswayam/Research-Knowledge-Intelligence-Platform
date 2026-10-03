# RAG App with Citations

The full pipeline: **PDF → chunks → Chroma → retrieve top-K → Groq LLM → answer with citations**. Upload research PDFs, ask questions, get grounded answers with source file and page references.

## Folder layout

```
app/
  ingestion/
    pdf_parser.py       # PDF -> page text (pypdf)
    chunker.py          # page text -> overlapping chunks + metadata
  vectorstore/
    chroma_store.py     # Chroma: add chunks, semantic query
  retrieval/
    retriever.py        # top-K retrieval (vector / hybrid / rerank)
    bm25_index.py       # BM25 keyword index
    hybrid.py           # RRF fusion of vector + BM25
    reranker.py         # cross-encoder reranker
  generation/
    answer_generator.py # prompt + Groq call + citation extraction
  api/
    main.py             # FastAPI: POST /upload, POST /ask
  ui/
    app.py              # Streamlit UI
  ingest_pdf.py         # CLI to ingest one PDF
```

## Setup

```bash
# from project root, venv active
pip install chromadb pypdf fastapi uvicorn streamlit groq python-dotenv python-multipart

# add your Groq key (free at console.groq.com)
copy .env.example .env
# edit .env -> GROQ_API_KEY=...
```

## Quick test (CLI)

```bash
# create 3 sample PDFs (one-time)
pip install fpdf2
python data/sample_papers/create_sample_pdfs.py

# ingest them
python app/ingest_pdf.py data/sample_papers/rag_overview.pdf
python app/ingest_pdf.py data/sample_papers/transformers.pdf
python app/ingest_pdf.py data/sample_papers/vector_search.pdf
```

## Run the Streamlit UI (easiest)

```bash
streamlit run app/ui/app.py
```

Upload PDFs in the sidebar, type a question, click **Ask**. You'll see the LLM answer plus source file + page citations.

### How it works — ML background

The Streamlit app has a second page: **How it works** in the sidebar. It shows the ML building blocks behind the RAG pipeline:

| Tab | What it shows | Role in the RAG app |
|-----|---------------|---------------------|
| Overview | Full pipeline map | Connects each piece to ingest → retrieve → generate |
| PyTorch basics | Digit classifier training loop | Foundation for how models learn |
| Transformers | Self-attention built from scratch | Powers embeddings + the Groq LLM |
| Fine-tuning BERT | Topic classifier on DistilBERT | Same Hugging Face pattern as the embedding model |
| Semantic search | Cosine similarity retrieval | **Same model** Chroma uses (`all-MiniLM-L6-v2`) |
| LoRA | Parameter-efficient fine-tuning | Efficient way to adapt models to a custom domain |

Code: `app/ui/learning_demos.py` + `app/ui/demo_backend.py`.

## Run the FastAPI backend

```bash
uvicorn app.api.main:app --reload
```

- `GET /` — health check + chunk count
- `POST /upload` — upload a PDF (multipart form, field name `file`)
- `POST /ask` — JSON body: `{"question": "...", "top_k": 3}`

Example with curl:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"What is RAG?\"}"
```

## How the pipeline works

1. **Ingestion** — `pypdf` extracts text per page. The chunker splits long pages into ~500-char windows with 100-char overlap so sentences aren't cut off at page boundaries only.
2. **Embedding + storage** — Chroma embeds each chunk with `all-MiniLM-L6-v2` and stores text + metadata (`source`, `page`).
3. **Retrieval** — hybrid by default: vector (Chroma) + BM25 keyword search fused with RRF, then cross-encoder reranking (see below).
4. **Generation** — Chunks are numbered `[1]`, `[2]`, … in the prompt. Groq generates an answer citing those numbers. Citations map back to source file + page.

## Retrieval (hybrid search + reranker)

Vector search alone is strong on paraphrases but can miss exact keywords (titles, acronyms). The default pipeline combines both and reranks:

```
Query
  → vector top-20 + BM25 top-20
  → RRF fusion
  → cross-encoder scores each (query, passage) pair
  → return top-K
```

| File | Role |
|------|------|
| `retrieval/bm25_index.py` | BM25Okapi keyword index over ingested chunks |
| `retrieval/hybrid.py` | Vector + BM25 fused with Reciprocal Rank Fusion (RRF) |
| `retrieval/reranker.py` | `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` |
| `retrieval/retriever.py` | Entry point; default mode is `hybrid_rerank` |

**Modes in `retrieve()`:** `vector` (Chroma only), `hybrid` (BM25 + vector + RRF), `hybrid_rerank` (hybrid then cross-encoder — default).

Compare modes on the test Q&A set:

```bash
python evaluation/evaluate.py --compare-modes
```

## Core concepts

| Concept | Where in code |
|---------|---------------|
| **RAG** | Retrieve first, then generate — `retriever.py` + `answer_generator.py` |
| **Chunking with overlap** | `chunker.py` — avoids losing context at chunk boundaries |
| **Vector DB** | `chroma_store.py` — persistent embeddings + metadata |
| **Hybrid retrieval** | `retrieval/hybrid.py` — BM25 + vector merged with RRF |
| **Reranker** | `retrieval/reranker.py` — cross-encoder re-scores top candidates |
| **Grounded answers** | Prompt says "use ONLY these passages" + inline `[1]` citations |
| **Swappable LLM** | `generate_answer()` in `answer_generator.py` — one function to swap Groq for Gemini/Ollama |
| **Embedding model** | `all-MiniLM-L6-v2` via Chroma's SentenceTransformerEmbeddingFunction |

## MCP server

Expose the same pipeline as MCP tools so Cursor or Claude Desktop can query your papers from chat.

```bash
pip install "mcp[cli]"
mcp dev app/mcp_server.py
```

**Tools exposed:**

| Tool | What it does |
|------|--------------|
| `search_documents(query, k=3)` | Top-K chunks with source file + page |
| `ask_question(query)` | Full RAG answer with citations |

**Connect in Cursor** — add to MCP settings (project root as cwd):

```json
{
  "mcpServers": {
    "research-rag": {
      "command": "python",
      "args": ["-m", "mcp", "run", "app/mcp_server.py"]
    }
  }
}
```

Ingest PDFs first (CLI or Streamlit) so Chroma has documents before asking questions.
