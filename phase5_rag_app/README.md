# Phase 5: RAG App with Citations

The full pipeline: **PDF → chunks → Chroma → retrieve top-K → Groq LLM → answer with citations**. This is the resume-worthy milestone — a working document Q&A system.

## Folder layout

```
phase5_rag_app/
  ingestion/
    pdf_parser.py       # PDF -> page text (pypdf)
    chunker.py          # page text -> overlapping chunks + metadata
  vectorstore/
    chroma_store.py     # Chroma: add chunks, semantic query
  retrieval/
    retriever.py        # top-K retrieval wrapper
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
python phase5_rag_app/ingest_pdf.py data/sample_papers/rag_overview.pdf
python phase5_rag_app/ingest_pdf.py data/sample_papers/transformers.pdf
python phase5_rag_app/ingest_pdf.py data/sample_papers/vector_search.pdf
```

## Run the Streamlit UI (easiest)

```bash
streamlit run phase5_rag_app/ui/app.py
```

Upload PDFs in the sidebar, type a question, click **Ask**. You'll see the LLM answer plus source file + page citations.

## Run the FastAPI backend

```bash
uvicorn phase5_rag_app.api.main:app --reload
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
2. **Embedding + storage** — Chroma embeds each chunk with `all-MiniLM-L6-v2` (same model as Phase 4) and stores text + metadata (`source`, `page`).
3. **Retrieval** — Your question is embedded with the same model; Chroma returns the top-K most similar chunks (cosine distance).
4. **Generation** — Chunks are numbered `[1]`, `[2]`, … in the prompt. Groq's `llama-3.1-8b-instant` generates an answer citing those numbers. We map citations back to source file + page.

## Key ideas (interview gold)

| Concept | Where in code |
|---------|---------------|
| **RAG** | Retrieve first, then generate — `retriever.py` + `answer_generator.py` |
| **Chunking with overlap** | `chunker.py` — avoids losing context at chunk boundaries |
| **Vector DB** | `chroma_store.py` — persistent embeddings + metadata |
| **Grounded answers** | Prompt says "use ONLY these passages" + inline `[1]` citations |
| **Swappable LLM** | `generate_answer()` in `answer_generator.py` — one function to swap Groq for Gemini/Ollama |
| **Same embedding model as Phase 4** | `all-MiniLM-L6-v2` via Chroma's SentenceTransformerEmbeddingFunction |

## How earlier phases connect

| Phase | Role in Phase 5 |
|-------|-----------------|
| 1–2 | Neural nets + attention — foundation for understanding transformers |
| 3 | Fine-tuned BERT — same HF ecosystem as sentence-transformers |
| 4 | Cosine similarity retrieval — now backed by Chroma instead of NumPy |
| **5 (here)** | Full product: ingest, store, retrieve, generate with citations |

## Phase 5.5: MCP server

Expose the same pipeline as MCP tools so Cursor or Claude Desktop can query your papers from chat.

```bash
pip install "mcp[cli]"
mcp dev phase5_rag_app/mcp_server.py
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
      "args": ["-m", "mcp", "run", "phase5_rag_app/mcp_server.py"]
    }
  }
}
```

Ingest PDFs first (CLI or Streamlit) so Chroma has documents before asking questions.

## What's next

Phase 9: evaluation suite — Recall@K, MRR, faithfulness metrics on a small golden Q&A set.
