# FastAPI backend: upload PDFs and ask questions.
# Run: uvicorn app.api.main:app --reload

import shutil
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from generation.answer_generator import ask_question
from ingest_pdf import ingest_pdf
from retrieval.bm25_index import BM25Index
from retrieval.retriever import retrieve
from vectorstore.chroma_store import ChromaStore

UPLOAD_DIR = APP_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Knowledge Base Intelligence API")
store = ChromaStore()
bm25_index = BM25Index()
if bm25_index.count() != store.count() and store.count() > 0:
    bm25_index.build(store.get_all_chunks())


class AskRequest(BaseModel):
    question: str
    top_k: int = 3
    mode: str = "hybrid_rerank"


@app.get("/")
def root():
    return {"status": "ok", "chunks_in_store": store.count()}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = UPLOAD_DIR / file.filename
    with save_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    count = ingest_pdf(save_path, store=store, bm25_index=bm25_index)
    return {
        "filename": file.filename,
        "chunks_added": count,
        "total_chunks": store.count(),
    }


@app.post("/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    chunks = retrieve(
        question, store, top_k=req.top_k, bm25_index=bm25_index, mode=req.mode
    )
    result = ask_question(question, chunks)
    return result
