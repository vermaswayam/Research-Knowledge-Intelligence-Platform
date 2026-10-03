# Ingest one PDF: parse -> chunk -> store in Chroma.
# Run: python app/ingest_pdf.py path/to/file.pdf

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from ingestion.chunker import chunk_pages
from ingestion.pdf_parser import extract_text_from_pdf
from retrieval.bm25_index import BM25Index
from vectorstore.chroma_store import ChromaStore


def ingest_pdf(pdf_path, store=None, bm25_index=None, on_progress=None):
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.stat().st_size == 0:
        raise ValueError(f"{path.name} is empty — try re-uploading the file.")

    store = store or ChromaStore()
    bm25_index = bm25_index if bm25_index is not None else BM25Index()

    if on_progress:
        on_progress(0.15, f"Reading {path.name}...")
    pages = extract_text_from_pdf(path)
    if not pages:
        raise ValueError(f"No text extracted from {path.name} (scanned PDF or empty file).")

    if on_progress:
        on_progress(0.45, f"Chunking {len(pages)} page(s)...")
    chunks = chunk_pages(pages, source_file=path.name)
    if not chunks:
        raise ValueError(f"No chunks created from {path.name}.")

    if on_progress:
        on_progress(0.7, f"Embedding {len(chunks)} chunk(s)...")
    count = store.add_chunks(chunks)
    bm25_index.add_chunks(chunks)

    if on_progress:
        on_progress(1.0, f"Done — {count} chunk(s) from {path.name}")
    print(f"Ingested {count} chunks from {path.name} (total in store: {store.count()})")
    return count


def main():
    if len(sys.argv) < 2:
        print("Usage: python app/ingest_pdf.py <pdf_path>")
        sys.exit(1)

    ingest_pdf(sys.argv[1])


if __name__ == "__main__":
    main()
