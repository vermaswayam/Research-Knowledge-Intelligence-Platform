# Ingest one PDF: parse -> chunk -> store in Chroma.
# Run: python phase5_rag_app/ingest_pdf.py path/to/file.pdf

import sys
from pathlib import Path

PHASE5_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PHASE5_DIR))

from ingestion.chunker import chunk_pages
from ingestion.pdf_parser import extract_text_from_pdf
from vectorstore.chroma_store import ChromaStore


def ingest_pdf(pdf_path, store=None):
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(path)

    store = store or ChromaStore()
    pages = extract_text_from_pdf(path)
    if not pages:
        print(f"No text extracted from {path.name}")
        return 0

    chunks = chunk_pages(pages, source_file=path.name)
    count = store.add_chunks(chunks)
    print(f"Ingested {count} chunks from {path.name} (total in store: {store.count()})")
    return count


def main():
    if len(sys.argv) < 2:
        print("Usage: python phase5_rag_app/ingest_pdf.py <pdf_path>")
        sys.exit(1)

    ingest_pdf(sys.argv[1])


if __name__ == "__main__":
    main()
