# PDF -> list of {page, text} dicts (one entry per page).

from pathlib import Path

from pypdf import PdfReader


def extract_text_from_pdf(pdf_path):
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    pages = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": page_num, "text": text})

    return pages
