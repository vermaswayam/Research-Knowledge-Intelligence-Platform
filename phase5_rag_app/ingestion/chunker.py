# Split page text into overlapping chunks with source metadata.


def chunk_pages(pages, source_file, chunk_size=500, overlap=100):
    chunks = []
    chunk_id = 0

    for page in pages:
        text = page["text"]
        page_num = page["page"]
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "id": f"{source_file}_p{page_num}_{chunk_id}",
                        "text": chunk_text,
                        "source": source_file,
                        "page": page_num,
                    }
                )
                chunk_id += 1

            if end >= len(text):
                break
            start += chunk_size - overlap

    return chunks
