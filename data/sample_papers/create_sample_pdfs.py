# One-shot script to create 3 small sample PDFs for testing.
# Run once: python data/sample_papers/create_sample_pdfs.py

from pathlib import Path

try:
    from fpdf import FPDF
except ImportError:
    print("Install fpdf2 first: pip install fpdf2")
    raise

OUTPUT_DIR = Path(__file__).parent

SAMPLES = [
    (
        "rag_overview.pdf",
        "Retrieval-Augmented Generation (RAG)\n\n"
        "Retrieval-augmented generation combines a retriever with a large language model. "
        "The retriever finds relevant passages from a document store. Those passages are "
        "inserted into the LLM prompt as context. The model then generates an answer grounded "
        "in the retrieved sources instead of relying only on its training memory.\n\n"
        "RAG reduces hallucinations because the model can cite specific documents. It also "
        "lets you update knowledge by adding new PDFs without retraining the LLM.",
    ),
    (
        "transformers.pdf",
        "Transformer Architecture\n\n"
        "Transformers replace recurrence with self-attention. Every token can attend to "
        "every other token in one parallel step. Multi-head attention runs several attention "
        "patterns at once, each learning different relationships. Positional encodings inject "
        "order information because attention itself is permutation-invariant.\n\n"
        "A transformer block stacks multi-head self-attention, a feed-forward network, "
        "residual connections, and layer normalization. This design powers modern LLMs "
        "and embedding models like sentence-transformers.",
    ),
    (
        "vector_search.pdf",
        "Dense Vector Search\n\n"
        "Dense retrieval embeds queries and documents into the same vector space using "
        "a sentence-transformer model. Similar meaning maps to nearby vectors even when "
        "the exact words differ. Search becomes a nearest-neighbor lookup: rank documents "
        "by cosine similarity to the query embedding.\n\n"
        "Vector databases like Chroma persist embeddings and metadata (source file, page "
        "number) so you can retrieve top-K chunks and pass them to an LLM for answer "
        "generation with traceable citations.",
    ),
]


def make_pdf(filename, text):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)

    for line in text.split("\n"):
        if not line.strip():
            pdf.ln(4)
            continue
        pdf.multi_cell(0, 8, line)

    pdf.output(str(OUTPUT_DIR / filename))


def main():
    for filename, text in SAMPLES:
        make_pdf(filename, text)
        print(f"Created {OUTPUT_DIR / filename}")


if __name__ == "__main__":
    main()
