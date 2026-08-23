# Phase 4: Turn text into embedding vectors with sentence-transformers.
# Run: python experiments/embeddings_search/embed_documents.py

from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDINGS_PATH = Path(__file__).parent / "document_embeddings.npz"

# Small set of research-style snippets (same topics as Phase 3, but longer passages).
DOCUMENTS = [
    {
        "title": "Transformer architecture",
        "text": (
            "Transformers replace recurrence with self-attention so every token can "
            "directly attend to every other token. Multi-head attention learns "
            "different relationship patterns in parallel, and positional encodings "
            "inject order information into the model."
        ),
    },
    {
        "title": "Retrieval-augmented generation",
        "text": (
            "Retrieval-augmented generation (RAG) retrieves relevant passages from a "
            "document store, injects them into the LLM prompt as context, and generates "
            "an answer grounded in those sources instead of relying on parametric "
            "memory alone."
        ),
    },
    {
        "title": "Dense vector search",
        "text": (
            "Dense retrieval embeds queries and documents into the same vector space. "
            "Similar meaning maps to nearby vectors even when the exact words differ, "
            "which is why cosine similarity over embeddings beats plain keyword match "
            "for semantic search."
        ),
    },
    {
        "title": "Fine-tuning pretrained models",
        "text": (
            "Fine-tuning starts from a pretrained transformer and updates its weights "
            "on a smaller labeled dataset for a downstream task such as classification "
            "or question answering, instead of training millions of parameters from "
            "random initialization."
        ),
    },
    {
        "title": "Market volatility",
        "text": (
            "Stock markets often react sharply to central bank rate decisions and "
            "inflation reports. Investors rebalance portfolios when bond yields rise "
            "because higher rates make fixed-income assets more attractive relative "
            "to equities."
        ),
    },
    {
        "title": "Clinical trials",
        "text": (
            "Randomized clinical trials compare a new treatment against a control "
            "group to measure efficacy and safety. Regulatory approval depends on "
            "statistically significant outcomes and careful monitoring of adverse "
            "events in participants."
        ),
    },
    {
        "title": "Network security",
        "text": (
            "Modern security programs combine encryption, multi-factor authentication, "
            "and intrusion detection. Penetration testing simulates attacker behavior "
            "to find misconfigurations before criminals exploit them."
        ),
    },
    {
        "title": "Convolutional neural networks",
        "text": (
            "Convolutional neural networks apply small learned filters across an image "
            "to detect local patterns like edges and textures. Stacked conv layers "
            "build hierarchical features used for image classification and object "
            "detection."
        ),
    },
]


def embed_documents(model, documents):
    texts = [doc["text"] for doc in documents]
    # normalize_embeddings=True makes cosine similarity equal to a dot product.
    return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)


def save_embeddings(path, documents, embeddings):
    np.savez(
        path,
        titles=np.array([doc["title"] for doc in documents]),
        texts=np.array([doc["text"] for doc in documents]),
        embeddings=embeddings,
    )


def main():
    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    embeddings = embed_documents(model, DOCUMENTS)
    save_embeddings(EMBEDDINGS_PATH, DOCUMENTS, embeddings)

    print(f"Embedded {len(DOCUMENTS)} documents")
    print(f"Embedding shape: {embeddings.shape}  (docs x dimensions)")
    print(f"Saved to: {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
