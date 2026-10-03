# Wrap Chroma: add chunks and query by semantic similarity.

import shutil
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parents[1] / "chroma_data"


def _reset_chroma_dir(persist_dir):
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)


class ChromaStore:
    def __init__(self, persist_dir=None, collection_name="research_papers"):
        persist_dir = Path(persist_dir or DEFAULT_CHROMA_DIR)
        persist_dir.mkdir(parents=True, exist_ok=True)

        try:
            self.client = chromadb.PersistentClient(path=str(persist_dir))
        except ValueError as exc:
            if "tenant" not in str(exc).lower():
                raise
            _reset_chroma_dir(persist_dir)
            self.client = chromadb.PersistentClient(path=str(persist_dir))
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=MODEL_NAME
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embed_fn,
        )

    def add_chunks(self, chunks):
        if not chunks:
            return 0

        self.collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[
                {"source": c["source"], "page": c["page"]} for c in chunks
            ],
        )
        return len(chunks)

    def query(self, query_text, top_k=3):
        if self.collection.count() == 0:
            return []

        results = self.collection.query(query_texts=[query_text], n_results=top_k)
        hits = []

        for i in range(len(results["ids"][0])):
            hits.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "source": results["metadatas"][0][i]["source"],
                    "page": results["metadatas"][0][i]["page"],
                    "score": 1 - results["distances"][0][i],
                }
            )

        return hits

    def get_all_chunks(self):
        if self.collection.count() == 0:
            return []

        results = self.collection.get(include=["documents", "metadatas"])
        chunks = []
        for i in range(len(results["ids"])):
            chunks.append(
                {
                    "id": results["ids"][i],
                    "text": results["documents"][i],
                    "source": results["metadatas"][i]["source"],
                    "page": results["metadatas"][i]["page"],
                }
            )
        return chunks

    def count(self):
        return self.collection.count()

    def clear(self):
        name = self.collection.name
        self.client.delete_collection(name)
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=MODEL_NAME
        )
        self.collection = self.client.get_or_create_collection(
            name=name,
            embedding_function=embed_fn,
        )
