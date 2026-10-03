# BM25 sparse keyword index over ingested chunks (Phase 6).

import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

DEFAULT_BM25_PATH = Path(__file__).resolve().parents[1] / "chroma_data" / "bm25_index.pkl"


class BM25Index:
    def __init__(self, persist_path=None):
        self.persist_path = Path(persist_path or DEFAULT_BM25_PATH)
        self.chunks = []
        self.bm25 = None
        self._load()

    def _tokenize(self, text):
        return text.lower().split()

    def _rebuild(self):
        if not self.chunks:
            self.bm25 = None
            return
        corpus = [self._tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus)

    def _save(self):
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        with self.persist_path.open("wb") as f:
            pickle.dump(self.chunks, f)

    def _load(self):
        if not self.persist_path.exists():
            return
        with self.persist_path.open("rb") as f:
            self.chunks = pickle.load(f)
        self._rebuild()

    def build(self, chunks):
        self.chunks = [
            {
                "id": c["id"],
                "text": c["text"],
                "source": c["source"],
                "page": c["page"],
            }
            for c in chunks
        ]
        self._rebuild()
        self._save()
        return len(self.chunks)

    def add_chunks(self, chunks):
        if not chunks:
            return 0

        existing_ids = {c["id"] for c in self.chunks}
        added = 0
        for chunk in chunks:
            if chunk["id"] in existing_ids:
                continue
            self.chunks.append(
                {
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                }
            )
            existing_ids.add(chunk["id"])
            added += 1

        if added:
            self._rebuild()
            self._save()
        return added

    def query(self, query_text, top_k=3):
        if not self.bm25:
            return []

        scores = self.bm25.get_scores(self._tokenize(query_text))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

        hits = []
        for idx, score in ranked[:top_k]:
            if score <= 0:
                break
            chunk = self.chunks[idx]
            hits.append(
                {
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "score": float(score),
                }
            )
        return hits

    def search(self, query_text, top_k=3):
        return self.query(query_text, top_k=top_k)

    def count(self):
        return len(self.chunks)

    def clear(self):
        self.chunks = []
        self.bm25 = None
        if self.persist_path.exists():
            self.persist_path.unlink()
