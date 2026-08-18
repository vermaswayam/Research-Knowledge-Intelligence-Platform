# Retrieval and generation metrics for the RAG evaluation suite.

import math
import re

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "it", "that", "this", "with", "by", "from", "as", "be",
    "can", "its", "do", "does", "how", "what", "why", "when", "where", "which",
}


def _tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOP_WORDS and len(w) > 2}


def recall_at_k(retrieved_sources, relevant_sources, k):
    relevant = set(relevant_sources)
    if not relevant:
        return 0.0
    hits = sum(1 for src in retrieved_sources[:k] if src in relevant)
    return hits / len(relevant)


def precision_at_k(retrieved_sources, relevant_sources, k):
    top_k = retrieved_sources[:k]
    if not top_k:
        return 0.0
    relevant = set(relevant_sources)
    hits = sum(1 for src in top_k if src in relevant)
    return hits / len(top_k)


def reciprocal_rank(retrieved_sources, relevant_sources):
    relevant = set(relevant_sources)
    for rank, src in enumerate(retrieved_sources, start=1):
        if src in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_sources, relevant_sources, k):
    relevant = set(relevant_sources)
    top_k = retrieved_sources[:k]

    dcg = 0.0
    for i, src in enumerate(top_k):
        rel = 1 if src in relevant else 0
        dcg += rel / math.log2(i + 2)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def token_f1(generated, reference):
    gen = _tokens(generated)
    ref = _tokens(reference)
    if not ref:
        return 0.0
    overlap = gen & ref
    if not overlap:
        return 0.0
    precision = len(overlap) / len(gen) if gen else 0.0
    recall = len(overlap) / len(ref)
    return 2 * precision * recall / (precision + recall)


def faithfulness(answer, chunks):
    answer_tokens = _tokens(answer)
    if not answer_tokens:
        return 0.0
    context = " ".join(chunk["text"] for chunk in chunks)
    context_tokens = _tokens(context)
    supported = answer_tokens & context_tokens
    return len(supported) / len(answer_tokens)
