# Phase 9: Evaluate RAG retrieval + generation on a small golden Q&A set.
# Run: python evaluation/evaluate.py
#      python evaluation/evaluate.py --with-generation

import argparse
import json
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from generation.answer_generator import ask_question
from metrics import (
    faithfulness,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)
from retrieval.bm25_index import BM25Index
from retrieval.retriever import retrieve
from vectorstore.chroma_store import ChromaStore

GOLDEN_PATH = Path(__file__).parent / "golden_qa.json"
DEFAULT_K = 3


def get_bm25_for_eval(store):
    index = BM25Index()
    if store.count() > 0:
        index.build(store.get_all_chunks())
    return index


def unique_sources_in_order(sources):
    seen = set()
    ordered = []
    for src in sources:
        if src not in seen:
            seen.add(src)
            ordered.append(src)
    return ordered


def load_golden_set():
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        return json.load(f)


def evaluate_retrieval(golden_set, store, bm25_index, k=DEFAULT_K, mode="hybrid_rerank"):
    per_query = []
    totals = {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}

    for item in golden_set:
        hits = retrieve(
            item["question"], store, top_k=k, bm25_index=bm25_index, mode=mode
        )
        retrieved_sources = unique_sources_in_order(hit["source"] for hit in hits)
        relevant = item["relevant_sources"]

        scores = {
            "question": item["question"],
            "retrieved": retrieved_sources,
            "recall": recall_at_k(retrieved_sources, relevant, k),
            "precision": precision_at_k(retrieved_sources, relevant, k),
            "mrr": reciprocal_rank(retrieved_sources, relevant),
            "ndcg": ndcg_at_k(retrieved_sources, relevant, k),
        }
        per_query.append(scores)

        for key in totals:
            totals[key] += scores[key]

    n = len(golden_set)
    averages = {key: totals[key] / n for key in totals}
    return per_query, averages


def evaluate_generation(golden_set, store, bm25_index, k=DEFAULT_K, mode="hybrid_rerank"):
    per_query = []
    totals = {"answer_relevance": 0.0, "faithfulness": 0.0}

    for item in golden_set:
        chunks = retrieve(
            item["question"], store, top_k=k, bm25_index=bm25_index, mode=mode
        )
        result = ask_question(item["question"], chunks)
        answer = result["answer"]

        scores = {
            "question": item["question"],
            "answer_relevance": token_f1(answer, item["reference_answer"]),
            "faithfulness": faithfulness(answer, chunks),
        }
        per_query.append(scores)

        totals["answer_relevance"] += scores["answer_relevance"]
        totals["faithfulness"] += scores["faithfulness"]

    n = len(golden_set)
    averages = {key: totals[key] / n for key in totals}
    return per_query, averages


def print_retrieval_report(per_query, averages, k, mode="hybrid_rerank"):
    print(f"\n{'=' * 72}")
    print(f"RETRIEVAL METRICS  (mode={mode}, K={k}, {len(per_query)} questions)")
    print(f"{'=' * 72}")

    for row in per_query:
        print(f"\nQ: {row['question']}")
        print(f"   Retrieved: {row['retrieved']}")
        print(
            f"   Recall@{k}={row['recall']:.2f}  "
            f"Precision@{k}={row['precision']:.2f}  "
            f"MRR={row['mrr']:.2f}  "
            f"NDCG@{k}={row['ndcg']:.2f}"
        )

    print(f"\n{'-' * 72}")
    print(
        f"Averages:  Recall@{k}={averages['recall']:.2f}  "
        f"Precision@{k}={averages['precision']:.2f}  "
        f"MRR={averages['mrr']:.2f}  "
        f"NDCG@{k}={averages['ndcg']:.2f}"
    )


def print_generation_report(per_query, averages):
    print(f"\n{'=' * 72}")
    print(f"GENERATION METRICS  ({len(per_query)} questions)")
    print(f"{'=' * 72}")

    for row in per_query:
        print(f"\nQ: {row['question']}")
        print(
            f"   Answer relevance (token F1)={row['answer_relevance']:.2f}  "
            f"Faithfulness={row['faithfulness']:.2f}"
        )

    print(f"\n{'-' * 72}")
    print(
        f"Averages:  Answer relevance={averages['answer_relevance']:.2f}  "
        f"Faithfulness={averages['faithfulness']:.2f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and generation.")
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Also call Groq LLM and score answer relevance + faithfulness",
    )
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Top-K for retrieval")
    parser.add_argument(
        "--mode",
        choices=["vector", "hybrid", "hybrid_rerank"],
        default="hybrid_rerank",
        help="Retrieval mode (default: hybrid_rerank)",
    )
    parser.add_argument(
        "--compare-modes",
        action="store_true",
        help="Run vector, hybrid, and hybrid_rerank and print side-by-side averages",
    )
    args = parser.parse_args()

    golden_set = load_golden_set()
    store = ChromaStore()
    bm25_index = get_bm25_for_eval(store)

    if store.count() == 0:
        print("Chroma store is empty. Ingest sample PDFs first:")
        print("  python app/ingest_pdf.py data/sample_papers/rag_overview.pdf")
        print("  python app/ingest_pdf.py data/sample_papers/transformers.pdf")
        print("  python app/ingest_pdf.py data/sample_papers/vector_search.pdf")
        sys.exit(1)

    print(f"Loaded {len(golden_set)} golden Q&A pairs. Chroma has {store.count()} chunks.")

    if args.compare_modes:
        print("\nComparing retrieval modes...")
        for mode in ("vector", "hybrid", "hybrid_rerank"):
            _, averages = evaluate_retrieval(
                golden_set, store, bm25_index, k=args.k, mode=mode
            )
            print(
                f"\n{mode:14s}  Recall@{args.k}={averages['recall']:.2f}  "
                f"Precision@{args.k}={averages['precision']:.2f}  "
                f"MRR={averages['mrr']:.2f}  "
                f"NDCG@{args.k}={averages['ndcg']:.2f}"
            )
        return

    per_query, averages = evaluate_retrieval(
        golden_set, store, bm25_index, k=args.k, mode=args.mode
    )
    print_retrieval_report(per_query, averages, args.k, mode=args.mode)

    if args.with_generation:
        print("\nRunning generation evaluation (calls Groq API)...")
        gen_per_query, gen_averages = evaluate_generation(
            golden_set, store, bm25_index, k=args.k, mode=args.mode
        )
        print_generation_report(gen_per_query, gen_averages)


if __name__ == "__main__":
    main()
