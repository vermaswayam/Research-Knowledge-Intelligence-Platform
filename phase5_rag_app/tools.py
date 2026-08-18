# Shared tool implementations used by the MCP server (Phase 5.5) and LangGraph agent (Phase 8).

import ast
import json
import operator
import sys
from pathlib import Path

PHASE5_DIR = Path(__file__).resolve().parent
if str(PHASE5_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE5_DIR))

from generation.answer_generator import ask_question as rag_ask, generate_answer
from retrieval.retriever import retrieve
from vectorstore.chroma_store import ChromaStore

_store = None


def get_store():
    global _store
    if _store is None:
        _store = ChromaStore()
    return _store


def search_documents(query: str, k: int = 3) -> str:
    """Return top-K text chunks from ingested research papers matching the query."""
    chunks = retrieve(query.strip(), get_store(), top_k=k)
    if not chunks:
        return json.dumps(
            {
                "chunks": [],
                "message": "No documents in the knowledge base. Ingest PDFs first.",
            },
            indent=2,
        )
    return json.dumps({"chunks": chunks}, indent=2)


def ask_question(query: str) -> str:
    """Answer a question using retrieved passages from ingested papers, with citations."""
    question = query.strip()
    if not question:
        return json.dumps({"error": "Question cannot be empty."})

    chunks = retrieve(question, get_store(), top_k=3)
    result = rag_ask(question, chunks)
    return json.dumps(result, indent=2)


def search_web(query: str, max_results: int = 3) -> str:
    """Search the public web for recent or general information."""
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        return json.dumps({"error": "Install duckduckgo-search: pip install duckduckgo-search"})

    hits = []
    with DDGS() as ddgs:
        for item in ddgs.text(query.strip(), max_results=max_results):
            hits.append(
                {
                    "title": item.get("title", ""),
                    "snippet": item.get("body", ""),
                    "url": item.get("href", ""),
                }
            )

    if not hits:
        return json.dumps({"results": [], "message": "No web results found."})
    return json.dumps({"results": hits}, indent=2)


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers allowed")
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculate(expression: str) -> str:
    """Evaluate a basic math expression (numbers and + - * / ** only)."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        return json.dumps({"expression": expression, "result": result})
    except Exception as exc:
        return json.dumps({"error": str(exc)})


def summarize(text: str, max_words: int = 80) -> str:
    """Summarize a block of text in a few sentences."""
    text = text.strip()
    if not text:
        return json.dumps({"error": "Text cannot be empty."})

    prompt = (
        f"Summarize the following text in at most {max_words} words. "
        "Keep only the key points.\n\n"
        f"Text:\n{text[:4000]}\n\nSummary:"
    )
    summary = generate_answer(prompt)
    return json.dumps({"summary": summary}, indent=2)
