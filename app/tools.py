# Shared tool implementations used by the MCP server and LangGraph agent.

import ast
import json
import operator
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from generation.answer_generator import ask_question as rag_ask, generate_answer
from retrieval.bm25_index import BM25Index
from retrieval.retriever import retrieve
from vectorstore.chroma_store import ChromaStore

_store = None
_bm25 = None


def get_store():
    global _store
    if _store is None:
        _store = ChromaStore()
    return _store


def get_bm25():
    global _bm25
    if _bm25 is None:
        _bm25 = BM25Index()
    store = get_store()
    if _bm25.count() != store.count():
        if store.count() > 0:
            _bm25.build(store.get_all_chunks())
        else:
            _bm25.clear()
    return _bm25


def search_documents(query: str, k: int = 3) -> str:
    """Return top-K text chunks from ingested research papers matching the query."""
    chunks = retrieve(query.strip(), get_store(), top_k=k, bm25_index=get_bm25())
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

    chunks = retrieve(question, get_store(), top_k=3, bm25_index=get_bm25())
    result = rag_ask(question, chunks)
    return json.dumps(result, indent=2)


def search_web(query: str, max_results: int = 5) -> str:
    """Search the public web for recent or general information."""
    query = query.strip()
    if not query:
        return json.dumps({"results": [], "message": "Empty search query."})

    hits = []
    error_msg = None
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                hits.append(
                    {
                        "title": item.get("title", ""),
                        "snippet": item.get("body", ""),
                        "url": item.get("href", ""),
                    }
                )
    except ImportError:
        try:
            from duckduckgo_search import DDGS as LegacyDDGS

            with LegacyDDGS() as ddgs:
                for item in ddgs.text(query, max_results=max_results):
                    hits.append(
                        {
                            "title": item.get("title", ""),
                            "snippet": item.get("body", ""),
                            "url": item.get("href", ""),
                        }
                    )
        except ImportError:
            return json.dumps(
                {"error": "Install ddgs: pip install ddgs", "results": []}
            )
    except Exception as exc:
        error_msg = str(exc)

    if not hits:
        msg = error_msg or "No web results found."
        return json.dumps({"results": [], "message": msg})
    return json.dumps({"results": hits}, indent=2)


def search_web_with_fallback(queries, max_results=5):
    """Try multiple queries until one returns web results."""
    tried = []
    last_result = {"results": [], "message": "No web results found."}

    for query in queries:
        query = (query or "").strip()
        if not query or query in tried:
            continue
        tried.append(query)

        data = json.loads(search_web(query, max_results=max_results))
        if data.get("results"):
            data["query_used"] = query
            data["queries_tried"] = tried
            return json.dumps(data)

        last_result = data
        last_result["queries_tried"] = tried

    last_result["queries_tried"] = tried
    return json.dumps(last_result)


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
