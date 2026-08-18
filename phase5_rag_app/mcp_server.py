# MCP server: expose search_documents and ask_question as tools.
# Run: mcp dev phase5_rag_app/mcp_server.py

import sys
from pathlib import Path

from mcp.server import MCPServer

PHASE5_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PHASE5_DIR))

from tools import ask_question as rag_ask_tool, search_documents as search_docs_tool

mcp = MCPServer("Research RAG")


@mcp.tool()
def search_documents(query: str, k: int = 3) -> str:
    """Return top-K text chunks from ingested research papers matching the query."""
    return search_docs_tool(query, k=k)


@mcp.tool()
def ask_question(query: str) -> str:
    """Answer a question using retrieved passages from ingested papers, with citations."""
    return rag_ask_tool(query)


if __name__ == "__main__":
    mcp.run(transport="stdio")
