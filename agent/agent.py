# LangGraph agent: picks tools (search_documents, search_web, calculate, summarize).
# Run: python agent/agent.py "your question here"

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIR))

from tools import calculate as calc_tool
from tools import search_documents as search_docs_tool
from tools import search_web as search_web_tool
from tools import summarize as summarize_tool

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = (
    "You are a research assistant with four tools:\n"
    "- search_documents: look up uploaded PDFs/resumes in the knowledge base\n"
    "- search_web: find public info on the internet (companies, products, news)\n"
    "- calculate: evaluate math expressions\n"
    "- summarize: condense long text\n"
    "Always use tools before saying you do not know.\n"
    "For questions about a company or organization, call search_web with the company name.\n"
    "Pick the right tool(s), then give a clear final answer."
)


@tool
def search_documents(query: str, k: int = 3) -> str:
    """Search ingested research papers for passages related to the query."""
    return search_docs_tool(query, k=k)


@tool
def search_web(query: str) -> str:
    """Search the public web when the question needs general or recent information."""
    return search_web_tool(query)


@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression using +, -, *, /, ** and parentheses."""
    return calc_tool(expression)


@tool
def summarize(text: str) -> str:
    """Summarize a long block of text into a few key sentences."""
    return summarize_tool(text)


def build_agent(extra_instructions=None):
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
            "GROQ_API_KEY not set. Copy .env.example to .env and add your key."
        )

    prompt = SYSTEM_PROMPT
    if extra_instructions:
        prompt = f"{SYSTEM_PROMPT}\n\n{extra_instructions}"

    model = ChatGroq(model=DEFAULT_MODEL, temperature=0.2)
    tools = [search_documents, search_web, calculate, summarize]
    return create_react_agent(model, tools, prompt=prompt)


def run_agent(question, extra_instructions=None):
    agent = build_agent(extra_instructions=extra_instructions)
    return agent.invoke({"messages": [("user", question)]})


def extract_agent_trace(result):
    trace = []
    for msg in result["messages"]:
        content = getattr(msg, "content", "")
        tool_calls = getattr(msg, "tool_calls", None)

        if tool_calls:
            for call in tool_calls:
                trace.append({"type": "tool", "name": call["name"], "args": call["args"]})
        elif content and getattr(msg, "type", "") not in ("human", "user"):
            trace.append({"type": "message", "role": getattr(msg, "type", "ai"), "content": content})

    return trace, result["messages"][-1].content


def print_run(result):
    print("\n--- Agent trace ---")
    trace, final = extract_agent_trace(result)
    for item in trace:
        if item["type"] == "tool":
            print(f"[tool call] {item['name']}({item['args']})")
        else:
            print(f"[{item['role']}] {item['content']}")

    print("\n--- Final answer ---")
    print(final)


def main():
    question = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "What is RAG? Search my papers first, then summarize the key idea."
    )

    result = run_agent(question)
    print_run(result)


if __name__ == "__main__":
    main()
