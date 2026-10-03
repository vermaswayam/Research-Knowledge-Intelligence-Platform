# LangGraph Agent with Tools

An **agent** is an LLM that decides *which tools to call* instead of always running the same RAG pipeline. LangGraph orchestrates the loop: the model picks a tool, sees the result, and either calls another tool or returns a final answer.

## Tools

| Tool | When the agent uses it |
|------|------------------------|
| `search_documents` | Questions about uploaded research PDFs |
| `search_web` | General or recent info not in your papers |
| `calculate` | Math expressions |
| `summarize` | Condense long text (uses Groq) |

The tool **implementations** live in `app/tools.py` — shared with the MCP server so nothing is duplicated.

## Setup

```bash
# from project root, venv active
pip install langgraph langchain-groq langchain-core duckduckgo-search

# needs GROQ_API_KEY in .env
# ingest sample PDFs first
python app/ingest_pdf.py data/sample_papers/rag_overview.pdf
```

## Run

```bash
python agent/agent.py

python agent/agent.py "What is RAG according to my papers?"

python agent/agent.py "Search my papers for chunk size, then calculate 500 * 0.2"

python agent/agent.py "What is the latest news about LangGraph?"
```

You'll see an **agent trace** (which tools were called) and a **final answer**.

## How it works

1. **Tools** — Plain Python functions in `app/tools.py` return JSON strings.
2. **LangChain wrappers** — `agent.py` wraps them with `@tool` so the LLM knows names + descriptions.
3. **LangGraph ReAct loop** — `create_react_agent` runs: LLM → tool call → tool result → LLM → … → final answer.
4. **Groq** — Same LLM as the RAG app, via `ChatGroq`.

```
User question
     │
     ▼
┌─────────────┐     tool call      ┌──────────────────┐
│  Groq LLM   │ ────────────────►  │ search_documents │
│  (agent)    │ ◄────────────────  │ search_web       │
└─────────────┘     tool result    │ calculate        │
     │                             │ summarize        │
     ▼                             └──────────────────┘
 Final answer
```

## Core concepts

| Concept | Where in code |
|---------|---------------|
| **Agent vs pipeline** | The RAG app always retrieves then generates; the agent *chooses* tools |
| **ReAct pattern** | Reason + Act — LLM thinks, calls a tool, reads output, repeats |
| **Tool reuse** | `app/tools.py` shared by MCP server and LangGraph agent |
| **Orchestration** | LangGraph `create_react_agent` manages the multi-step loop |
| **Grounded vs open** | `search_documents` = grounded in your PDFs; `search_web` = open internet |

## Files

```
agent/
  agent.py          # LangGraph agent + CLI
app/
  tools.py          # shared tool implementations
  mcp_server.py     # MCP wrapper (search_documents, ask_question)
```
