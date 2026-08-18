# Phase 8: LangGraph Agent with Tools

An **agent** is an LLM that decides *which tools to call* instead of always running the same RAG pipeline. LangGraph orchestrates the loop: the model picks a tool, sees the result, and either calls another tool or returns a final answer.

## What this phase adds

| Tool | When the agent uses it |
|------|------------------------|
| `search_documents` | Questions about your uploaded research PDFs (reused from Phase 5.5) |
| `search_web` | General or recent info not in your papers |
| `calculate` | Math expressions |
| `summarize` | Condense long text (uses Groq) |

The tool **implementations** live in `phase5_rag_app/tools.py` — shared with the MCP server so nothing is duplicated.

## Setup

```bash
# from project root, venv active
pip install langgraph langchain-groq langchain-core duckduckgo-search

# needs GROQ_API_KEY in .env (same as Phase 5)
# ingest sample PDFs first (Phase 5 CLI)
python phase5_rag_app/ingest_pdf.py data/sample_papers/rag_overview.pdf
```

## Run

```bash
# default demo question
python phase8_agent/agent.py

# your own question
python phase8_agent/agent.py "What is RAG according to my papers?"

# mix tools: papers + math
python phase8_agent/agent.py "Search my papers for chunk size, then calculate 500 * 0.2"

# web search (when papers don't have the answer)
python phase8_agent/agent.py "What is the latest news about LangGraph?"
```

You'll see an **agent trace** (which tools were called) and a **final answer**.

## How it works

1. **Tools** — Plain Python functions in `phase5_rag_app/tools.py` return JSON strings.
2. **LangChain wrappers** — `agent.py` wraps them with `@tool` so the LLM knows names + descriptions.
3. **LangGraph ReAct loop** — `create_react_agent` runs: LLM → tool call → tool result → LLM → … → final answer.
4. **Groq** — Same free `llama-3.1-8b-instant` model as Phase 5, via `ChatGroq`.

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

## Key ideas (interview gold)

| Concept | Where in code |
|---------|---------------|
| **Agent vs pipeline** | Phase 5 always retrieves then generates; Phase 8 *chooses* tools |
| **ReAct pattern** | Reason + Act — LLM thinks, calls a tool, reads output, repeats |
| **Tool reuse** | `phase5_rag_app/tools.py` shared by MCP server and LangGraph agent |
| **Orchestration** | LangGraph `create_react_agent` manages the multi-step loop |
| **Grounded vs open** | `search_documents` = grounded in your PDFs; `search_web` = open internet |

## Files

```
phase8_agent/
  agent.py          # LangGraph agent + CLI demo
phase5_rag_app/
  tools.py          # shared tool implementations (Phase 5.5 + 8)
  mcp_server.py     # MCP wrapper (search_documents, ask_question)
```

## What's next

Phase 9 (evaluation suite) is done — see `phase9_evaluation/`. Phases 6–7 (hybrid search, reranker) are deferred.
