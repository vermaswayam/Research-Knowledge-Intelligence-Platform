# Streamlit UI: upload PDFs, ask questions, see answer + citations.
# Run: streamlit run app/ui/app.py

import json
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = PROJECT_ROOT / "app"
AGENT_DIR = PROJECT_ROOT / "agent"

sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(AGENT_DIR))

from agent import extract_agent_trace, run_agent
from generation.answer_generator import ask_question, generate_answer
from ingest_pdf import ingest_pdf
from learning_demos import render_learning_demos
from retrieval.retriever import retrieve
from tools import get_bm25, search_web, search_web_with_fallback
from vectorstore.chroma_store import ChromaStore

PAGE_ASK = "Ask Questions"
PAGE_LEARN = "How it works"

load_dotenv(PROJECT_ROOT / ".env")

MODE_DOC = "Documents only"
MODE_AGENT = "Agent only"
MODE_BOTH = "Both"

BOTH_AGENT_INSTRUCTIONS = (
    "The document/RAG step already answered personal facts from uploaded PDFs.\n"
    "Your job is the public/external part of the question:\n"
    "- MUST call search_web for company, employer, product, or topic info\n"
    "- Do not say you lack information until you have tried search_web\n"
    "- Focus on what the documents cannot know (company background, public facts)"
)


def combine_answers(question, doc_answer, web_answer):
    prompt = (
        "Combine the two answers below into one clear response.\n"
        "Keep facts from documents and web separate when useful "
        "(e.g. 'From your resume...' vs 'About the company...').\n"
        "Include real company details from the web section — do not drop them.\n\n"
        f"Question: {question}\n\n"
        f"From uploaded documents:\n{doc_answer}\n\n"
        f"From web search:\n{web_answer}\n\n"
        "Combined answer:"
    )
    return generate_answer(prompt)


def build_web_search_query(question, doc_answer):
    prompt = (
        "Write ONE short web search query (2-4 words) to find PUBLIC information about "
        "a company or organization mentioned below. Use the company name only — no job titles.\n"
        "Reply with ONLY the search query.\n\n"
        f"Question: {question}\n"
        f"From documents: {doc_answer}\n\n"
        "Search query:"
    )
    return generate_answer(prompt).strip().strip('"')


def build_web_search_queries(question, doc_answer):
    primary = build_web_search_query(question, doc_answer)
    queries = [primary]

    words = primary.split()
    if len(words) > 2:
        queries.append(f"{words[0]} company")

    skip = {"The", "India", "Intern", "Working", "Currently", "Noida", "Software", "Engineering"}
    for token in doc_answer.replace(",", " ").split():
        clean = token.strip(".[]()")
        if clean and clean[0].isupper() and clean not in skip and len(clean) > 3:
            queries.append(f"{clean} company")
            break

    # Preserve order, drop duplicates
    return list(dict.fromkeys(q for q in queries if q))


def answer_from_web_results(question, web_json):
    data = json.loads(web_json)
    results = data.get("results", [])
    if not results:
        msg = data.get("message") or data.get("error") or "No web results found."
        return f"Could not find public web information. ({msg})"

    snippets = "\n\n".join(
        f"[{i}] {r['title']}\n{r['snippet']}\nURL: {r['url']}"
        for i, r in enumerate(results, start=1)
    )
    prompt = (
        "Answer the question using ONLY the web search results below.\n"
        "Do NOT repeat resume or document facts. Focus on public company/organization info.\n"
        "Cite sources inline like [1], [2].\n\n"
        f"Question: {question}\n\n"
        f"Web results:\n{snippets}\n\n"
        "Answer:"
    )
    return generate_answer(prompt)

st.set_page_config(page_title="Knowledge Base Intelligence Dashboard", page_icon="📄", layout="wide")

if "pending_uploads" not in st.session_state:
    st.session_state.pending_uploads = {}

def render_ask_intro():
    st.title("Knowledge Base Intelligence Dashboard")
    st.info(
        "**How to use this app**\n\n"
        "1. **Upload your PDFs** in the sidebar and click **Ingest uploaded PDFs** to build "
        "your own knowledge base.\n"
        "2. **Choose an answer mode** in the sidebar:\n"
        "   - **Documents only** — answers from your uploaded PDFs (with citations)\n"
        "   - **Agent only** — AI agent can search PDFs, web, do math, and summarize\n"
        "   - **Both** — RAG from your PDFs, then real web search for company/public info\n"
        "3. **Type your question** below and click **Ask**.\n\n"
        "No PDFs yet? You can still ask questions — the app will answer using the LLM.\n\n"
        "Want to see how the ML stack connects to retrieval and generation? "
        "Open **How it works** in the sidebar."
    )


def get_store():
    if "store" not in st.session_state:
        try:
            st.session_state.store = ChromaStore()
            st.session_state.store_error = None
        except Exception as exc:
            st.session_state.store = None
            st.session_state.store_error = str(exc)
    return st.session_state.store


def chunk_count():
    store = get_store()
    if store is None:
        return 0
    try:
        return store.count()
    except Exception:
        return 0


def sidebar():
    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "App section",
        [PAGE_ASK, PAGE_LEARN],
        index=0,
    )
    st.sidebar.caption(f"Current page: **{page}**")

    mode = MODE_DOC
    if page != PAGE_ASK:
        st.sidebar.info(
            "ML background demos — PyTorch, transformers, embeddings, and LoRA. "
            "Switch to **Ask Questions** for the live RAG app."
        )
        return page, mode

    st.sidebar.header("Upload documents")
    uploaded = st.sidebar.file_uploader(
        "Choose PDF files", type=["pdf"], accept_multiple_files=True
    )

    if uploaded:
        st.session_state.pending_uploads = {
            file.name: file.getvalue() for file in uploaded if file.getvalue()
        }
        st.sidebar.caption(f"{len(st.session_state.pending_uploads)} file(s) ready to ingest")

    if st.sidebar.button("Ingest uploaded PDFs", disabled=not st.session_state.get("pending_uploads")):
        pending = st.session_state.get("pending_uploads", {})
        store = get_store()
        if store is None:
            st.sidebar.error(f"Document store unavailable: {st.session_state.store_error}")
        elif not pending:
            st.sidebar.warning("No PDF data found. Select files again, then click Ingest.")
        else:
            upload_dir = APP_DIR / "uploads"
            upload_dir.mkdir(exist_ok=True)
            total = 0
            errors = []
            file_names = list(pending.keys())
            progress = st.sidebar.progress(0, text="Starting ingest...")
            status = st.sidebar.empty()

            for i, (name, data) in enumerate(pending.items()):
                if not data.startswith(b"%PDF"):
                    errors.append(f"{name}: not a valid PDF")
                    continue

                save_path = upload_dir / name
                save_path.write_bytes(data)

                def report(step, message, file_index=i):
                    overall = min((file_index + step) / len(file_names), 1.0)
                    progress.progress(overall, text=message)
                    status.caption(message)

                try:
                    added = ingest_pdf(save_path, store=store, on_progress=report)
                    total += added
                except Exception as exc:
                    errors.append(f"{name}: {exc}")

            progress.progress(1.0, text="Ingest complete")
            if total:
                st.sidebar.success(f"Added {total} chunks from {len(file_names)} file(s).")
            if errors:
                st.sidebar.error("Some files failed:\n" + "\n".join(f"- {e}" for e in errors))
            if not total and not errors:
                st.sidebar.warning("No chunks were added.")

    count = chunk_count()
    st.sidebar.metric("Chunks in store", count)
    if count == 0:
        st.sidebar.info("No PDFs loaded yet. You can still ask questions — answers will use the LLM.")
    elif st.sidebar.button("Clear all chunks", type="secondary"):
        store = get_store()
        if store is not None:
            name = store.collection.name
            store.client.delete_collection(name)
            st.session_state.store = ChromaStore()
            st.sidebar.success("Cleared all chunks from the store.")
            st.rerun()

    st.sidebar.header("Answer mode")
    mode = st.sidebar.radio(
        "How should your question be answered?",
        [MODE_DOC, MODE_AGENT, MODE_BOTH],
        index=2,
        help=(
            f"**{MODE_DOC}** — use your PDFs when available; otherwise answer with the LLM.\n\n"
            f"**{MODE_AGENT}** — LangGraph agent picks tools (PDFs, web, math, summarize).\n\n"
            f"**{MODE_BOTH}** — RAG from PDFs, then agent web search, then combined answer."
        ),
    )
    return page, mode


def fetch_document_result(question, top_k):
    store = get_store()
    chunks = []
    if store is not None:
        chunks = retrieve(question, store, top_k=top_k, bm25_index=get_bm25())
    return ask_question(question, chunks), chunks


def render_document_result(result):
    st.subheader("Answer")
    st.write(result["answer"])

    if result.get("citations"):
        st.subheader("Sources")
        for cite in result["citations"]:
            st.markdown(
                f"**[{cite['ref']}]** `{cite['source']}` — page {cite['page']}\n\n{cite['text']}"
            )


def show_document_answer(question, top_k):
    result, chunks = fetch_document_result(question, top_k)

    if not chunks:
        st.info(
            "No PDFs in the store. Upload documents in the sidebar for cited answers "
            "from your papers. Using the LLM for now."
        )

    render_document_result(result)
    return result


def run_agent_with_trace(question, extra_instructions=None):
    prompt = question
    if extra_instructions:
        prompt = f"{extra_instructions}\n\n{question}"

    try:
        result = run_agent(prompt)
    except ValueError as exc:
        st.error(str(exc))
        return None, ""
    except TypeError:
        # Fallback if Streamlit loaded an older agent module without extra_instructions support.
        try:
            result = run_agent(question)
        except ValueError as exc:
            st.error(str(exc))
            return None, ""

    trace, final_answer = extract_agent_trace(result)

    if trace:
        st.subheader("How it was generated")
        for item in trace:
            if item["type"] == "tool":
                st.markdown(f"- **Tool:** `{item['name']}` — `{item['args']}`")
            else:
                st.markdown(f"- **{item['role']}:** {item['content']}")

    st.subheader("Answer")
    st.write(final_answer)
    return trace, final_answer


def show_agent_answer(question, extra_instructions=None):
    run_agent_with_trace(question, extra_instructions=extra_instructions)


def show_both_answer(question, top_k):
    st.markdown("#### Step 1 — From your documents (RAG)")
    doc_result = show_document_answer(question, top_k)

    st.divider()
    st.markdown("#### Step 2 — Web search (public info)")

    with st.spinner("Searching the web..."):
        queries = build_web_search_queries(question, doc_result["answer"])
        st.markdown(f"**Search queries tried:** {', '.join(f'`{q}`' for q in queries)}")

        web_json = search_web_with_fallback(queries, max_results=5)
        web_data = json.loads(web_json)

        if web_data.get("query_used"):
            st.markdown(f"**Query that worked:** `{web_data['query_used']}`")

        results = web_data.get("results", [])
        if results:
            st.subheader("Web sources found")
            for r in results:
                st.markdown(f"- [{r['title']}]({r['url']})\n  {r['snippet']}")
        else:
            st.warning(web_data.get("message") or web_data.get("error") or "No web results found.")

        web_answer = answer_from_web_results(question, web_json)

    st.subheader("Answer from web")
    st.write(web_answer)

    st.divider()
    st.markdown("#### Combined final answer")
    with st.spinner("Combining document + web answers..."):
        combined = combine_answers(question, doc_result["answer"], web_answer)
    st.write(combined)


def main():
    page, mode = sidebar()

    if page == PAGE_LEARN:
        render_learning_demos()
        return

    render_ask_intro()

    question = st.text_input("Your question", placeholder="What is retrieval-augmented generation?")
    uses_documents = mode in (MODE_DOC, MODE_BOTH)
    top_k = 3
    if uses_documents:
        top_k = st.slider(
            "Number of passages to retrieve",
            min_value=1,
            max_value=8,
            value=3,
            help=(
                "How many chunks (small text snippets) to pull from your uploaded PDFs "
                "before answering. More passages = more context (better for broad questions); "
                "fewer = faster and more focused. Default 3 is usually enough."
            ),
        )

    if st.button("Ask", type="primary") and question.strip():
        if mode == MODE_DOC:
            with st.spinner("Generating answer..."):
                st.markdown("### From your documents")
                show_document_answer(question, top_k)

        elif mode == MODE_AGENT:
            with st.spinner("Running agent (may search PDFs, web, or other tools)..."):
                st.markdown("### Agent")
                show_agent_answer(question)

        else:
            with st.spinner("Searching documents, web, and combining answers..."):
                st.markdown("### Both — RAG + Agent")
                show_both_answer(question, top_k)


if __name__ == "__main__":
    main()
