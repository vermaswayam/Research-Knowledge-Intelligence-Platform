# Streamlit UI: upload PDFs, ask questions, see answer + citations.
# Run: streamlit run phase5_rag_app/ui/app.py

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE5_DIR = PROJECT_ROOT / "phase5_rag_app"
PHASE8_DIR = PROJECT_ROOT / "phase8_agent"

sys.path.insert(0, str(PHASE5_DIR))
sys.path.insert(0, str(PHASE8_DIR))

from agent import extract_agent_trace, run_agent
from generation.answer_generator import ask_question
from ingest_pdf import ingest_pdf
from retrieval.retriever import retrieve
from vectorstore.chroma_store import ChromaStore

load_dotenv(PROJECT_ROOT / ".env")

MODE_DOC = "Documents only"
MODE_AGENT = "Agent only"
MODE_BOTH = "Both"

st.set_page_config(page_title="Research RAG", page_icon="📄", layout="wide")
st.title("Research Paper Q&A")
st.caption("Upload PDFs, ask questions, get answers from your documents, the agent, or both.")

if "store" not in st.session_state:
    st.session_state.store = ChromaStore()


def sidebar():
    st.sidebar.header("Upload documents")
    uploaded = st.sidebar.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)

    if uploaded and st.sidebar.button("Ingest uploaded PDFs"):
        upload_dir = PHASE5_DIR / "uploads"
        upload_dir.mkdir(exist_ok=True)
        total = 0

        for file in uploaded:
            save_path = upload_dir / file.name
            save_path.write_bytes(file.getbuffer())
            total += ingest_pdf(save_path, store=st.session_state.store)

        st.sidebar.success(f"Added {total} chunks from {len(uploaded)} file(s).")

    st.sidebar.metric("Chunks in store", st.session_state.store.count())

    st.sidebar.header("Answer mode")
    mode = st.sidebar.radio(
        "How should your question be answered?",
        [MODE_DOC, MODE_AGENT, MODE_BOTH],
        help=(
            f"**{MODE_DOC}** — search ingested PDFs only, with page citations.\n\n"
            f"**{MODE_AGENT}** — LangGraph agent picks tools (PDFs, web, math, summarize).\n\n"
            f"**{MODE_BOTH}** — PDF-grounded answer plus a separate agent answer."
        ),
    )
    return mode


def show_document_answer(question, top_k):
    chunks = retrieve(question, st.session_state.store, top_k=top_k)
    if not chunks:
        st.warning("No documents in the store. Upload and ingest PDFs first.")
        return

    result = ask_question(question, chunks)

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Sources")
    for cite in result["citations"]:
        st.markdown(
            f"**[{cite['ref']}]** `{cite['source']}` — page {cite['page']}\n\n{cite['text']}"
        )


def show_agent_answer(question):
    try:
        result = run_agent(question)
    except ValueError as exc:
        st.error(str(exc))
        return

    trace, final_answer = extract_agent_trace(result)

    if trace:
        st.subheader("Agent trace")
        for item in trace:
            if item["type"] == "tool":
                st.markdown(f"- **Tool:** `{item['name']}` — `{item['args']}`")
            else:
                st.markdown(f"- **{item['role']}:** {item['content']}")

    st.subheader("Answer")
    st.write(final_answer)


def main():
    mode = sidebar()

    question = st.text_input("Your question", placeholder="What is retrieval-augmented generation?")
    uses_documents = mode in (MODE_DOC, MODE_BOTH)
    top_k = 3
    if uses_documents:
        top_k = st.slider("Number of passages to retrieve", min_value=1, max_value=8, value=3)

    if st.button("Ask", type="primary") and question.strip():
        if mode == MODE_DOC:
            with st.spinner("Retrieving passages and generating answer..."):
                st.markdown("### From your documents")
                show_document_answer(question, top_k)

        elif mode == MODE_AGENT:
            with st.spinner("Running agent (may search PDFs, web, or other tools)..."):
                st.markdown("### Agent")
                show_agent_answer(question)

        else:
            with st.spinner("Searching documents and running agent..."):
                st.markdown("### From your documents")
                show_document_answer(question, top_k)
                st.divider()
                st.markdown("### Agent")
                show_agent_answer(question)


if __name__ == "__main__":
    main()
