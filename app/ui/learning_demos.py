# "How it works" page — interactive demos showing the ML background behind the RAG app.

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

UI_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UI_DIR))

from demo_backend import (
    EMBEDDING_MODEL_NAME,
    classify_text,
    get_phase3_classifier,
    run_phase1_demo,
    run_phase10_param_comparison,
    run_phase2_demo,
    run_phase4_search,
)

SEMANTIC_SAMPLE_QUERIES = [
    "How does attention let tokens interact in a language model?",
    "Ground LLM answers using retrieved document chunks",
    "Find related papers when keywords do not match exactly",
]

CLASSIFIER_SAMPLES = [
    "The startup raised a new round of funding from venture capitalists.",
    "Transformers use self-attention to process sequences in parallel.",
    "The hospital admitted several patients with severe flu symptoms.",
    "Hackers exploited a vulnerability to breach the company's servers.",
]


def render_overview():
    st.subheader("How I built this RAG app — from fundamentals to production")
    st.markdown(
        "This dashboard has two parts: **Ask Questions** is the live product — upload "
        "PDFs, retrieve relevant passages, and get answers with citations. "
        "**How it works** (this page) walks through the ML building blocks I used to "
        "understand and build that pipeline. Each tab is a small runnable demo."
    )

    st.markdown("**What the live RAG app does**")
    st.markdown(
        "1. **Ingest** — I split PDF text into overlapping chunks (`app/ingestion/`)\n"
        "2. **Embed & store** — each chunk is stored in Chroma with `all-MiniLM-L6-v2`\n"
        "3. **Retrieve** — hybrid BM25 + vector search + reranker (`app/retrieval/`)\n"
        "4. **Generate** — Groq LLM reads the top chunks and answers with citations "
        "(`app/generation/`)"
    )

    st.markdown("**How each demo below connects**")
    st.markdown(
        """
| Demo | What it shows | Used in my RAG app |
|------|---------------|-------------------|
| **PyTorch basics** | How neural networks learn (forward, loss, backprop) | Same training loop idea behind every model in the stack |
| **Transformers** | Self-attention (Q/K/V) built from scratch | Powers the embedding model and the Groq LLM that writes answers |
| **Fine-tuning BERT** | Adapting a pretrained model to a custom task | Same Hugging Face pattern as the embedding model in Chroma |
| **Semantic search** | Finding text by meaning, not just keywords | **Exact same model** Chroma uses when you ask a question |
| **LoRA** | Training only a small adapter instead of the full model | Shows efficient fine-tuning — useful if I adapt models to custom domains |
"""
    )


def render_pytorch_demo():
    st.subheader("PyTorch basics — how models learn")
    st.markdown(
        "**What this demo is for:** I trained a small feedforward network on handwritten "
        "digits (0–9) to practice the core PyTorch loop — forward pass, loss, backward, "
        "weight update."
    )
    st.markdown(
        "**How it connects to my RAG app:** Every model in the pipeline learns (or was "
        "trained) with this same loop. The embedding model, reranker, and LLM all rely "
        "on forward → loss → backward → step under the hood. This demo makes that "
        "foundation visible."
    )

    col1, col2 = st.columns(2)
    with col1:
        epochs = st.slider("Training epochs", 20, 80, 40, key="p1_epochs")
    with col2:
        st.caption("Architecture: 64 pixels → Linear(32) → ReLU → Linear(10)")

    if st.button("Run training demo", type="primary", key="p1_run"):
        with st.spinner("Training on digit dataset..."):
            result = run_phase1_demo(epochs=epochs)
        st.success(f"Test accuracy: **{result['final_accuracy']:.1%}**")
        st.line_chart(
            pd.DataFrame(result["history"]).set_index("epoch")[["loss", "accuracy"]]
        )
        st.caption(f"Final loss: {result['final_loss']:.4f}")


def render_transformer_demo():
    st.subheader("Transformers — self-attention from scratch")
    st.markdown(
        "**What this demo is for:** I built a tiny transformer in PyTorch — Q/K/V "
        "attention, multi-head attention, positional encoding — and trained it to "
        "reverse digit sequences. It proves I understand the architecture behind GPT "
        "and BERT, not just how to call a library."
    )
    st.markdown(
        "**How it connects to my RAG app:** When you ask a question, two transformers "
        "are involved: the **embedding model** turns your PDF chunks into vectors for "
        "retrieval, and the **Groq LLM** (a large decoder transformer) reads those "
        "chunks and writes the answer. Both use the same attention mechanism shown here."
    )

    epochs = st.slider("Training epochs", 40, 120, 80, key="p2_epochs")

    if st.button("Run transformer demo", type="primary", key="p2_run"):
        with st.spinner("Training tiny transformer..."):
            result = run_phase2_demo(epochs=epochs)
        st.metric("Parameters", f"{result['param_count']:,}")
        st.metric("Sequence reverse accuracy", f"{result['final_accuracy']:.1%}")

        st.markdown("**Examples** (input → predicted reverse)")
        for ex in result["examples"]:
            mark = "✅" if ex["correct"] else "❌"
            st.code(
                f"{mark}  in: {ex['input']}  →  pred: {ex['predicted']}  "
                f"(target: {ex['target']})"
            )


def render_classifier_demo():
    st.subheader("Fine-tuning BERT — adapting a pretrained model")
    st.markdown(
        "**What this demo is for:** I fine-tuned `distilbert-base-uncased` on a small "
        "labeled dataset to classify text into topics (AI, Finance, Healthcare, "
        "Security). It shows transfer learning — start from a model that already "
        "understands language, then train a small task-specific head."
    )
    st.markdown(
        "**How it connects to my RAG app:** I don't use a classifier in the live "
        "pipeline, but the **embedding model in Chroma** (`sentence-transformers`) is "
        "the same idea — a pretrained BERT-family encoder adapted for a specific task "
        "(similarity search instead of classification). This demo shows I can work "
        "with the Hugging Face ecosystem the RAG stack depends on."
    )

    if "phase3_model" not in st.session_state:
        st.session_state.phase3_model = None
        st.session_state.phase3_tokenizer = None

    load_col, retrain_col = st.columns(2)
    with load_col:
        load_clicked = st.button("Load classifier", key="p3_load")
    with retrain_col:
        retrain_clicked = st.button("Retrain (8 epochs, ~1–2 min)", key="p3_retrain")

    if load_clicked or retrain_clicked:
        with st.spinner("Loading or training DistilBERT classifier..."):
            model, tokenizer, test_acc = get_phase3_classifier(force_retrain=retrain_clicked)
            st.session_state.phase3_model = model
            st.session_state.phase3_tokenizer = tokenizer
            if test_acc is not None:
                st.success(f"Training done. Test accuracy: **{test_acc:.0%}**")
            else:
                st.success("Loaded cached demo model.")

    if st.session_state.phase3_model is None:
        st.info("Click **Load classifier** to enable predictions.")
        return

    st.markdown("**Try a sample or type your own**")
    sample = st.selectbox("Sample text", CLASSIFIER_SAMPLES, key="p3_sample")
    custom = st.text_input("Or custom text", value="", key="p3_custom")
    text = custom.strip() or sample

    if st.button("Classify", key="p3_classify"):
        result = classify_text(
            text, st.session_state.phase3_model, st.session_state.phase3_tokenizer
        )
        st.markdown(f"**Prediction:** {result['label']} ({result['confidence']:.0%})")
        st.bar_chart(pd.Series(result["scores"]))


def render_semantic_search_demo():
    st.subheader("Semantic search — retrieval by meaning")
    st.markdown(
        f"**What this demo is for:** I embed short research-style passages with "
        f"`{EMBEDDING_MODEL_NAME}` and rank them by cosine similarity to a query. "
        "Even when the query uses different words, the model finds passages with "
        "similar meaning."
    )
    st.markdown(
        "**How it connects to my RAG app:** This is the **core retrieval step**. "
        "When you upload a PDF and ask a question, Chroma embeds your question and "
        f"every chunk with `{EMBEDDING_MODEL_NAME}` — the same model in this demo — "
        "and returns the closest matches. Hybrid search (BM25 + vectors + reranker) "
        "builds on top of this."
    )

    query = st.text_input(
        "Search query",
        value=SEMANTIC_SAMPLE_QUERIES[0],
        key="p4_query",
    )
    top_k = st.slider("Top results", 1, 5, 3, key="p4_k")

    if st.button("Search", type="primary", key="p4_run") and query.strip():
        with st.spinner("Embedding query and ranking documents..."):
            hits = run_phase4_search(query.strip(), top_k=top_k)
        for hit in hits:
            st.markdown(
                f"**#{hit['rank']}** — {hit['title']} "
                f"(score **{hit['score']:.3f}**)\n\n{hit['text']}"
            )

    st.caption("Sample queries:")
    for q in SEMANTIC_SAMPLE_QUERIES:
        st.markdown(f"- `{q}`")


def render_lora_demo():
    st.subheader("LoRA — efficient fine-tuning")
    st.markdown(
        "**What this demo is for:** LoRA (Low-Rank Adaptation) trains only a tiny "
        "adapter on top of a frozen pretrained model instead of updating all "
        "millions of weights. I built this to compare full fine-tuning vs "
        "parameter-efficient adaptation."
    )
    st.markdown(
        "**How it connects to my RAG app:** The live RAG pipeline uses off-the-shelf "
        "pretrained models (embeddings, reranker, Groq LLM). If I wanted to adapt a "
        "model to my domain — e.g. fine-tune on company-specific documents — LoRA "
        "would let me do that cheaply without retraining the entire network."
    )

    if st.button("Compare full fine-tune vs LoRA", key="p10_run"):
        with st.spinner("Loading models for comparison..."):
            stats = run_phase10_param_comparison()
        st.table(
            pd.DataFrame(
                [
                    {
                        "Approach": "Full fine-tuning",
                        "Trainable params": f"{stats['base_trainable']:,}",
                        "Total params": f"{stats['base_total']:,}",
                        "Trainable %": "100%",
                    },
                    {
                        "Approach": "LoRA adapters",
                        "Trainable params": f"{stats['lora_trainable']:,}",
                        "Total params": f"{stats['lora_total']:,}",
                        "Trainable %": f"{stats['lora_pct']:.2f}%",
                    },
                ]
            )
        )
        st.info(
            "LoRA freezes most of DistilBERT and only updates low-rank adapter matrices "
            "in attention layers plus the classification head — same task as the BERT "
            "classifier demo, but with far fewer trainable parameters."
        )


def render_learning_demos():
    st.title("How it works")
    st.caption(
        "The ML building blocks behind my RAG app. Switch to **Ask Questions** "
        "in the sidebar to use the live product."
    )

    tabs = st.tabs([
        "Overview",
        "PyTorch basics",
        "Transformers",
        "Fine-tuning BERT",
        "Semantic search",
        "LoRA",
    ])
    with tabs[0]:
        render_overview()
    with tabs[1]:
        render_pytorch_demo()
    with tabs[2]:
        render_transformer_demo()
    with tabs[3]:
        render_classifier_demo()
    with tabs[4]:
        render_semantic_search_demo()
    with tabs[5]:
        render_lora_demo()
