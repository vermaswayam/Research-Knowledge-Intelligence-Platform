# Backend helpers for the "How it works" learning demos in the Streamlit UI.
# Wraps experiments/ code so phases 1-4 and 10 can be shown inside the live app.

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer, util

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = PROJECT_ROOT / "experiments"

PHASE1_DIR = EXPERIMENTS / "neural_net_basics"
PHASE2_DIR = EXPERIMENTS / "transformer_from_scratch"
PHASE3_DIR = EXPERIMENTS / "document_classifier"
PHASE4_DIR = EXPERIMENTS / "embeddings_search"
PHASE10_DIR = EXPERIMENTS / "lora_finetuning"

CLASSIFIER_MODEL_DIR = PHASE3_DIR / "demo_model"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CLASSIFIER_MODEL_NAME = "distilbert-base-uncased"
CLASSIFIER_LABELS = ["AI", "Finance", "Healthcare", "Security"]


def _ensure_path(path):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def run_phase1_demo(epochs=40):
    """Quick digit classifier training — same PyTorch loop as every later model."""
    _ensure_path(PHASE1_DIR)
    from neural_net import NeuralNetwork

    digits = load_digits()
    X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
    y = torch.tensor(digits.target, dtype=torch.long)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = NeuralNetwork()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        outputs = model(X_train)
        loss = loss_fn(outputs, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                preds = model(X_test).argmax(dim=1)
                acc = (preds == y_test).float().mean().item()
            history.append({"epoch": epoch, "loss": loss.item(), "accuracy": acc})

    return {
        "final_accuracy": history[-1]["accuracy"],
        "final_loss": history[-1]["loss"],
        "history": history,
        "architecture": "64 pixels → Linear(32) → ReLU → Linear(10)",
    }


def run_phase2_demo(epochs=80):
    """Train tiny transformer to reverse digit sequences."""
    _ensure_path(PHASE2_DIR)
    from transformer import TinyTransformer

    vocab = 10
    seq_len = 4
    batch = 64

    def make_batch(batch_size):
        x = torch.randint(0, vocab, (batch_size, seq_len))
        y = torch.flip(x, dims=[1])
        return x, y

    model = TinyTransformer(vocab_size=vocab, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    param_count = sum(p.numel() for p in model.parameters())

    history = []
    for epoch in range(1, epochs + 1):
        x, y = make_batch(batch)
        logits = model(x)
        loss = loss_fn(logits.view(-1, vocab), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % max(1, epochs // 4) == 0 or epoch == epochs:
            preds = logits.argmax(dim=-1)
            acc = (preds == y).float().mean().item()
            history.append({"epoch": epoch, "loss": loss.item(), "accuracy": acc})

    model.eval()
    examples = []
    with torch.no_grad():
        x, y = make_batch(5)
        preds = model(x).argmax(dim=-1)
        for i in range(5):
            examples.append(
                {
                    "input": x[i].tolist(),
                    "predicted": preds[i].tolist(),
                    "target": y[i].tolist(),
                    "correct": preds[i].tolist() == y[i].tolist(),
                }
            )

    return {
        "param_count": param_count,
        "final_accuracy": history[-1]["accuracy"],
        "history": history,
        "examples": examples,
    }


def _load_phase4_documents():
    _ensure_path(PHASE4_DIR)
    from embed_documents import DOCUMENTS

    return DOCUMENTS


def run_phase4_search(query, top_k=3):
    """Semantic search with the same embedding model Chroma uses in the RAG app."""
    documents = _load_phase4_documents()
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    texts = [doc["text"] for doc in documents]
    titles = [doc["title"] for doc in documents]
    doc_embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    query_embedding = model.encode(
        query, convert_to_numpy=True, normalize_embeddings=True
    )
    scores = util.cos_sim(query_embedding, doc_embeddings)[0].cpu().numpy()
    top_indices = np.argsort(scores)[::-1][:top_k]

    hits = []
    for rank, idx in enumerate(top_indices, start=1):
        hits.append(
            {
                "rank": rank,
                "title": titles[idx],
                "text": texts[idx],
                "score": float(scores[idx]),
            }
        )
    return hits


def _train_and_save_classifier():
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    _ensure_path(PHASE3_DIR)
    from classify import LABELS, LABEL_IDS, TEXTS, TextDataset

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        TEXTS, LABEL_IDS, test_size=0.2, stratify=LABEL_IDS, random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_MODEL_NAME)
    train_enc = tokenizer(train_texts, truncation=True, padding=True, return_tensors="pt")
    test_enc = tokenizer(test_texts, truncation=True, padding=True, return_tensors="pt")

    model = AutoModelForSequenceClassification.from_pretrained(
        CLASSIFIER_MODEL_NAME, num_labels=len(LABELS)
    )

    args = TrainingArguments(
        output_dir=str(PHASE3_DIR / "output"),
        num_train_epochs=8,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        logging_steps=5,
        report_to=[],
        save_strategy="no",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=TextDataset(train_enc, train_labels),
        eval_dataset=TextDataset(test_enc, test_labels),
        compute_metrics=lambda p: {
            "accuracy": (np.argmax(p.predictions, axis=-1) == p.label_ids).mean()
        },
    )
    trainer.train()
    results = trainer.evaluate()

    CLASSIFIER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(CLASSIFIER_MODEL_DIR)
    tokenizer.save_pretrained(CLASSIFIER_MODEL_DIR)

    return model, tokenizer, results.get("eval_accuracy", 0.0)


def get_phase3_classifier(force_retrain=False):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if force_retrain and CLASSIFIER_MODEL_DIR.exists():
        import shutil

        shutil.rmtree(CLASSIFIER_MODEL_DIR)

    if CLASSIFIER_MODEL_DIR.exists():
        tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_MODEL_DIR)
        return model, tokenizer, None

    model, tokenizer, test_acc = _train_and_save_classifier()
    return model, tokenizer, test_acc


def classify_text(text, model, tokenizer):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
    pred_idx = int(probs.argmax().item())
    return {
        "label": CLASSIFIER_LABELS[pred_idx],
        "confidence": float(probs[pred_idx].item()),
        "scores": {label: float(probs[i].item()) for i, label in enumerate(CLASSIFIER_LABELS)},
    }


def run_phase10_param_comparison():
    """Show base vs LoRA trainable parameter counts (no full training in UI)."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification

    base_model = AutoModelForSequenceClassification.from_pretrained(
        CLASSIFIER_MODEL_NAME, num_labels=len(CLASSIFIER_LABELS)
    )
    base_trainable = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    base_total = sum(p.numel() for p in base_model.parameters())

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_lin", "k_lin", "v_lin", "out_lin"],
        modules_to_save=["classifier", "pre_classifier"],
    )
    lora_model = AutoModelForSequenceClassification.from_pretrained(
        CLASSIFIER_MODEL_NAME, num_labels=len(CLASSIFIER_LABELS)
    )
    lora_model = get_peft_model(lora_model, lora_config)
    lora_trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    lora_total = sum(p.numel() for p in lora_model.parameters())

    return {
        "base_trainable": base_trainable,
        "base_total": base_total,
        "lora_trainable": lora_trainable,
        "lora_total": lora_total,
        "lora_pct": 100 * lora_trainable / lora_total,
    }
