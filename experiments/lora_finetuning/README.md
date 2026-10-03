# LoRA Fine-Tuning (PEFT)

Same text-classification task as the BERT classifier experiment, but instead of updating every weight in DistilBERT, I attach tiny **LoRA adapters** and train only those. Then I compare **base vs LoRA** accuracy side by side.

## Files

- `lora_classify.py` — LoRA config, training, parameter count, base vs fine-tuned comparison

## Run

```bash
# from project root, with venv active
pip install peft
python experiments/lora_finetuning/lora_classify.py
```

## What happens

1. Same 40-sentence dataset (AI / Finance / Healthcare / Security).
2. **Base model** is evaluated first — pretrained DistilBERT + a random classification head (no task training). Accuracy is near chance (~25% for 4 classes).
3. **LoRA adapters** are injected into attention layers (`q_lin`, `k_lin`, `v_lin`, `out_lin`). Only ~1.7% of parameters are trainable; the rest stay frozen.
4. Hugging Face `Trainer` fine-tunes the adapters for 12 epochs.
5. LoRA accuracy reaches 100% on held-out test sentences — matching full fine-tuning, but with far fewer updated weights.

## Core concepts

### Full fine-tuning vs LoRA

| Approach | What trains | Typical use |
|----------|-------------|-------------|
| **Full fine-tune** | All ~66M parameters | Small models, plenty of GPU memory |
| **LoRA** | Small adapter matrices (~200K params) | Large LLMs, limited GPU, many tasks |

LoRA adds low-rank matrices **A** and **B** to selected layers so the effective weight update is **ΔW ≈ B × A**, instead of learning a full dense **ΔW**. Pretrained knowledge stays intact; adapters specialize for your task.

### PEFT (Parameter-Efficient Fine-Tuning)

Hugging Face **PEFT** implements LoRA (and other methods). `get_peft_model()` wraps a base model, freezes most weights, and exposes only adapter params to the optimizer.

### Why this matters for RAG

The embedding model in the RAG app (`all-MiniLM-L6-v2`) is already a fine-tuned transformer. LoRA would let me adapt it to a specific domain (legal, medical, internal docs) without retraining the full model.

## Connection to the project

```
Document classifier  →  full fine-tune DistilBERT (all weights)
LoRA (here)          →  same task, adapters only — fewer trainable params
Evaluation suite     →  measures retrieval quality on a test Q&A set
```

LoRA on the retrieval embedder could improve Recall@K if trained on contrastive pairs from PDF chunks. This experiment keeps the classifier task small and runnable on CPU.

## Related

Hybrid search and reranking: `app/retrieval/` (`hybrid.py`, `reranker.py`) — documented in `app/README.md`.
