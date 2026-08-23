# Phase 3: Document Classifier (Hugging Face BERT fine-tuning)

One file. You stop building from scratch and fine-tune a **real pretrained** model — `distilbert-base-uncased` — to classify short text snippets into 4 topics: AI, Finance, Healthcare, Security.

## Files

- `classify.py` — tiny dataset, tokenizer, model, `Trainer`, evaluation, and a live sanity-check prediction

## Run

```bash
# from project root, with venv active
pip install transformers datasets "accelerate>=1.1.0" scikit-learn
python experiments/document_classifier/classify.py
```

## What happens

1. 40 short example sentences (10 per topic) are split 80/20 into train/test.
2. Text is tokenized into BERT's vocabulary (WordPiece subwords + `[CLS]`/`[SEP]`).
3. `DistilBertForSequenceClassification` = pretrained DistilBERT body + a fresh, randomly-initialized classification head (4 output classes).
4. Hugging Face `Trainer` runs the standard train loop for us (forward -> loss -> backward -> step), evaluating after every epoch.
5. After ~8 epochs the model reaches high accuracy on held-out sentences it never trained on, including a brand-new sentence about startup funding correctly predicted as "Finance".

## Key ideas (interview gold)

### Pretrained model + fine-tuning (transfer learning)

DistilBERT was already trained on a huge amount of text to understand language generally. We don't train from random weights — we **fine-tune**: keep most of the learned weights, add a small task-specific head, and train on our small labeled set. This is why it works well with only 40 examples, whereas Phase 1/2's from-scratch nets needed way more data relative to their task.

### Why the load report shows "MISSING" and "UNEXPECTED" keys

```
vocab_transform.*    | UNEXPECTED  <- BERT's pretraining head (masked language modeling), not needed for classification
classifier.*         | MISSING     <- new classification head, randomly initialized, must be trained
```
This is expected and normal — it's exactly what "attach a new head to a pretrained body" looks like.

### Tokenization (WordPiece)

Unlike Phase 2's simple digit tokens, BERT breaks text into subword pieces (e.g. `"transformers"` -> `["transform", "##ers"]`), so it can handle words it has never seen whole. `[CLS]` marks the start (its output embedding is used for classification); `[SEP]` marks sentence boundaries.

### `Trainer` vs writing the loop yourself

Phase 1/2 wrote `forward -> loss -> backward -> step` manually. Hugging Face's `Trainer` wraps that same loop plus batching, evaluation, logging, and device placement — standard tooling for real projects, but understanding the manual loop (Phase 1) is what lets you debug it when something breaks.

## How this connects to RAG / Phase 5

- This is the same "pretrained encoder + task-specific head" pattern used for the embedding model in Phase 4/5 (`sentence-transformers` is also a fine-tuned BERT-family model, just trained for similarity instead of classification).
- Fine-tuning here is optional for the final RAG app, but it demonstrates you can adapt a real model to a custom task — a common interview follow-up to "have you fine-tuned a transformer?".

## What's next

Phase 4: semantic search — embed documents with `sentence-transformers` and retrieve by cosine similarity (no training needed, just pretrained embeddings).
