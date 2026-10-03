# Document Classifier (Hugging Face BERT fine-tuning)

I fine-tuned `distilbert-base-uncased` on a small labeled dataset to classify short text snippets into four topics: AI, Finance, Healthcare, Security.

## Files

- `classify.py` — dataset, tokenizer, model, `Trainer`, evaluation, and a sanity-check prediction

## Run

```bash
# from project root, with venv active
pip install transformers datasets "accelerate>=1.1.0" scikit-learn
python experiments/document_classifier/classify.py
```

## What happens

1. 40 short example sentences (10 per topic) are split 80/20 into train/test.
2. Text is tokenized into BERT's vocabulary (WordPiece subwords + `[CLS]`/`[SEP]`).
3. `DistilBertForSequenceClassification` = pretrained DistilBERT body + a fresh classification head (4 output classes).
4. Hugging Face `Trainer` runs the standard train loop (forward → loss → backward → step), evaluating after every epoch.
5. After ~8 epochs the model reaches high accuracy on held-out sentences, including new text it never saw during training.

## Core concepts

### Pretrained model + fine-tuning (transfer learning)

DistilBERT was already trained on a huge amount of text to understand language generally. I **fine-tune** it: keep most of the learned weights, add a task-specific head, and train on a small labeled set. This works well with only 40 examples — far less data than training from scratch would need.

### Why the load report shows "MISSING" and "UNEXPECTED" keys

```
vocab_transform.*    | UNEXPECTED  <- BERT's pretraining head, not needed for classification
classifier.*         | MISSING     <- new classification head, randomly initialized, must be trained
```

This is expected — it's what "attach a new head to a pretrained body" looks like.

### Tokenization (WordPiece)

BERT breaks text into subword pieces (e.g. `"transformers"` → `["transform", "##ers"]`), so it can handle words it has never seen whole. `[CLS]` marks the start (its output embedding is used for classification); `[SEP]` marks sentence boundaries.

### `Trainer` vs writing the loop yourself

The neural net and transformer experiments wrote `forward → loss → backward → step` manually. Hugging Face's `Trainer` wraps that same loop plus batching, evaluation, logging, and device placement.

## Connection to the RAG app

The embedding model in Chroma (`sentence-transformers`) uses the same pattern — a pretrained BERT-family encoder adapted for a specific task (similarity search instead of classification). This experiment is practice with the Hugging Face stack the RAG app depends on.

## Related

Next: `experiments/embeddings_search/` — semantic search with embeddings and cosine similarity.
