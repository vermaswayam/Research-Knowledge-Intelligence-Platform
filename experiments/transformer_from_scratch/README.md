# Phase 2: Transformer from Scratch (PyTorch)

Two files. You build the same ideas that power GPT and BERT — **without** calling Hugging Face yet.

## Files

- `transformer.py` — attention, multi-head, positional encoding, transformer block, full model
- `train_toy_task.py` — trains the model to **reverse** sequences of digits

## Run

```bash
# from project root, with venv active
python experiments/transformer_from_scratch/train_toy_task.py
```

## What happens

1. Make random digit sequences, e.g. `[3, 1, 7, 2]`
2. Target is the reverse: `[2, 7, 1, 3]`
3. Tiny transformer (~18k params) learns this via self-attention
4. After ~200 epochs, loss drops and accuracy hits ~100%

## Key ideas (interview gold)

### Q / K / V (Query, Key, Value)

For each token:
- **Query** = "what am I looking for?"
- **Key** = "what do I contain?"
- **Value** = "what information do I pass along?"

Attention score = how well my Query matches your Key. Softmax turns scores into weights, then weighted-sum the Values.

```
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
```

The `/ sqrt(d_k)` keeps scores from getting huge (scaled dot-product).

### Multi-head attention

Run several attentions in parallel ("heads"), each on a slice of the embedding. Different heads can learn different relationships (e.g. one looks at neighbors, another at the far end of the sequence — useful for reverse!).

### Positional encoding

Self-attention alone has **no idea of order** (`[1,2,3]` looks the same as `[3,2,1]`). We add sin/cos waves based on position so the model knows "this is token #0 vs token #3".

### Residual + LayerNorm

Every block does:
```
x = LayerNorm(x + Attention(x))
x = LayerNorm(x + FeedForward(x))
```
Residuals help gradients flow; LayerNorm stabilizes training. Same pattern as in real transformers.

### Encoder vs decoder (know this for interviews)

| | Encoder (BERT-style) | Decoder (GPT-style) |
|---|---|---|
| Attention | full (every token sees all) | causal (only past tokens) |
| Typical use | understanding / classification | next-token generation |

This phase uses **encoder-style** (full attention) — fine for reverse, because the model may look at the whole input.

### Causal masking (for later / GPT)

In language models, position `i` must not see positions `> i`. You mask future scores to `-inf` before softmax. We don't need it for reverse; you'll meet it when generating text.

## How this connects to RAG / Phase 5

- Embeddings in Phase 4/5 come from transformers (same attention idea).
- The LLM that answers your questions (Groq Llama) **is** a big decoder transformer.
- Understanding Q/K/V here makes "how does retrieval + generation work?" much clearer later.

## What's next

Phase 3: stop building from scratch — fine-tune a real pretrained BERT (Hugging Face) as a document classifier.
