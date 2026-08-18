# Phase 1: Neural Network with PyTorch

Two files. Uses **PyTorch** — the most common deep learning library (good for resume).

## Files

- `neural_net.py` — defines the network layers
- `train_digits.py` — loads data, trains, prints accuracy

## Run

```bash
pip install torch scikit-learn
python train_digits.py
```

## What happens

1. Load 8x8 pixel images of handwritten digits (0-9)
2. Network: 64 inputs -> 16 hidden (ReLU) -> 10 outputs
3. Each epoch: predict -> loss -> backward -> update weights
4. After ~150 epochs, accuracy should reach ~97%

## PyTorch training loop (memorize this)

```python
outputs = model(X)          # 1. forward pass
loss = loss_fn(outputs, y)  # 2. compute loss
optimizer.zero_grad()       # 3. clear old gradients
loss.backward()             # 4. backprop (PyTorch does this for you)
optimizer.step()            # 5. update weights
```

This 5-step loop is the same for almost every PyTorch project.

## Key ideas

- **nn.Module** — base class for any neural network in PyTorch
- **nn.Linear** — a layer that does `output = input @ weights + bias`
- **nn.ReLU** — activation function (adds non-linearity)
- **CrossEntropyLoss** — standard loss for classification
- **Adam** — optimizer that updates weights (better than plain SGD)
- **loss.backward()** — PyTorch automatically calculates all gradients

## Why PyTorch on resume?

PyTorch is used at Meta, Tesla, OpenAI, Hugging Face, and most AI research labs.
Showing you built a project with PyTorch (not just called APIs) is a strong signal.

## What's next

Phase 2: build a **Transformer from scratch** in PyTorch (self-attention, the architecture behind GPT/BERT).
