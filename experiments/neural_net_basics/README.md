# Neural Network with PyTorch

A simple feedforward network trained on handwritten digits (0–9). This was my starting point for understanding how models learn in PyTorch.

## Files

- `neural_net.py` — defines the network layers
- `train_digits.py` — loads data, trains, saves `model.pt`
- `predict.py` — test the model with sample or custom 8x8 input

## Run

```bash
pip install torch scikit-learn
python train_digits.py    # train and save model.pt
python predict.py         # test with your own input
```

## What happens

1. Load 8x8 pixel images of handwritten digits (0-9)
2. Network: 64 inputs → 32 hidden (ReLU) → 10 outputs
3. Each epoch: predict → loss → backward → update weights
4. After ~150 epochs, accuracy should reach ~97%

## PyTorch training loop

```python
outputs = model(X)          # 1. forward pass
loss = loss_fn(outputs, y)  # 2. compute loss
optimizer.zero_grad()       # 3. clear old gradients
loss.backward()             # 4. backprop (PyTorch does this for you)
optimizer.step()            # 5. update weights
```

This 5-step loop is the same for almost every PyTorch project.

## Test with your own input

The model expects **64 numbers** = one 8×8 image, flattened row by row.
Each value is **0–16** (0 = white, 16 = black), same format as sklearn digits.

1. Train once: `python train_digits.py` (creates `model.pt`)
2. Run: `python predict.py`

In `predict.py` you can:
- Change `idx = 0` to try different dataset samples (0–1796)
- Edit the `my_input` list with your own 64 pixel values

Example — draw a digit as `#` and `.`, then convert to numbers:

```
. . # # # # # .     →  row: [0, 0, 16, 16, 16, 16, 16, 0]
. . . . . # # .     →  row: [0, 0, 0, 0, 0, 16, 16, 0]
...
```

Flatten all 8 rows into one list of 64 numbers and pass to `predict()`.

## Core concepts

- **nn.Module** — base class for any neural network in PyTorch
- **nn.Linear** — a layer that does `output = input @ weights + bias`
- **nn.ReLU** — activation function (adds non-linearity)
- **CrossEntropyLoss** — standard loss for classification
- **Adam** — optimizer that updates weights
- **loss.backward()** — PyTorch automatically calculates all gradients

## Connection to the RAG app

Every model in the RAG pipeline — embeddings, reranker, LLM — relies on this same training loop under the hood. This experiment makes that foundation concrete.

## Related

Next: `experiments/transformer_from_scratch/` — self-attention, the architecture behind GPT and BERT.
