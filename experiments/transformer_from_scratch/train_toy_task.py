# Train a tiny transformer to REVERSE a sequence of digits
# Input:  [3, 1, 7, 2]  ->  Output: [2, 7, 1, 3]
# Run: python train_toy_task.py

import torch
import torch.nn as nn
from transformer import TinyTransformer

VOCAB = 10       # digits 0-9
SEQ_LEN = 4
BATCH = 64
EPOCHS = 300

# make random sequences; target = reversed input
def make_batch(batch_size):
    x = torch.randint(0, VOCAB, (batch_size, SEQ_LEN))
    y = torch.flip(x, dims=[1])
    return x, y

model = TinyTransformer(vocab_size=VOCAB, d_model=32, n_heads=2, n_layers=2, d_ff=64)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Training tiny transformer to reverse sequences...")
print(f"Params: {sum(p.numel() for p in model.parameters()):,}\n")

for epoch in range(1, EPOCHS + 1):
    x, y = make_batch(BATCH)

    # forward: (batch, seq, vocab) -> flatten for CrossEntropyLoss
    logits = model(x)
    loss = loss_fn(logits.view(-1, VOCAB), y.view(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        # accuracy = fraction of positions predicted correctly
        preds = logits.argmax(dim=-1)
        acc = (preds == y).float().mean()
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | Acc: {acc:.1%}")

# show a few examples
print("\n--- Examples ---")
model.eval()
with torch.no_grad():
    x, y = make_batch(5)
    preds = model(x).argmax(dim=-1)
    for i in range(5):
        print(f"  in: {x[i].tolist()}  ->  pred: {preds[i].tolist()}  (target: {y[i].tolist()})")

print("\nDone!")
