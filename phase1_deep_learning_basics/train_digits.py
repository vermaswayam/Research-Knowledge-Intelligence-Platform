# Train the neural network on handwritten digits (0-9)
# Run: python train_digits.py

import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from neural_net import NeuralNetwork

# load data
digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
y = torch.tensor(digits.target, dtype=torch.long)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# model, loss, optimizer
model = NeuralNetwork()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

print("Training...")
for epoch in range(1, 151):
    # forward pass
    model.train()
    outputs = model(X_train)
    loss = loss_fn(outputs, y_train)

    # backward pass (PyTorch calculates gradients automatically)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # check accuracy every 20 epochs
    if epoch % 20 == 0:
        model.eval()
        with torch.no_grad():
            preds = model(X_test).argmax(dim=1)
            acc = (preds == y_test).float().mean()
        print(f"Epoch {epoch} | Loss: {loss.item():.4f} | Accuracy: {acc:.1%}")

print("\nDone!")
