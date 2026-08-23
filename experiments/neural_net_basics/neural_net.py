# Phase 1: Simple Neural Network (PyTorch)
# Input(64) -> Hidden(16, ReLU) -> Output(10)

import torch
import torch.nn as nn


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 32),   # 64 pixel inputs -> 32 hidden neurons
            nn.ReLU(),
            nn.Linear(32, 10),   # 32 hidden -> 10 outputs (digits 0-9)
        )

    def forward(self, x):
        return self.net(x)
