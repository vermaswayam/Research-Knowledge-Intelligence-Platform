# Phase 2: Tiny Transformer from scratch (PyTorch)
# Building blocks: attention -> multi-head -> positional encoding -> full block

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --- 1. Scaled Dot-Product Attention ---
# Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
def attention(Q, K, V):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)  # how much each position looks at others
    weights = F.softmax(scores, dim=-1)
    return weights @ V


# --- 2. Multi-Head Attention ---
# Split into several "heads" so the model can attend to different things at once
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)  # Query projection
        self.W_k = nn.Linear(d_model, d_model)  # Key projection
        self.W_v = nn.Linear(d_model, d_model)  # Value projection
        self.W_o = nn.Linear(d_model, d_model)  # output projection

    def forward(self, x):
        B, T, C = x.shape  # batch, sequence length, d_model

        # project then reshape into (batch, heads, seq, d_k)
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        out = attention(Q, K, V)  # (B, heads, T, d_k)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # merge heads
        return self.W_o(out)


# --- 3. Positional Encoding ---
# Attention has no sense of order, so we add sin/cos position signals
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=50):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)  # not a learnable parameter

    def forward(self, x):
        # x: (batch, seq, d_model)
        return x + self.pe[: x.size(1)]


# --- 4. Feed-Forward Network (inside every transformer block) ---
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


# --- 5. One Transformer Block ---
# attention + residual + layernorm, then FFN + residual + layernorm
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.norm1(x + self.attn(x))  # residual connection around attention
        x = self.norm2(x + self.ff(x))    # residual connection around FFN
        return x


# --- 6. Full Tiny Transformer ---
# embed tokens -> add positions -> N blocks -> predict a token per position
class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_len=10):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.pos(self.embed(x))
        for block in self.blocks:
            x = block(x)
        return self.head(x)
