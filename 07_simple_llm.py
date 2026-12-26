import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Config:
    vocab_size: int       # Number of different tokens
    block_size: int = 64  # Maximum context length
    n_embd: int = 64      # Size of the vector for each token
    n_head: int = 4       # Attention heads per block
    n_layer: int = 2      # Number of transformer blocks

# Character-level tokenizer: each character is one token
class CharTokenizer:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.char_to_id = {char: i for i, char in enumerate(self.chars)}

    def encode(self, text): return [self.char_to_id[char] for char in text]
    def decode(self, ids): return "".join(self.chars[i] for i in ids)

# Self-attention: each token looks at the previous tokens and picks what matters
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = config.n_head
        self.query = nn.Linear(config.n_embd, config.n_embd)  # What am I looking for?
        self.key = nn.Linear(config.n_embd, config.n_embd)    # What do I contain?
        self.value = nn.Linear(config.n_embd, config.n_embd)  # What do I share?
        self.proj = nn.Linear(config.n_embd, config.n_embd)

        # Lower triangular matrix: position t can only see positions 0..t
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape  # batch, time (tokens), channels (n_embd)

        # Split into heads: (B, T, C) → (B, n_head, T, head_size)
        def split(t): return t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))

        # attention = softmax(Q · Kᵀ / √head_size) · V
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))  # Hide the future
        weights = F.softmax(scores, dim=-1)
        out = weights @ v

        # Join the heads again: (B, n_head, T, head_size) → (B, T, C)
        return self.proj(out.transpose(1, 2).reshape(B, T, C))

# Transformer block: tokens communicate (attention), then each one "thinks" (MLP)
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
        )

    def forward(self, x):
        # The "x +" is a residual connection. It keeps gradients flowing in deep networks
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class SimpleLLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.norm = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size)
        self.apply(self._init_weights)

    # Small initial weights, so the untrained model gives every token a similar chance
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, ids, targets=None):
        T = ids.size(1)
        assert T <= self.config.block_size, f"Sequence of {T} tokens is longer than block_size"

        # Token meaning + token position
        positions = torch.arange(T, device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = self.norm(self.blocks(x))
        logits = self.head(x)  # One score per vocabulary token, for each position

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

if __name__ == "__main__":
    torch.manual_seed(42)

    text = "deep learning is learning by example"
    tokenizer = CharTokenizer(text)
    model = SimpleLLM(Config(vocab_size=len(tokenizer.chars)))

    # The target of each token is the next token
    ids = torch.tensor([tokenizer.encode(text)])
    inputs, targets = ids[:, :-1], ids[:, 1:]
    logits, loss = model(inputs, targets)

    print(f"Vocabulary: {len(tokenizer.chars)} characters")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Logits shape (batch, tokens, vocabulary): {tuple(logits.shape)}")

    # An untrained model only guesses, so its loss is close to ln(vocab_size)
    print(f"Untrained loss: {loss.item():.3f}")
    print(f"Random guess:   {math.log(len(tokenizer.chars)):.3f}")
