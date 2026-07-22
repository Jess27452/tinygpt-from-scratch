"""Tokenizer, data pipeline, transformer, and decoding in one inspectable module."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class BytePairTokenizer:
    """A dependency-free byte-level BPE tokenizer with two reserved special tokens."""

    BOS_ID = 256
    EOS_ID = 257
    FIRST_MERGE_ID = 258

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = merges or []
        self._rebuild()

    def _rebuild(self) -> None:
        self.merge_to_id = {
            pair: self.FIRST_MERGE_ID + index for index, pair in enumerate(self.merges)
        }
        self.vocab: dict[int, bytes] = {index: bytes([index]) for index in range(256)}
        for pair, token_id in self.merge_to_id.items():
            self.vocab[token_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    @property
    def vocab_size(self) -> int:
        return self.FIRST_MERGE_ID + len(self.merges)

    @staticmethod
    def _merge(tokens: list[int], pair: tuple[int, int], token_id: int) -> list[int]:
        output: list[int] = []
        index = 0
        while index < len(tokens):
            if index + 1 < len(tokens) and (tokens[index], tokens[index + 1]) == pair:
                output.append(token_id)
                index += 2
            else:
                output.append(tokens[index])
                index += 1
        return output

    def train(self, text: str, vocab_size: int = 512, min_frequency: int = 2) -> None:
        if vocab_size < self.FIRST_MERGE_ID:
            raise ValueError(f"vocab_size must be at least {self.FIRST_MERGE_ID}")
        tokens = list(text.encode("utf-8"))
        self.merges = []
        while self.FIRST_MERGE_ID + len(self.merges) < vocab_size and len(tokens) > 1:
            counts: dict[tuple[int, int], int] = {}
            for pair in zip(tokens, tokens[1:]):
                counts[pair] = counts.get(pair, 0) + 1
            pair, frequency = max(counts.items(), key=lambda item: (item[1], item[0]))
            if frequency < min_frequency:
                break
            token_id = self.FIRST_MERGE_ID + len(self.merges)
            self.merges.append(pair)
            tokens = self._merge(tokens, pair, token_id)
        self._rebuild()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens = list(text.encode("utf-8"))
        for pair, token_id in self.merge_to_id.items():
            tokens = self._merge(tokens, pair, token_id)
        if add_special_tokens:
            return [self.BOS_ID, *tokens, self.EOS_ID]
        return tokens

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        pieces = []
        for token_id in token_ids:
            if token_id in {self.BOS_ID, self.EOS_ID}:
                if skip_special_tokens:
                    continue
                pieces.append(b"")
            elif token_id in self.vocab:
                pieces.append(self.vocab[token_id])
            else:
                raise ValueError(f"unknown token id: {token_id}")
        return b"".join(pieces).decode("utf-8", errors="replace")

    def token_piece(self, token_id: int) -> str:
        """Return a human-readable representation of one vocabulary item."""
        if token_id == self.BOS_ID:
            return "<BOS>"
        if token_id == self.EOS_ID:
            return "<EOS>"
        if token_id not in self.vocab:
            raise ValueError(f"unknown token id: {token_id}")
        return self.vocab[token_id].decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        payload = {"version": 1, "merges": [list(pair) for pair in self.merges]}
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BytePairTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(pair) for pair in payload["merges"]])


class TokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Overlapping fixed-length next-token prediction windows."""

    def __init__(self, token_ids: list[int], context_length: int, stride: int | None = None) -> None:
        if context_length < 2:
            raise ValueError("context_length must be at least 2")
        if len(token_ids) <= context_length:
            raise ValueError("corpus is shorter than one context window")
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.context_length = context_length
        self.stride = stride or context_length
        self.starts = list(range(0, len(token_ids) - context_length, self.stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[index]
        chunk = self.tokens[start : start + self.context_length + 1]
        return chunk[:-1], chunk[1:]


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 512
    context_length: int = 128
    embedding_dim: int = 192
    num_heads: int = 6
    num_layers: int = 6
    dropout: float = 0.1
    bias: bool = False

    def __post_init__(self) -> None:
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if min(self.vocab_size, self.context_length, self.embedding_dim, self.num_heads, self.num_layers) < 1:
            raise ValueError("model dimensions must be positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "GPTConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        self.qkv = nn.Linear(config.embedding_dim, 3 * config.embedding_dim, bias=config.bias)
        self.projection = nn.Linear(config.embedding_dim, config.embedding_dim, bias=config.bias)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        mask = torch.tril(torch.ones(config.context_length, config.context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, config.context_length, config.context_length))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, length, width = inputs.shape
        query, key, value = self.qkv(inputs).chunk(3, dim=-1)
        shape = (batch, length, self.num_heads, self.head_dim)
        query = query.view(shape).transpose(1, 2)
        key = key.view(shape).transpose(1, 2)
        value = value.view(shape).transpose(1, 2)
        scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :length, :length], float("-inf"))
        weights = self.attention_dropout(F.softmax(scores, dim=-1))
        output = (weights @ value).transpose(1, 2).contiguous().view(batch, length, width)
        return self.residual_dropout(self.projection(output))


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.embedding_dim, 4 * config.embedding_dim, bias=config.bias),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * config.embedding_dim, config.embedding_dim, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.embedding_dim)
        self.feed_forward = FeedForward(config)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs + self.attention(self.attention_norm(inputs))
        return inputs + self.feed_forward(self.feed_forward_norm(inputs))


class GPT(nn.Module):
    """Decoder-only transformer with tied token embedding and output weights."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.output = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, length = input_ids.shape
        if length > self.config.context_length:
            raise ValueError(f"sequence length {length} exceeds context window")
        positions = torch.arange(length, device=input_ids.device)
        hidden = self.dropout(self.token_embedding(input_ids) + self.position_embedding(positions))
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.output(self.final_norm(hidden))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def config_dict(self) -> dict[str, object]:
        return asdict(self.config)


def sample_next_token(
    next_logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one token from logits after temperature, top-k, and top-p filtering."""
    if temperature < 0:
        raise ValueError("temperature cannot be negative")
    if temperature == 0:
        return next_logits.argmax(dim=-1, keepdim=True)
    next_logits = next_logits / temperature
    if top_k is not None:
        threshold = torch.topk(next_logits, min(top_k, next_logits.size(-1))).values[:, -1:]
        next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
    if top_p is not None and top_p < 1:
        sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
        probabilities = F.softmax(sorted_logits, dim=-1)
        remove = probabilities.cumsum(dim=-1) - probabilities > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        next_logits = torch.full_like(next_logits, float("-inf")).scatter(
            1, sorted_indices, sorted_logits
        )
    probabilities = F.softmax(next_logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator)


def generate_stream(
    model: GPT,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    eos_id: int | None = BytePairTokenizer.EOS_ID,
    generator: torch.Generator | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield ``(complete_sequence, new_token)`` after every decoding step."""
    model.eval()
    for _ in range(max_new_tokens):
        context = input_ids[:, -model.config.context_length :]
        with torch.no_grad():
            logits, _ = model(context)
        next_token = sample_next_token(
            logits[:, -1, :], temperature, top_k, top_p, generator
        )
        input_ids = torch.cat((input_ids, next_token), dim=1)
        yield input_ids, next_token
        if eos_id is not None and torch.all(next_token == eos_id):
            break


@torch.no_grad()
def generate(
    model: GPT,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    eos_id: int | None = BytePairTokenizer.EOS_ID,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Autoregressive sampling with temperature, top-k, and nucleus filtering."""
    output = input_ids
    for output, _ in generate_stream(
        model,
        input_ids,
        max_new_tokens,
        temperature,
        top_k,
        top_p,
        eos_id,
        generator,
    ):
        pass
    return output
