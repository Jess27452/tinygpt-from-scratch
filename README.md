# TinyGPT From Scratch

A complete, inspectable GPT-style language model that starts with raw UTF-8 text and ends with generated text. The project uses PyTorch for tensors and automatic differentiation, but implements the tokenizer, attention, transformer blocks, training schedule, checkpointing, and decoding pipeline directly.

Inspired by the learning path in [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch). This is an original compact implementation designed as a standalone portfolio project, not a copy of the book repository.

## What it demonstrates

- A byte-level byte-pair encoding tokenizer trained from the target corpus
- Token and positional embeddings
- Masked multi-head self-attention written with explicit tensor operations
- Pre-normalized transformer blocks and GELU feed-forward networks
- Tied input embedding and language-model output weights
- Autoregressive next-token training
- Warmup plus cosine learning-rate decay
- Gradient accumulation, clipping, and CUDA mixed precision
- Validation splits, deterministic seeds, atomic checkpoints, and resume support
- Greedy, temperature, top-k, and nucleus sampling
- Unit tests for causality, gradients, tokenizer persistence, generation, and checkpoints
- Continuous integration on GitHub Actions

## Architecture

```text
raw UTF-8 text
      │
      ▼
byte-level BPE tokenizer ──► token windows ──► shifted targets
                                      │
                                      ▼
                         token + position embeddings
                                      │
                      ┌───────────────┴───────────────┐
                      │ pre-norm causal self-attention│
                      │ pre-norm feed-forward network │ × N
                      └───────────────┬───────────────┘
                                      ▼
                         tied vocabulary projection
                                      │
                      cross-entropy loss / sampling
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Train the tokenizer and inspect its compression:

```bash
tinygpt tokenize --text data/tiny_corpus.txt --vocab-size 320
```

Pretrain a small model:

```bash
tinygpt train \
  --corpus data/tiny_corpus.txt \
  --config configs/tiny.json \
  --checkpoint checkpoints/tinygpt.pt \
  --epochs 20 \
  --batch-size 8
```

Generate text from the checkpoint:

```bash
tinygpt generate \
  --checkpoint checkpoints/tinygpt.pt \
  --prompt "Language models" \
  --tokens 80 \
  --temperature 0.8 \
  --top-p 0.95
```

Resume a stopped run:

```bash
tinygpt train --corpus data/tiny_corpus.txt --checkpoint checkpoints/tinygpt.pt --resume
```

## Configuration

`configs/tiny.json` is intentionally laptop-sized. Increase `embedding_dim`, `num_layers`, `num_heads`, and `context_length` for larger experiments. The tokenizer may produce fewer tokens than the requested vocabulary when the corpus has no repeated pairs left; the model automatically uses the tokenizer's actual vocabulary size.

For meaningful language generation, replace the tiny example corpus with a clean text dataset containing at least several megabytes. Training a genuinely large language model requires far more data and compute; this repository focuses on making the complete mechanism understandable and testable.

## Tests

```bash
pytest
ruff check src tests
```

## Improvements over a minimal tutorial implementation

1. **Reproducibility:** seeds control model initialization, data splitting, and sampling.
2. **Reliable recovery:** checkpoints include model, optimizer, tokenizer, configuration, and step state, and are written atomically.
3. **Training stability:** warmup, cosine decay, gradient clipping, accumulation, and automatic mixed precision are included.
4. **Decoding controls:** top-k and nucleus filtering can be combined, with deterministic greedy decoding for tests.
5. **Engineering quality:** installable package, typed configuration, CLI workflows, validation, CI, and focused tests.

## Attribution

Sebastian Raschka's [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch) is the conceptual inspiration and an excellent deeper, chapter-by-chapter resource. This repository's code and project structure were independently written for a compact end-to-end implementation.

## License

MIT
