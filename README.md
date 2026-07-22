# TinyGPT Laboratory — From Scratch

A complete, inspectable GPT-style language model and full-stack experimentation laboratory. It starts with raw UTF-8 text and ends with streamed generated text, with a FastAPI backend, responsive browser interface, model-scaling analysis, and persistent SQLite experiment history. PyTorch supplies tensors and automatic differentiation, while the tokenizer, attention, Transformer blocks, training schedule, checkpointing, decoding, and analysis pipeline are implemented directly.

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
- Token-by-token NDJSON streaming over HTTP
- Interactive tokenizer, architecture, and generation workbenches
- Parameter deduplication for tied weights and transparent memory estimation
- Secure checkpoint discovery with traversal protection and in-process model caching
- Persistent SQLite experiment tracking
- OpenAPI documentation, Docker image, and Compose deployment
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

The interactive system adds a second architecture around the model:

```text
browser laboratory
  ├── tokenizer microscope
  ├── architecture calculator
  ├── streaming generation console
  └── experiment ledger
             │ JSON / NDJSON
             ▼
FastAPI application
  ├── request validation
  ├── safe checkpoint registry + model cache
  ├── tokenizer/model analysis services
  ├── streaming inference
  └── SQLite experiment store
             │
             ▼
TinyGPT tokenizer, Transformer, training, and checkpoints
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Interactive web laboratory

Launch the application:

```bash
tinygpt-web
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The interface includes:

- **Tokenizer microscope:** trains byte-level BPE on submitted text, renders individual token pieces, measures compression, and charts token frequency.
- **Architecture calculator:** validates arbitrary GPT dimensions, calculates unique parameters despite tied weights, exposes head width, and estimates parameter, gradient, AdamW, attention, and activation memory.
- **Generation console:** discovers local `.pt` checkpoints, caches loaded models by path/device/modification time, shows the initial next-token distribution, and streams every sampled token to the browser.
- **Experiment ledger:** stores tokenizer, architecture, and generation runs in SQLite with request data, results, UTC timestamps, and duration.

FastAPI publishes interactive OpenAPI documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### API surface

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Report PyTorch and accelerator availability |
| `GET` | `/api/checkpoints` | List safe local checkpoints and metadata |
| `POST` | `/api/tokenize` | Train BPE and return token-level analysis |
| `POST` | `/api/architecture` | Calculate parameters and memory estimates |
| `POST` | `/api/generate` | Stream metadata, tokens, and completion as NDJSON |
| `GET` | `/api/experiments` | Read persistent experiment history |

### Docker

```bash
docker compose up --build
```

Compose mounts `checkpoints/` and `artifacts/` so model files and experiment history survive container recreation.

## Command-line workflows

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

Estimate model parameters and training memory without starting training:

```bash
tinygpt analyze --config configs/tiny.json --batch-size 8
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
5. **Streaming inference:** generation is factored into a reusable token iterator and transported to the browser as newline-delimited JSON.
6. **Model observability:** tokenizer composition, next-token probabilities, component-level parameters, and quadratic attention cost are visible rather than hidden.
7. **Full-stack engineering:** validated API contracts, checkpoint security, model caching, SQLite persistence, responsive UI, OpenAPI, Docker, CI, and focused tests.

## Attribution

Sebastian Raschka's [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch) is the conceptual inspiration and an excellent deeper, chapter-by-chapter resource. This repository's code and project structure were independently written for a compact end-to-end implementation.

## License

MIT
