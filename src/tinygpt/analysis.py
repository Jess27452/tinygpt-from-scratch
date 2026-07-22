"""Model and tokenizer analysis utilities used by the CLI and web laboratory."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict

import torch

from .core import BytePairTokenizer, GPT, GPTConfig


def parameter_breakdown(model: GPT) -> dict[str, int]:
    """Count unique parameters by architectural component.

    Parameters are deduplicated by storage identity so tied embedding/output
    weights are counted exactly once.
    """
    groups = {
        "token_embedding": model.token_embedding,
        "position_embedding": model.position_embedding,
        "transformer_blocks": model.blocks,
        "final_norm": model.final_norm,
        "output_projection": model.output,
    }
    seen: set[int] = set()
    breakdown: dict[str, int] = {}
    for name, module in groups.items():
        count = 0
        for parameter in module.parameters():
            identity = parameter.data_ptr()
            if identity not in seen:
                seen.add(identity)
                count += parameter.numel()
        breakdown[name] = count
    breakdown["total"] = sum(breakdown.values())
    return breakdown


def estimate_training_memory(config: GPTConfig, batch_size: int = 8) -> dict[str, float]:
    """Return transparent first-order memory estimates in MiB.

    The estimate is intentionally approximate. It separates parameters,
    gradients, AdamW state, and the largest attention-score activations so the
    user can see why context length has a quadratic cost.
    """
    model = GPT(config)
    parameters = model.parameter_count
    parameter_bytes = parameters * 4
    gradient_bytes = parameters * 4
    adam_bytes = parameters * 8
    attention_score_bytes = (
        batch_size
        * config.num_layers
        * config.num_heads
        * config.context_length
        * config.context_length
        * 4
    )
    hidden_activation_bytes = (
        batch_size
        * config.num_layers
        * config.context_length
        * config.embedding_dim
        * 4
        * 8
    )
    total = (
        parameter_bytes
        + gradient_bytes
        + adam_bytes
        + attention_score_bytes
        + hidden_activation_bytes
    )
    mib = 1024**2
    return {
        "parameters_mib": round(parameter_bytes / mib, 2),
        "gradients_mib": round(gradient_bytes / mib, 2),
        "optimizer_mib": round(adam_bytes / mib, 2),
        "attention_scores_mib": round(attention_score_bytes / mib, 2),
        "other_activations_mib": round(hidden_activation_bytes / mib, 2),
        "estimated_total_mib": round(total / mib, 2),
    }


def tokenizer_report(
    tokenizer: BytePairTokenizer, text: str, preview_limit: int = 200
) -> dict[str, object]:
    """Describe compression and token composition for one piece of text."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    byte_count = len(text.encode("utf-8"))
    frequencies = Counter(ids)
    preview = [
        {
            "id": token_id,
            "piece": tokenizer.token_piece(token_id),
            "byte_length": len(tokenizer.vocab[token_id]),
        }
        for token_id in ids[:preview_limit]
    ]
    return {
        "bytes": byte_count,
        "tokens": len(ids),
        "vocab_size": tokenizer.vocab_size,
        "compression_ratio": round(len(ids) / max(byte_count, 1), 4),
        "unique_tokens": len(frequencies),
        "most_common": [
            {
                "id": token_id,
                "piece": tokenizer.token_piece(token_id),
                "count": count,
            }
            for token_id, count in frequencies.most_common(10)
        ],
        "preview": preview,
        "truncated": len(ids) > preview_limit,
    }


def architecture_report(config: GPTConfig, batch_size: int = 8) -> dict[str, object]:
    """Produce a JSON-ready architecture and resource report."""
    model = GPT(config)
    head_dimension = config.embedding_dim // config.num_heads
    return {
        "config": asdict(config),
        "head_dimension": head_dimension,
        "parameters": parameter_breakdown(model),
        "memory": estimate_training_memory(config, batch_size),
        "attention_matrix_elements_per_layer": (
            batch_size * config.num_heads * config.context_length**2
        ),
        "context_scaling": "quadratic",
    }


def perplexity(loss: float) -> float:
    """Convert cross-entropy loss in natural-log units to perplexity."""
    return math.exp(min(loss, 20.0))


@torch.no_grad()
def next_token_distribution(
    model: GPT,
    input_ids: torch.Tensor,
    tokenizer: BytePairTokenizer,
    limit: int = 10,
) -> list[dict[str, float | int | str]]:
    """Return the most likely next tokens for an encoded prompt."""
    model.eval()
    context = input_ids[:, -model.config.context_length :]
    logits, _ = model(context)
    probabilities = torch.softmax(logits[:, -1, :], dim=-1)
    values, indices = torch.topk(probabilities, min(limit, probabilities.shape[-1]))
    return [
        {
            "id": int(token_id),
            "piece": tokenizer.token_piece(int(token_id)),
            "probability": round(float(probability), 6),
        }
        for probability, token_id in zip(values[0], indices[0])
    ]
