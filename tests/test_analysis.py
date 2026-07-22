import math

import pytest

from tinygpt.analysis import architecture_report, parameter_breakdown, perplexity, tokenizer_report
from tinygpt.core import BytePairTokenizer, GPT, GPTConfig


def test_parameter_breakdown_deduplicates_tied_weights():
    config = GPTConfig(
        vocab_size=280,
        context_length=16,
        embedding_dim=24,
        num_heads=4,
        num_layers=2,
        dropout=0,
    )
    model = GPT(config)
    breakdown = parameter_breakdown(model)
    assert breakdown["total"] == model.parameter_count
    assert breakdown["output_projection"] == 0


def test_architecture_report_exposes_quadratic_attention_cost():
    small = GPTConfig(vocab_size=280, context_length=16, embedding_dim=24, num_heads=4, num_layers=2)
    large = GPTConfig(vocab_size=280, context_length=32, embedding_dim=24, num_heads=4, num_layers=2)
    small_report = architecture_report(small, batch_size=1)
    large_report = architecture_report(large, batch_size=1)
    assert large_report["attention_matrix_elements_per_layer"] == 4 * small_report["attention_matrix_elements_per_layer"]
    assert small_report["head_dimension"] == 6


def test_tokenizer_report_and_perplexity():
    text = "analysis analysis analysis"
    tokenizer = BytePairTokenizer()
    tokenizer.train(text, vocab_size=280)
    report = tokenizer_report(tokenizer, text)
    assert report["tokens"] < report["bytes"]
    assert report["preview"]
    assert perplexity(math.log(10)) == pytest.approx(10)
