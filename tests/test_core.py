from pathlib import Path

import pytest
import torch

from tinygpt.core import BytePairTokenizer, GPT, GPTConfig, TokenDataset, generate
from tinygpt.training import cosine_learning_rate, load_checkpoint, save_checkpoint


def tiny_config(vocab_size: int = 300) -> GPTConfig:
    return GPTConfig(
        vocab_size=vocab_size,
        context_length=16,
        embedding_dim=24,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )


def test_bpe_round_trip_and_persistence(tmp_path: Path):
    text = "banana bandana 🍌 " * 20
    tokenizer = BytePairTokenizer()
    tokenizer.train(text, vocab_size=290)
    encoded = tokenizer.encode(text, add_special_tokens=True)
    assert tokenizer.decode(encoded) == text
    assert len(encoded) < len(text.encode("utf-8"))

    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = BytePairTokenizer.load(path)
    assert restored.encode(text) == tokenizer.encode(text)
    assert restored.decode(restored.encode(text)) == text


def test_dataset_creates_shifted_targets():
    dataset = TokenDataset(list(range(30)), context_length=8, stride=4)
    inputs, targets = dataset[0]
    assert inputs.tolist() == list(range(8))
    assert targets.tolist() == list(range(1, 9))
    assert len(dataset) == 6


def test_gpt_forward_loss_and_backward():
    torch.manual_seed(1)
    model = GPT(tiny_config())
    inputs = torch.randint(0, 300, (2, 12))
    logits, loss = model(inputs, inputs)
    assert logits.shape == (2, 12, 300)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.token_embedding.weight.grad is not None
    assert model.output.weight.data_ptr() == model.token_embedding.weight.data_ptr()


def test_causal_mask_prevents_future_information():
    torch.manual_seed(2)
    model = GPT(tiny_config()).eval()
    first = torch.tensor([[1, 2, 3, 4, 5]])
    second = torch.tensor([[1, 2, 3, 99, 98]])
    first_logits, _ = model(first)
    second_logits, _ = model(second)
    torch.testing.assert_close(first_logits[:, :3], second_logits[:, :3])


def test_generation_is_deterministic_in_greedy_mode():
    torch.manual_seed(3)
    model = GPT(tiny_config()).eval()
    prompt = torch.tensor([[1, 2, 3]])
    output_a = generate(model, prompt, max_new_tokens=5, temperature=0)
    output_b = generate(model, prompt, max_new_tokens=5, temperature=0)
    assert torch.equal(output_a, output_b)
    assert output_a.shape == (1, 8)


def test_model_rejects_sequence_beyond_context():
    model = GPT(tiny_config())
    with pytest.raises(ValueError, match="exceeds context"):
        model(torch.ones((1, 17), dtype=torch.long))


def test_checkpoint_round_trip(tmp_path: Path):
    tokenizer = BytePairTokenizer()
    tokenizer.train("checkpoint test " * 20, vocab_size=275)
    model = GPT(tiny_config(tokenizer.vocab_size))
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, optimizer, 7, tokenizer)
    restored, restored_tokenizer, checkpoint = load_checkpoint(path, torch.device("cpu"))
    assert checkpoint["step"] == 7
    assert restored.parameter_count == model.parameter_count
    assert restored_tokenizer.merges == tokenizer.merges


def test_learning_rate_warmup_and_decay():
    peak = 1e-3
    assert cosine_learning_rate(0, 100, peak, 10) == pytest.approx(peak / 10)
    assert cosine_learning_rate(9, 100, peak, 10) == pytest.approx(peak)
    assert cosine_learning_rate(99, 100, peak, 10) < peak
