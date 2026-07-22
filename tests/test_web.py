import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from tinygpt.core import BytePairTokenizer, GPT, GPTConfig
from tinygpt.experiments import ExperimentStore
from tinygpt.training import save_checkpoint
from tinygpt.web import create_app


def client_for(tmp_path: Path) -> TestClient:
    store = ExperimentStore(tmp_path / "experiments.db")
    return TestClient(create_app(tmp_path, store))


def create_tiny_checkpoint(root: Path) -> None:
    text = "web generation checkpoint " * 20
    tokenizer = BytePairTokenizer()
    tokenizer.train(text, vocab_size=275)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=16,
        embedding_dim=24,
        num_heads=4,
        num_layers=2,
        dropout=0,
    )
    model = GPT(config)
    optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(root / "checkpoints" / "tiny.pt", model, optimizer, 3, tokenizer)


def test_health_tokenization_architecture_and_history(tmp_path: Path):
    client = client_for(tmp_path)
    assert client.get("/api/health").json()["status"] == "ok"

    tokenized = client.post(
        "/api/tokenize",
        json={"text": "banana bandana " * 10, "vocab_size": 280, "min_frequency": 2},
    )
    assert tokenized.status_code == 200
    assert tokenized.json()["tokens"] < tokenized.json()["bytes"]

    architecture = client.post(
        "/api/architecture",
        json={
            "vocab_size": 280,
            "context_length": 16,
            "embedding_dim": 24,
            "num_heads": 4,
            "num_layers": 2,
            "batch_size": 2,
        },
    )
    assert architecture.status_code == 200
    assert architecture.json()["parameters"]["total"] > 0
    assert client.get("/api/experiments").json()["count"] == 2


def test_generation_stream_and_checkpoint_security(tmp_path: Path):
    create_tiny_checkpoint(tmp_path)
    client = client_for(tmp_path)
    checkpoints = client.get("/api/checkpoints").json()
    assert checkpoints["items"][0]["name"] == "tiny.pt"

    response = client.post(
        "/api/generate",
        json={
            "checkpoint": "tiny.pt",
            "prompt": "web",
            "max_new_tokens": 3,
            "temperature": 0,
            "device": "cpu",
        },
    )
    messages = [json.loads(line) for line in response.text.splitlines()]
    assert response.status_code == 200
    assert messages[0]["type"] == "metadata"
    assert len([message for message in messages if message["type"] == "token"]) == 3
    assert messages[-1]["type"] == "complete"

    escaped = client.post(
        "/api/generate",
        json={"checkpoint": "../secret.pt", "prompt": "x", "max_new_tokens": 1},
    )
    assert escaped.status_code == 400
