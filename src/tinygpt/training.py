"""Reproducible pretraining with validation, warmup, accumulation, and resume."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from .core import BytePairTokenizer, GPT, GPTConfig, TokenDataset


@dataclass
class TrainConfig:
    batch_size: int = 16
    epochs: int = 5
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 20
    gradient_accumulation: int = 1
    gradient_clip: float = 1.0
    validation_fraction: float = 0.1
    seed: int = 42
    log_every: int = 10


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_learning_rate(step: int, total_steps: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total_steps - warmup, 1)
    return peak * 0.1 + peak * 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: GPT, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    for inputs, targets in loader:
        _, loss = model(inputs.to(device), targets.to(device))
        if loss is not None:
            losses.append(loss.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def save_checkpoint(
    path: str | Path,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokenizer: BytePairTokenizer,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "model_config": model.config_dict(),
            "tokenizer_merges": tokenizer.merges,
        },
        temporary,
    )
    temporary.replace(path)


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[GPT, BytePairTokenizer, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    tokenizer = BytePairTokenizer([tuple(pair) for pair in checkpoint["tokenizer_merges"]])
    return model.to(device), tokenizer, checkpoint


def train(
    corpus: str,
    model_config: GPTConfig,
    train_config: TrainConfig,
    checkpoint_path: str | Path,
    device: torch.device,
    resume: bool = False,
) -> dict[str, float | int]:
    seed_everything(train_config.seed)
    checkpoint_path = Path(checkpoint_path)
    if resume and checkpoint_path.exists():
        model, tokenizer, checkpoint = load_checkpoint(checkpoint_path, device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
        )
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
    else:
        tokenizer = BytePairTokenizer()
        tokenizer.train(corpus, vocab_size=model_config.vocab_size)
        effective_config = GPTConfig(**{**model_config.__dict__, "vocab_size": tokenizer.vocab_size})
        model = GPT(effective_config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
        )
        start_step = 0

    token_ids = tokenizer.encode(corpus, add_special_tokens=True)
    dataset = TokenDataset(token_ids, model.config.context_length, stride=model.config.context_length // 2)
    validation_size = max(1, int(len(dataset) * train_config.validation_fraction))
    if len(dataset) < 3:
        validation_size = 1
    training_size = len(dataset) - validation_size
    if training_size < 1:
        raise ValueError("corpus needs enough tokens for training and validation windows")
    split_generator = torch.Generator().manual_seed(train_config.seed)
    training_set, validation_set = random_split(
        dataset, [training_size, validation_size], generator=split_generator
    )
    training_loader = DataLoader(training_set, batch_size=train_config.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=train_config.batch_size)
    updates_per_epoch = math.ceil(len(training_loader) / train_config.gradient_accumulation)
    total_steps = start_step + train_config.epochs * updates_per_epoch
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step = start_step
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(train_config.epochs):
        running_loss = 0.0
        for batch_index, (inputs, targets) in enumerate(training_loader, start=1):
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                _, loss = model(inputs, targets)
                assert loss is not None
                scaled_loss = loss / train_config.gradient_accumulation
            scaler.scale(scaled_loss).backward()
            running_loss += loss.item()
            should_update = (
                batch_index % train_config.gradient_accumulation == 0
                or batch_index == len(training_loader)
            )
            if should_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.gradient_clip)
                learning_rate = cosine_learning_rate(
                    step, total_steps, train_config.learning_rate, train_config.warmup_steps
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % train_config.log_every == 0:
                    print(f"step={step} train_loss={running_loss / batch_index:.4f} lr={learning_rate:.2e}")
        validation_loss = evaluate(model, validation_loader, device)
        print(f"epoch={epoch + 1} validation_loss={validation_loss:.4f}")
        save_checkpoint(checkpoint_path, model, optimizer, step, tokenizer)

    return {
        "steps": step,
        "parameters": model.parameter_count,
        "validation_loss": validation_loss,
        "vocab_size": tokenizer.vocab_size,
    }
