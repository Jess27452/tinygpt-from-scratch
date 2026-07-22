"""Command-line interface for tokenizer training, pretraining, and generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .analysis import architecture_report
from .core import BytePairTokenizer, GPTConfig, generate
from .training import TrainConfig, load_checkpoint, select_device, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tinygpt", description="Build and train a GPT from scratch")
    commands = parser.add_subparsers(dest="command", required=True)

    tokenize = commands.add_parser("tokenize", help="train and inspect a byte-pair tokenizer")
    tokenize.add_argument("--text", required=True)
    tokenize.add_argument("--vocab-size", type=int, default=512)
    tokenize.add_argument("--output", default="artifacts/tokenizer.json")

    pretrain = commands.add_parser("train", help="pretrain a small decoder-only transformer")
    pretrain.add_argument("--corpus", required=True)
    pretrain.add_argument("--config", default="configs/tiny.json")
    pretrain.add_argument("--checkpoint", default="checkpoints/tinygpt.pt")
    pretrain.add_argument("--epochs", type=int, default=5)
    pretrain.add_argument("--batch-size", type=int, default=16)
    pretrain.add_argument("--learning-rate", type=float, default=3e-4)
    pretrain.add_argument("--accumulate", type=int, default=1)
    pretrain.add_argument("--device", default="auto")
    pretrain.add_argument("--resume", action="store_true")

    sample = commands.add_parser("generate", help="sample text from a checkpoint")
    sample.add_argument("--checkpoint", required=True)
    sample.add_argument("--prompt", default="Language models")
    sample.add_argument("--tokens", type=int, default=80)
    sample.add_argument("--temperature", type=float, default=0.8)
    sample.add_argument("--top-k", type=int, default=50)
    sample.add_argument("--top-p", type=float, default=0.95)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--device", default="auto")

    inspect = commands.add_parser("inspect", help="show checkpoint architecture and size")
    inspect.add_argument("--checkpoint", required=True)
    inspect.add_argument("--device", default="cpu")

    analyze = commands.add_parser("analyze", help="estimate model parameters and training memory")
    analyze.add_argument("--config", default="configs/tiny.json")
    analyze.add_argument("--batch-size", type=int, default=8)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "tokenize":
        text = Path(args.text).read_text(encoding="utf-8")
        tokenizer = BytePairTokenizer()
        tokenizer.train(text, vocab_size=args.vocab_size)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(output)
        encoded = tokenizer.encode(text)
        print(json.dumps({"vocab_size": tokenizer.vocab_size, "bytes": len(text.encode()), "tokens": len(encoded), "compression_ratio": len(encoded) / max(len(text.encode()), 1)}, indent=2))
    elif args.command == "train":
        corpus = Path(args.corpus).read_text(encoding="utf-8")
        model_config = GPTConfig.from_json(args.config)
        train_config = TrainConfig(batch_size=args.batch_size, epochs=args.epochs, learning_rate=args.learning_rate, gradient_accumulation=args.accumulate)
        metrics = train(corpus, model_config, train_config, args.checkpoint, select_device(args.device), args.resume)
        print(json.dumps(metrics, indent=2))
    elif args.command == "generate":
        device = select_device(args.device)
        model, tokenizer, _ = load_checkpoint(args.checkpoint, device)
        input_ids = torch.tensor([tokenizer.encode(args.prompt, add_special_tokens=True)[:-1]], device=device)
        random = torch.Generator(device=device).manual_seed(args.seed)
        output = generate(model, input_ids, args.tokens, args.temperature, args.top_k, args.top_p, generator=random)
        print(tokenizer.decode(output[0].tolist()))
    elif args.command == "inspect":
        device = select_device(args.device)
        model, tokenizer, checkpoint = load_checkpoint(args.checkpoint, device)
        print(json.dumps({"config": model.config_dict(), "parameters": model.parameter_count, "vocab_size": tokenizer.vocab_size, "step": checkpoint["step"]}, indent=2))
    elif args.command == "analyze":
        config = GPTConfig.from_json(args.config)
        print(json.dumps(architecture_report(config, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
