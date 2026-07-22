"""A compact GPT implementation built from first principles with PyTorch."""

from .core import BytePairTokenizer, GPT, GPTConfig, generate

__all__ = ["BytePairTokenizer", "GPT", "GPTConfig", "generate"]
__version__ = "1.0.0"
