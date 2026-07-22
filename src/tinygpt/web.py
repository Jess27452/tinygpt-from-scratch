"""FastAPI application for the interactive TinyGPT laboratory."""

from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Lock
import torch
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .analysis import architecture_report, next_token_distribution, tokenizer_report
from .core import BytePairTokenizer, GPT, GPTConfig, generate_stream
from .experiments import ExperimentStore
from .training import load_checkpoint, select_device


class TokenizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    vocab_size: int = Field(default=320, ge=258, le=4096)
    min_frequency: int = Field(default=2, ge=2, le=1000)


class ArchitectureRequest(BaseModel):
    vocab_size: int = Field(default=512, ge=258, le=100_000)
    context_length: int = Field(default=128, ge=8, le=4096)
    embedding_dim: int = Field(default=192, ge=8, le=4096)
    num_heads: int = Field(default=6, ge=1, le=128)
    num_layers: int = Field(default=6, ge=1, le=128)
    dropout: float = Field(default=0.1, ge=0, lt=1)
    bias: bool = False
    batch_size: int = Field(default=8, ge=1, le=1024)

    @model_validator(mode="after")
    def validate_heads(self) -> "ArchitectureRequest":
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        return self


class GenerateRequest(BaseModel):
    checkpoint: str = Field(min_length=1, max_length=200)
    prompt: str = Field(min_length=1, max_length=20_000)
    max_new_tokens: int = Field(default=80, ge=1, le=1000)
    temperature: float = Field(default=0.8, ge=0, le=3)
    top_k: int | None = Field(default=50, ge=1, le=10_000)
    top_p: float | None = Field(default=0.95, gt=0, le=1)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    device: str = Field(default="auto", pattern="^(auto|cpu|cuda|mps)$")


class ModelRegistry:
    """Resolve safe checkpoint names and cache loaded models by modification time."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple[str, str], tuple[float, GPT, BytePairTokenizer]] = {}
        self._lock = Lock()

    def list(self) -> list[dict[str, object]]:
        return [
            {
                "name": path.relative_to(self.root).as_posix(),
                "size_bytes": path.stat().st_size,
                "modified_at": path.stat().st_mtime,
            }
            for path in sorted(self.root.rglob("*.pt"))
            if path.is_file()
        ]

    def resolve(self, name: str) -> Path:
        candidate = (self.root / name).resolve()
        if self.root not in candidate.parents or candidate.suffix != ".pt":
            raise ValueError("checkpoint must be a .pt file inside the checkpoints directory")
        if not candidate.is_file():
            raise FileNotFoundError(name)
        return candidate

    def load(
        self, name: str, device_name: str
    ) -> tuple[GPT, BytePairTokenizer, torch.device]:
        path = self.resolve(name)
        device = select_device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is not available")
        key = (str(path), str(device))
        modified = path.stat().st_mtime
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached[0] == modified:
                return cached[1], cached[2], device
            model, tokenizer, _ = load_checkpoint(path, device)
            self._cache[key] = (modified, model, tokenizer)
        return model, tokenizer, device


def create_app(
    project_root: str | Path | None = None,
    experiment_store: ExperimentStore | None = None,
) -> FastAPI:
    root = Path(project_root or Path.cwd()).resolve()
    static_root = Path(__file__).parent / "static"
    registry = ModelRegistry(root / "checkpoints")
    store = experiment_store or ExperimentStore(root / "artifacts" / "experiments.db")

    app = FastAPI(
        title="TinyGPT Laboratory",
        version="2.0.0",
        description="Inspect tokenization, model scaling, and autoregressive generation.",
    )
    app.mount("/assets", StaticFiles(directory=static_root), name="assets")

    def get_registry() -> ModelRegistry:
        return registry

    def get_store() -> ExperimentStore:
        return store

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static_root / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available(),
        }

    @app.get("/api/checkpoints")
    def checkpoints(
        models: ModelRegistry = Depends(get_registry),
    ) -> dict[str, object]:
        items = models.list()
        return {"items": items, "count": len(items)}

    @app.post("/api/tokenize")
    def tokenize(
        request: TokenizeRequest,
        experiments: ExperimentStore = Depends(get_store),
    ) -> dict[str, object]:
        started = time.perf_counter()
        tokenizer = BytePairTokenizer()
        tokenizer.train(request.text, request.vocab_size, request.min_frequency)
        result = tokenizer_report(tokenizer, request.text)
        result["merge_count"] = len(tokenizer.merges)
        experiment_id = experiments.record(
            "tokenize",
            request.model_dump(),
            {key: value for key, value in result.items() if key != "preview"},
            (time.perf_counter() - started) * 1000,
        )
        result["experiment_id"] = experiment_id
        return result

    @app.post("/api/architecture")
    def architecture(
        request: ArchitectureRequest,
        experiments: ExperimentStore = Depends(get_store),
    ) -> dict[str, object]:
        started = time.perf_counter()
        values = request.model_dump()
        batch_size = values.pop("batch_size")
        report = architecture_report(GPTConfig(**values), batch_size)
        experiment_id = experiments.record(
            "architecture",
            request.model_dump(),
            report,
            (time.perf_counter() - started) * 1000,
        )
        report["experiment_id"] = experiment_id
        return report

    @app.post("/api/generate")
    def generate_text(
        request: GenerateRequest,
        models: ModelRegistry = Depends(get_registry),
        experiments: ExperimentStore = Depends(get_store),
    ) -> StreamingResponse:
        try:
            model, tokenizer, device = models.load(request.checkpoint, request.device)
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail="checkpoint not found") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        encoded = tokenizer.encode(request.prompt, add_special_tokens=True)[:-1]
        if not encoded:
            raise HTTPException(status_code=400, detail="prompt produced no tokens")
        input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
        random = torch.Generator(device=device).manual_seed(request.seed)
        initial_distribution = next_token_distribution(model, input_ids, tokenizer)

        def events():
            started = time.perf_counter()
            final_sequence = input_ids
            yield json.dumps(
                {
                    "type": "metadata",
                    "prompt_tokens": len(encoded),
                    "next_token_distribution": initial_distribution,
                    "device": str(device),
                }
            ) + "\n"
            for sequence, next_token in generate_stream(
                model,
                input_ids,
                request.max_new_tokens,
                request.temperature,
                request.top_k,
                request.top_p,
                generator=random,
            ):
                final_sequence = sequence
                token_id = int(next_token[0, 0])
                yield json.dumps(
                    {
                        "type": "token",
                        "id": token_id,
                        "piece": tokenizer.token_piece(token_id),
                        "text": tokenizer.decode(sequence[0].tolist()),
                    },
                    ensure_ascii=False,
                ) + "\n"
            result = {
                "text": tokenizer.decode(final_sequence[0].tolist()),
                "generated_tokens": final_sequence.shape[1] - len(encoded),
            }
            experiment_id = experiments.record(
                "generate",
                request.model_dump(),
                result,
                (time.perf_counter() - started) * 1000,
            )
            yield json.dumps(
                {"type": "complete", "experiment_id": experiment_id, **result},
                ensure_ascii=False,
            ) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.get("/api/experiments")
    def experiments(
        history: ExperimentStore = Depends(get_store),
        limit: int = Query(default=30, ge=1, le=200),
    ) -> dict[str, object]:
        items = history.list(limit)
        return {"items": items, "count": len(items)}

    return app


app = create_app()


def run() -> None:
    """Launch the local laboratory through the ``tinygpt-web`` command."""
    uvicorn.run("tinygpt.web:app", host="127.0.0.1", port=8000, reload=False)
