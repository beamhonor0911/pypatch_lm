"""Typed configuration dataclasses and JSON serialization helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelSpec:
    """Hyperparameters for the decoder-only Transformer."""

    vocab_size: int = 768
    embed_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    mlp_dim: int = 128
    context_length: int = 160
    dropout: float = 0.1
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        if self.context_length < 8:
            raise ValueError("context_length must be at least 8.")


@dataclass
class TrainerSpec:
    """Hyperparameters controlling optimization, logging, and checkpoints."""

    seed: int = 42
    batch_size: int = 4
    epochs: int = 8
    learning_rate: float = 8e-4
    min_learning_rate: float = 8e-5
    weight_decay: float = 0.01
    warmup_steps: int = 10
    grad_clip_norm: float = 1.0
    device: str = "cpu"
    checkpoint_dir: str = "checkpoints"
    artifacts_dir: str = "artifacts"


@dataclass
class RepairSpec:
    """Inference and iterative execution-guided repair settings."""

    max_new_tokens: int = 96
    temperature: float = 0.7
    top_k: int = 20
    max_iterations: int = 3
    timeout_seconds: float = 3.0


@dataclass
class ProjectConfig:
    """Top-level configuration container for pypatch_lm."""

    model: ModelSpec = field(default_factory=ModelSpec)
    trainer: TrainerSpec = field(default_factory=TrainerSpec)
    repair: RepairSpec = field(default_factory=RepairSpec)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProjectConfig":
        """Build a ProjectConfig from a nested dictionary."""
        return cls(
            model=ModelSpec(**raw.get("model", {})),
            trainer=TrainerSpec(**raw.get("trainer", {})),
            repair=RepairSpec(**raw.get("repair", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ProjectConfig":
        """Load configuration from a JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        """Write configuration to disk as formatted JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
