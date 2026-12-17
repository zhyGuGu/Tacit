"""Typed configuration dataclasses and YAML loader for Tacit."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional
import yaml


def _default_phase1_roles() -> dict[str, float]:
    return {"fact": 0.75, "multi": 0.25}


def _default_phase2_roles() -> dict[str, float]:
    return {"natural": 0.50, "packed": 0.20, "multi": 0.15, "fact": 0.15}


@dataclass(frozen=True)
class HostConfig:
    model_name_or_path: str
    family: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    logit_soft_cap: Optional[float] = None
    has_post_ffn_norm: bool = False
    rmsnorm_unit_offset: bool = False
    prepend_bos: bool = True
    dtype: str = "bfloat16"


@dataclass(frozen=True)
class CompilerConfig:
    rank: int = 128
    inner_steps: int = 4
    block_size: int = 1024
    block_stride: int = 1023
    logit_window_size: int = 256
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_weight_decay: float = 0.01
    adam_rel_eps: float = 0.01
    whitening_gamma_max: float = 6.0
    whitening_trace_eps: float = 1.0e-6
    whitening_init_logit: float = -7.295
    step_size_init: float = 5.0e-5
    step_size_cap: Optional[float] = None
    token_weight_hidden: int = 128
    token_weight_softplus_beta: float = 3.0
    multidoc_rms_alpha: float = 0.80


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    outer_batch_size: int = 64
    phase1_steps: int = 4000
    phase2_steps: int = 2000
    total_steps: int = 6000
    warmup_steps: int = 100
    plateau_through: int = 5500
    tail_min_lr_fraction: float = 0.1
    lr_main: float = 8.0e-6
    lr_eta: float = 4.0e-5
    lr_phi: float = 1.5e-2
    phase2_lr_main: float = 6.0e-6
    phase2_lr_eta: float = 3.0e-5
    phase2_lr_phi: float = 1.0e-2
    weight_decay: float = 0.01
    protection_weight: float = 0.03
    multi_role_loss_weight: float = 1.0
    truncated_full_steps: int = 2
    max_teacher_tokens: int = 256
    pack_min_blocks: int = 4
    pack_max_blocks: int = 8
    grad_clip_norm: float = 1.0
    grad_clip_b_steps: Optional[float] = 1.0
    relative_grad_clip_multiplier: Optional[float] = 10.0
    relative_grad_clip_window: int = 200
    use_group_grad_clip: bool = True
    block_gradient_checkpointing: bool = True
    phase1_role_weights: dict[str, float] = field(default_factory=_default_phase1_roles)
    phase2_role_weights: dict[str, float] = field(default_factory=_default_phase2_roles)


@dataclass(frozen=True)
class TacitConfig:
    host: HostConfig
    compiler: CompilerConfig = field(default_factory=CompilerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def load_config(path: str | Path) -> TacitConfig:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    raw = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    return TacitConfig(
        host=HostConfig(**raw["host"]),
        compiler=CompilerConfig(**raw.get("compiler", {})),
        training=TrainingConfig(**raw.get("training", {})),
    )
