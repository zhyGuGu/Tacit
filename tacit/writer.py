"""Shared meta-learned parameters of Tacit (keys, initialization, step sizes, whitening, token weights)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from tacit.config import CompilerConfig, HostConfig


class TacitWriter(nn.Module):

    def __init__(
        self,
        host_cfg: HostConfig,
        comp_cfg: CompilerConfig,
        *,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.host_cfg = host_cfg
        self.comp_cfg = comp_cfg

        layers = host_cfg.num_layers
        d_model = host_cfg.hidden_size
        d_ff = host_cfg.intermediate_size
        rank = comp_cfg.rank
        steps = comp_cfg.inner_steps

        gen = torch.Generator().manual_seed(seed)
        bound = d_ff ** -0.5
        a0 = torch.empty((layers, rank, d_ff), dtype=torch.float32).uniform_(
            -bound, bound, generator=gen
        )
        self.register_buffer("fixed_key_a0", a0)
        self.keys_a = nn.Parameter(a0.unsqueeze(0).repeat(steps, 1, 1, 1).clone())
        self.init_content_b0 = nn.Parameter(torch.zeros((layers, d_model, rank), dtype=torch.float32))
        self.step_sizes = nn.Parameter(
            torch.full((layers, steps), comp_cfg.step_size_init, dtype=torch.float32)
        )
        self.whitening_phi = nn.Parameter(
            torch.full((layers, steps), comp_cfg.whitening_init_logit, dtype=torch.float32)
        )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 17)
            mlp = nn.Sequential(
                nn.Linear(d_model, comp_cfg.token_weight_hidden),
                nn.GELU(),
                nn.Linear(comp_cfg.token_weight_hidden, 1),
            )
            nn.init.normal_(mlp[-1].weight, std=1.0e-4)
            nn.init.zeros_(mlp[-1].bias)
        self.token_weight_mlp = mlp

    def active_key(self, step_zero_based: int) -> torch.Tensor:
        if step_zero_based == 0:
            return self.fixed_key_a0
        return self.keys_a[step_zero_based - 1]

    @property
    def read_key(self) -> torch.Tensor:
        return self.keys_a[-1]

    def predict_token_weights(self, target_hidden: torch.Tensor) -> torch.Tensor:
        logits = self.token_weight_mlp(target_hidden.float()).squeeze(-1)
        return F.softplus(logits, beta=self.comp_cfg.token_weight_softplus_beta)

    def content_bf16_bytes(self) -> int:
        return self.init_content_b0.numel() * 2

    def param_groups(
        self,
        *,
        lr_main: float,
        lr_eta: float,
        lr_phi: float,
        weight_decay: float = 0.01,
    ) -> list[dict]:
        main_params = [self.keys_a, self.init_content_b0, *self.token_weight_mlp.parameters()]
        return [
            {"name": "main", "params": main_params, "lr": lr_main, "weight_decay": weight_decay},
            {"name": "eta", "params": [self.step_sizes], "lr": lr_eta, "weight_decay": 0.0},
            {"name": "phi", "params": [self.whitening_phi], "lr": lr_phi, "weight_decay": 0.0},
        ]

    def save_pretrained(
        self,
        save_dir: str | Path,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Path:
        from safetensors.torch import save_file

        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors = {
            name: tensor.detach().to(device="cpu", dtype=dtype).contiguous()
            for name, tensor in self.state_dict().items()
        }
        weight_path = out_dir / "model.safetensors"
        save_file(tensors, str(weight_path))
        meta = {
            "format": "tacit_writer_v1",
            "dtype": str(dtype).replace("torch.", ""),
            "host": asdict(self.host_cfg),
            "compiler": asdict(self.comp_cfg),
        }
        (out_dir / "tacit_config.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        return weight_path

    def load_checkpoint(
        self,
        source: str | Path,
        *,
        device: torch.device | str | None = None,
        filename: str = "model.safetensors",
        revision: str | None = None,
    ) -> None:
        """Load local files by default. An explicit hf:// prefix selects a Hub snapshot."""
        if Path(filename).name != filename or filename in ("", ".", ".."):
            raise ValueError("filename must be a file name within the checkpoint directory")
        hub = isinstance(source, str) and source.startswith("hf://")
        if hub:
            from huggingface_hub import snapshot_download

            repo = source.removeprefix("hf://")
            if filename != "model.safetensors" or not repo:
                raise ValueError("Use hf://owner/repository with model.safetensors and tacit_config.json")
            path = Path(snapshot_download(
                repo_id=repo, revision=revision, allow_patterns=[filename, "tacit_config.json"],
            )) / filename
        else:
            if revision is not None:
                raise ValueError("revision only applies to hf:// sources")
            path = Path(source).expanduser()
            if path.is_dir():
                names = [filename]
                if filename == "model.safetensors":
                    names.extend(["tacit_writer.safetensors", "tacit_writer.pt"])
                path = next((path / n for n in names if (path / n).is_file()), path / filename)
        if not path.is_file():
            raise FileNotFoundError(f"Writer checkpoint not found: {path}")

        if path.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            config_file = path.with_name("tacit_config.json")
            meta = json.loads(config_file.read_text(encoding="utf-8"))
            if not isinstance(meta, dict) or meta.get("format") != "tacit_writer_v1":
                raise ValueError("Unsupported checkpoint configuration format")
            if meta.get("host") != asdict(self.host_cfg) or meta.get("compiler") != asdict(self.comp_cfg):
                raise ValueError("Checkpoint configuration differs from the writer configuration")
            state = load_file(str(path), device="cpu")
            if any(str(t.dtype).removeprefix("torch.") != meta.get("dtype") for t in state.values()):
                raise ValueError("Checkpoint dtype differs from tacit_config.json")
        elif path.suffix.lower() in {".pt", ".pth"}:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            state = ckpt["writer_state_dict"] if isinstance(ckpt, dict) and "writer_state_dict" in ckpt else ckpt
        else:
            raise ValueError(f"Unsupported writer checkpoint extension: {path.suffix}")

        expected = self.state_dict()
        if not isinstance(state, dict) or state.keys() != expected.keys():
            raise ValueError("Checkpoint tensor keys differ from writer keys")
        for name, tensor in state.items():
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or tensor.shape != expected[name].shape:
                raise ValueError(f"Invalid tensor in checkpoint: {name}")
            if not torch.isfinite(tensor.float()).all():
                raise ValueError(f"Non-finite tensor in checkpoint: {name}")
        self.to(device=device, dtype=torch.float32)
        self.load_state_dict(state, strict=True)

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        host_cfg: HostConfig,
        comp_cfg: CompilerConfig,
        *,
        device: torch.device | str = "cpu",
        filename: str = "model.safetensors",
        revision: str | None = None,
    ) -> "TacitWriter":
        writer = cls(host_cfg, comp_cfg)
        writer.load_checkpoint(source, filename=filename, revision=revision)
        return writer.to(device)

    @staticmethod
    def save_content_bf16(content: torch.Tensor, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(content.detach().to(dtype=torch.bfloat16, device="cpu"), out)

    @staticmethod
    def load_content_bf16(path: str | Path, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.load(Path(path), map_location=device, weights_only=True)
