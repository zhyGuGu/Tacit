"""Frozen Hugging Face host wrapper with asymmetric LoRA down-projection injection."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional
import torch
from torch import nn
import torch.nn.functional as F

from tacit.config import HostConfig


@dataclass
class AdapterState:

    key_a: torch.Tensor
    content_b: torch.Tensor
    prior_key_a: Optional[torch.Tensor] = None
    prior_delta_b: Optional[torch.Tensor] = None


def chunk_document_ids(
    token_ids: list[int],
    *,
    bos_token_id: Optional[int],
    prepend_bos: bool,
    block_size: int = 1024,
    block_stride: int = 1023,
) -> list[list[int]]:
    if not token_ids:
        raise ValueError("Document token_ids must be non-empty.")
    ids = ([bos_token_id] if (prepend_bos and bos_token_id is not None) else []) + list(token_ids)
    if len(ids) < 2:
        raise ValueError("Document must have at least 2 tokens after optional BOS.")
    blocks: list[list[int]] = []
    for start in range(0, len(ids) - 1, block_stride):
        block = ids[start : start + block_size]
        if len(block) > 1:
            blocks.append(block)
    return blocks


class FrozenHost:

    def __init__(self, model: nn.Module, tokenizer, cfg: HostConfig) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self._adapter: Optional[AdapterState] = None
        self._capture: Optional[dict[str, object]] = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._install_hooks()

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def layers(self) -> nn.ModuleList:
        return self.model.model.layers

    @property
    def final_norm(self) -> nn.Module:
        return self.model.model.norm

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.model.get_output_embeddings().weight.detach()

    @property
    def rms_eps(self) -> float:
        return float(getattr(self.model.config, "rms_norm_eps", 1.0e-6))

    def post_ffn_norm(self, layer_idx: int) -> Optional[nn.Module]:
        if not self.cfg.has_post_ffn_norm:
            return None
        return getattr(self.layers[layer_idx], "post_feedforward_layernorm", None)

    def _install_hooks(self) -> None:
        for idx, layer in enumerate(self.layers):
            down_proj = layer.mlp.down_proj

            def make_down_hook(layer_i: int):
                def _hook(_module, args, output):
                    z = args[0]
                    out = output
                    if self._adapter is not None:
                        a = self._adapter.key_a[layer_i]
                        b = self._adapter.content_b[layer_i]
                        base = out.float()
                        qwen_write = self._capture is not None and self.cfg.family == "qwen3"
                        dtype = torch.bfloat16 if qwen_write and out.dtype == torch.bfloat16 else torch.float32
                        addr = F.linear(z.to(dtype), a.to(dtype))
                        base = base + F.linear(addr, b.to(dtype))
                        if self._adapter.prior_delta_b is not None and self._adapter.prior_key_a is not None:
                            p_addr = F.linear(z.to(dtype), self._adapter.prior_key_a[layer_i].to(dtype))
                            base = base + F.linear(p_addr, self._adapter.prior_delta_b[layer_i].to(dtype))
                        out = base.to(out.dtype)
                        if self._capture is not None:
                            self._capture["addresses"][layer_i] = addr
                    elif self._capture is not None:
                        self._capture["addresses"][layer_i] = None

                    if self._capture is not None and self.cfg.has_post_ffn_norm:
                        self._capture["post_ffn_in"][layer_i] = out
                    return out

                return _hook

            self._handles.append(down_proj.register_forward_hook(make_down_hook(idx)))

        def _final_norm_pre_hook(_module, args):
            if self._capture is not None:
                self._capture["final_norm_in"] = args[0]

        self._handles.append(self.final_norm.register_forward_pre_hook(_final_norm_pre_hook))

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @contextmanager
    def mount(self, adapter: Optional[AdapterState]) -> Iterator[None]:
        prev = self._adapter
        self._adapter = adapter
        try:
            yield
        finally:
            self._adapter = prev

    @contextmanager
    def capture(self) -> Iterator[dict[str, object]]:
        buf: dict[str, object] = {
            "addresses": [None] * self.cfg.num_layers,
            "post_ffn_in": [None] * self.cfg.num_layers,
            "final_norm_in": None,
        }
        prev = self._capture
        self._capture = buf
        try:
            yield buf
        finally:
            self._capture = prev

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        attn_mask = torch.ones_like(input_ids)
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand_as(input_ids)
        out = self.model.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=False,
            return_dict=True,
        )
        return out.last_hidden_state

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        adapter: Optional[AdapterState] = None,
    ) -> str:
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.device)
        with self.mount(adapter):
            out_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out_ids[0, input_ids.shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
