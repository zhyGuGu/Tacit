"""Forward-only streaming document compiler (Algorithm 1, Equations 3-8)."""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from tacit.adam import closed_form_adam_step
from tacit.config import CompilerConfig
from tacit.host import AdapterState, FrozenHost, chunk_document_ids
from tacit.rmsnorm import rmsnorm_vjp, softcap_error_factor
from tacit.whitening import damped_whiten
from tacit.writer import TacitWriter


def _register_per_layer_grad_cap(tensor: torch.Tensor, cap: Optional[float]) -> None:
    if cap is None or cap <= 0.0 or not tensor.requires_grad:
        return
    limit = float(cap)

    def _cap_hook(grad: torch.Tensor) -> torch.Tensor:
        norms = torch.linalg.vector_norm(grad.detach().float(), dim=(-2, -1), keepdim=True)
        scale = (limit / norms.clamp_min(limit)).to(grad.dtype)
        return grad * scale

    tensor.register_hook(_cap_hook)


class TacitCompiler:

    def __init__(self, host: FrozenHost, writer: TacitWriter) -> None:
        self.host = host
        self.writer = writer
        self.cfg: CompilerConfig = writer.comp_cfg

    def _block_pass_statistics(
        self,
        block_ids: list[int],
        key_a: torch.Tensor,
        content_b: torch.Tensor,
        total_targets: int,
        *,
        prior_key_a: Optional[torch.Tensor] = None,
        prior_delta_b: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.host.device
        layers = self.host.cfg.num_layers
        head_weight = self.host.lm_head_weight
        final_norm_weight = self.host.final_norm.weight.detach()
        eps = self.host.rms_eps
        unit_offset = self.host.cfg.rmsnorm_unit_offset
        cap = self.host.cfg.logit_soft_cap
        win = self.cfg.logit_window_size

        adapter = AdapterState(
            key_a=key_a,
            content_b=content_b,
            prior_key_a=prior_key_a,
            prior_delta_b=prior_delta_b,
        )

        with self.host.mount(adapter):
            ids = torch.tensor([block_ids], device=device, dtype=torch.long)
            n_pred = ids.shape[1] - 1
            with self.host.capture() as cap_buf:
                hidden_norm = self.host.forward_hidden(ids)
                final_in = cap_buf["final_norm_in"]
                addresses = cap_buf["addresses"]
                post_ffn_in = cap_buf["post_ffn_in"]

            token_w = self.writer.predict_token_weights(hidden_norm[0, 1:])

            top_errors = []
            for start in range(0, n_pred, win):
                end = min(start + win, n_pred)
                h_slice = hidden_norm[0, start:end]
                targets = ids[0, start + 1 : end + 1]
                raw_logits = F.linear(h_slice.to(head_weight.dtype), head_weight)
                logits, cap_deriv = softcap_error_factor(raw_logits, cap)
                probs = F.softmax(logits.float(), dim=-1)
                probs = probs.scatter_add(
                    -1,
                    targets.unsqueeze(-1),
                    torch.full((end - start, 1), -1.0, device=device, dtype=torch.float32),
                )
                if cap_deriv is not None:
                    probs = probs * cap_deriv
                w_slice = token_w[start:end].unsqueeze(-1)
                scaled_err = (probs * w_slice).to(head_weight.dtype)
                back_proj = (scaled_err @ head_weight).float() / float(total_targets)
                eps_slice = rmsnorm_vjp(
                    final_in[0, start:end],
                    back_proj,
                    final_norm_weight,
                    eps,
                    unit_offset=unit_offset,
                )
                top_errors.append(eps_slice)

            top_error_weighted = torch.cat(top_errors, dim=0)

            block_pg = []
            block_gram = []
            for layer_i in range(layers):
                addr = addresses[layer_i][0, :n_pred].float()
                post_norm = self.host.post_ffn_norm(layer_i)
                if post_norm is not None:
                    g_hat_weighted = rmsnorm_vjp(
                        post_ffn_in[layer_i][0, :n_pred],
                        top_error_weighted,
                        post_norm.weight.detach(),
                        eps,
                        unit_offset=unit_offset,
                    )
                else:
                    g_hat_weighted = top_error_weighted

                block_pg.append(g_hat_weighted.transpose(0, 1) @ addr)
                block_gram.append(addr.transpose(0, 1) @ (addr * token_w.unsqueeze(-1)))

            return torch.stack(block_pg, dim=0), torch.stack(block_gram, dim=0)

    def _accumulate_pass_statistics(
        self,
        blocks: list[list[int]],
        key_a: torch.Tensor,
        content_b: torch.Tensor,
        *,
        prior_key_a: Optional[torch.Tensor] = None,
        prior_delta_b: Optional[torch.Tensor] = None,
        checkpoint_blocks: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.host.device
        layers = self.host.cfg.num_layers
        d_model = self.host.cfg.hidden_size
        rank = self.cfg.rank
        total_targets = sum(len(b) - 1 for b in blocks)

        pg = torch.zeros((layers, d_model, rank), device=device, dtype=torch.float32)
        gram = torch.zeros((layers, rank, rank), device=device, dtype=torch.float32)

        use_ckpt = checkpoint_blocks and torch.is_grad_enabled()
        tw_params = tuple(self.writer.token_weight_mlp.parameters()) if use_ckpt else ()

        for block_ids in blocks:
            if use_ckpt:
                def _run_block(
                    ka: torch.Tensor,
                    cb: torch.Tensor,
                    *_tw: torch.Tensor,
                    _ids: list[int] = block_ids,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return self._block_pass_statistics(
                        _ids,
                        ka,
                        cb,
                        total_targets,
                        prior_key_a=prior_key_a,
                        prior_delta_b=prior_delta_b,
                    )

                b_pg, b_gram = _grad_checkpoint(
                    _run_block,
                    key_a,
                    content_b,
                    *tw_params,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                b_pg, b_gram = self._block_pass_statistics(
                    block_ids,
                    key_a,
                    content_b,
                    total_targets,
                    prior_key_a=prior_key_a,
                    prior_delta_b=prior_delta_b,
                )
            pg = pg + b_pg
            gram = gram + b_gram

        return pg, gram

    def tokenize_blocks(self, text: str) -> list[list[int]]:
        raw_ids = self.host.tokenizer.encode(text, add_special_tokens=False)
        return chunk_document_ids(
            raw_ids,
            bos_token_id=self.host.tokenizer.bos_token_id,
            prepend_bos=self.host.cfg.prepend_bos,
            block_size=self.cfg.block_size,
            block_stride=self.cfg.block_stride,
        )

    @torch.no_grad()
    def compile_document(
        self,
        text: str,
        *,
        prior_delta_b: Optional[torch.Tensor] = None,
    ) -> AdapterState:
        blocks = self.tokenize_blocks(text)
        content = self.writer.init_content_b0.detach().clone()
        m = torch.zeros_like(content)
        v = torch.zeros_like(content)
        prior_key = self.writer.read_key.detach() if prior_delta_b is not None else None
        eff_step_sizes = self.writer.effective_step_sizes().detach()

        for step_idx in range(self.cfg.inner_steps):
            key_a = self.writer.active_key(step_idx).detach()
            pg, gram = self._accumulate_pass_statistics(
                blocks,
                key_a,
                content,
                prior_key_a=prior_key,
                prior_delta_b=prior_delta_b,
                checkpoint_blocks=False,
            )
            g_w = damped_whiten(
                pg,
                gram,
                self.writer.whitening_phi[:, step_idx].detach(),
                gamma_max=self.cfg.whitening_gamma_max,
                trace_eps=self.cfg.whitening_trace_eps,
            )
            content, m, v = closed_form_adam_step(
                content,
                m,
                v,
                g_w,
                eff_step_sizes[:, step_idx],
                step_index=step_idx + 1,
                beta1=self.cfg.adam_beta1,
                beta2=self.cfg.adam_beta2,
                weight_decay=self.cfg.adam_weight_decay,
                rel_eps=self.cfg.adam_rel_eps,
            )

        return AdapterState(key_a=self.writer.read_key.detach(), content_b=content)

    def compile_for_meta_training(
        self,
        blocks: list[list[int]],
        *,
        truncated_full_steps: int = 2,
        checkpoint_blocks: bool = True,
        b_step_grad_cap: Optional[float] = None,
    ) -> AdapterState:
        steps = self.cfg.inner_steps
        content = self.writer.init_content_b0
        m = torch.zeros_like(content)
        v = torch.zeros_like(content)
        eff_step_sizes = self.writer.effective_step_sizes()

        for step_idx in range(steps):
            is_full = step_idx >= (steps - truncated_full_steps)
            is_adjacent = step_idx == (steps - truncated_full_steps - 1)
            key_a = self.writer.active_key(step_idx)
            phi_k = self.writer.whitening_phi[:, step_idx]
            eta_k = eff_step_sizes[:, step_idx]

            if is_full:
                pg, gram = self._accumulate_pass_statistics(
                    blocks,
                    key_a,
                    content,
                    checkpoint_blocks=checkpoint_blocks,
                )
                g_w = damped_whiten(
                    pg,
                    gram,
                    phi_k,
                    gamma_max=self.cfg.whitening_gamma_max,
                    trace_eps=self.cfg.whitening_trace_eps,
                )
                content, m, v = closed_form_adam_step(
                    content,
                    m,
                    v,
                    g_w,
                    eta_k,
                    step_index=step_idx + 1,
                    beta1=self.cfg.adam_beta1,
                    beta2=self.cfg.adam_beta2,
                    weight_decay=self.cfg.adam_weight_decay,
                    rel_eps=self.cfg.adam_rel_eps,
                )
            elif is_adjacent:
                pg, gram = self._accumulate_pass_statistics(
                    blocks,
                    key_a,
                    content.detach(),
                    checkpoint_blocks=checkpoint_blocks,
                )
                g_w_main = damped_whiten(
                    pg.detach(),
                    gram.detach(),
                    phi_k,
                    gamma_max=self.cfg.whitening_gamma_max,
                    trace_eps=self.cfg.whitening_trace_eps,
                )
                g_w_adj = damped_whiten(
                    pg,
                    gram,
                    phi_k.detach(),
                    gamma_max=self.cfg.whitening_gamma_max,
                    trace_eps=self.cfg.whitening_trace_eps,
                )
                content_adj, _, _ = closed_form_adam_step(
                    content.detach(),
                    m.detach(),
                    v.detach(),
                    g_w_adj,
                    eta_k.detach(),
                    step_index=step_idx + 1,
                    beta1=self.cfg.adam_beta1,
                    beta2=self.cfg.adam_beta2,
                    weight_decay=self.cfg.adam_weight_decay,
                    rel_eps=self.cfg.adam_rel_eps,
                )
                content, m, v = closed_form_adam_step(
                    content,
                    m,
                    v,
                    g_w_main,
                    eta_k,
                    step_index=step_idx + 1,
                    beta1=self.cfg.adam_beta1,
                    beta2=self.cfg.adam_beta2,
                    weight_decay=self.cfg.adam_weight_decay,
                    rel_eps=self.cfg.adam_rel_eps,
                )
                content = content + (content_adj - content_adj.detach())
            else:
                with torch.no_grad():
                    pg, gram = self._accumulate_pass_statistics(
                        blocks,
                        key_a,
                        content,
                        checkpoint_blocks=False,
                    )
                g_w = damped_whiten(
                    pg,
                    gram,
                    phi_k,
                    gamma_max=self.cfg.whitening_gamma_max,
                    trace_eps=self.cfg.whitening_trace_eps,
                )
                content, m, v = closed_form_adam_step(
                    content,
                    m,
                    v,
                    g_w,
                    eta_k,
                    step_index=step_idx + 1,
                    beta1=self.cfg.adam_beta1,
                    beta2=self.cfg.adam_beta2,
                    weight_decay=self.cfg.adam_weight_decay,
                    rel_eps=self.cfg.adam_rel_eps,
                )

            _register_per_layer_grad_cap(content, b_step_grad_cap)

        return AdapterState(key_a=self.writer.read_key, content_b=content)
