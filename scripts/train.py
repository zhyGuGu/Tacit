#!/usr/bin/env python3
"""Offline meta-training of Tacit from scratch under forward-only inner updates (Section 3.6)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from tacit.compiler import TacitCompiler
from tacit.config import TacitConfig, load_config
from tacit.host import AdapterState, FrozenHost
from tacit.prompts import render_query
from tacit.stabilization import PerLayerRelativeGradClipper, clip_writer_gradient_groups
from tacit.writer import TacitWriter


def lr_for_step(step: int, cfg: TacitConfig, group: str) -> float:
    tr = cfg.training
    if step <= tr.phase1_steps:
        peak = {"main": tr.lr_main, "eta": tr.lr_eta, "phi": tr.lr_phi}[group]
        return peak * min(1.0, step / max(1, tr.warmup_steps))
    peak2 = {"main": tr.phase2_lr_main, "eta": tr.phase2_lr_eta, "phi": tr.phase2_lr_phi}[group]
    if step <= tr.plateau_through:
        return peak2
    tail_len = max(1, tr.total_steps - tr.plateau_through)
    progress = min(1.0, (step - tr.plateau_through) / tail_len)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    floor = tr.tail_min_lr_fraction
    return peak2 * (floor + (1.0 - floor) * cosine)


def index_records_by_role(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        role = rec.get("role")
        if role:
            by_role[str(role)].append(rec)
    return dict(by_role)


def sample_role_weighted_record(
    records: list[dict[str, Any]],
    by_role: dict[str, list[dict[str, Any]]],
    role_weights: dict[str, float],
    rng: random.Random,
    *,
    strict_roles: bool = False,
    stage_label: str = "phase",
) -> dict[str, Any]:
    required = {role: float(w) for role, w in role_weights.items() if float(w) > 0.0}
    present = {role: w for role, w in required.items() if by_role.get(role)}

    if strict_roles:
        missing = sorted(set(required) - set(present))
        if missing:
            raise ValueError(
                f"{stage_label} is missing required non-empty role(s) {missing} "
                f"(available roles: {sorted(by_role.keys())})."
            )

    if present:
        roles = sorted(present)
        weights = [present[r] for r in roles]
        chosen_role = rng.choices(roles, weights=weights, k=1)[0]
        bucket = by_role[chosen_role]
        return bucket[rng.randrange(len(bucket))]

    return records[rng.randrange(len(records))]


@torch.no_grad()
def teacher_answer_and_logprobs(
    host: FrozenHost,
    open_book_prompt: str,
    *,
    max_new_tokens: int = 256,
) -> tuple[list[int], torch.Tensor]:
    enc = host.tokenizer(open_book_prompt, return_tensors="pt", add_special_tokens=False)
    prompt_ids = enc["input_ids"].to(host.device)
    out = host.model.generate(
        input_ids=prompt_ids,
        attention_mask=torch.ones_like(prompt_ids),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=host.tokenizer.eos_token_id,
    )
    ans_ids = out[0, prompt_ids.shape[1] :].tolist()
    if not ans_ids:
        ans_ids = [host.tokenizer.eos_token_id]
    full_ids = torch.cat([prompt_ids, torch.tensor([ans_ids], device=host.device)], dim=1)
    logits = host.model(input_ids=full_ids, use_cache=False).logits
    n_ans = len(ans_ids)
    teacher_logits = logits[0, -n_ans - 1 : -1].float()
    return ans_ids, F.log_softmax(teacher_logits, dim=-1)


def kl_on_sequence(
    host: FrozenHost,
    adapter: AdapterState,
    prompt_text: str,
    target_token_ids: list[int],
    teacher_log_probs: torch.Tensor,
) -> torch.Tensor:
    prompt_ids = host.tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = torch.tensor([prompt_ids + target_token_ids], device=host.device, dtype=torch.long)
    n_tok = len(target_token_ids)
    with host.mount(adapter):
        logits = host.model(input_ids=full_ids, use_cache=False).logits
    student_log_probs = F.log_softmax(logits[0, -n_tok - 1 : -1].float(), dim=-1)
    return F.kl_div(student_log_probs, teacher_log_probs, log_target=True, reduction="batchmean")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline meta-training for Tacit.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--train-data", type=Path, required=True, help="Phase-1 unpacked JSONL.")
    parser.add_argument(
        "--phase2-data",
        type=Path,
        default=None,
        help="Optional Phase-2 continuation JSONL with natural/packed/multi/fact roles.",
    )
    parser.add_argument(
        "--protection-data",
        type=Path,
        default=None,
        help="Disjoint training protection probes JSONL (protection_train.jsonl).",
    )
    parser.add_argument(
        "--strict-role-mixture",
        action="store_true",
        help="Raise an error if any non-zero role weight (e.g. natural/packed/multi/fact) is absent.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/train"))
    parser.add_argument("--max-steps", type=int, default=None, help="Override total outer steps.")
    parser.add_argument("--grad-accum-docs", type=int, default=None, help="Docs per optimizer step.")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument(
        "--no-stabilization",
        action="store_true",
        help="Disable B1-B4 hooks, per-layer relative clipping, and 5-group clipping; use plain global clipping.",
    )
    parser.add_argument(
        "--no-block-checkpointing",
        action="store_true",
        help="Disable per-block activation checkpointing during meta-training.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg.training.seed)
    rng = random.Random(cfg.training.seed)

    phase1_records = load_jsonl(args.train_data)
    phase2_records = load_jsonl(args.phase2_data) if args.phase2_data else phase1_records
    prot_records = load_jsonl(args.protection_data) if args.protection_data else []

    p1_by_role = index_records_by_role(phase1_records)
    p2_by_role = index_records_by_role(phase2_records)

    total_steps = args.max_steps or cfg.training.total_steps
    if not phase1_records or (total_steps > cfg.training.phase1_steps and not phase2_records):
        raise ValueError("Cannot train on an empty phase")
    if args.protection_data and not prot_records:
        raise ValueError("Empty protection pool")
    if args.strict_role_mixture:
        phases = [(p1_by_role, cfg.training.phase1_role_weights)]
        if total_steps > cfg.training.phase1_steps:
            phases.append((p2_by_role, cfg.training.phase2_role_weights))
        for index, (pool, weights) in enumerate(phases, start=1):
            missing = sorted(k for k, weight in weights.items() if weight > 0 and not pool.get(k))
            if missing:
                raise ValueError(f"Phase {index} missing required roles {missing}")

    dtype = torch.bfloat16 if cfg.host.dtype == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(cfg.host.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.host.model_name_or_path,
        torch_dtype=dtype,
    ).to(args.device)

    host = FrozenHost(model, tokenizer, cfg.host)
    writer = TacitWriter(cfg.host, cfg.compiler, seed=cfg.training.seed).to(args.device)
    compiler = TacitCompiler(host, writer)

    optimizer = torch.optim.AdamW(
        writer.param_groups(
            lr_main=cfg.training.lr_main,
            lr_eta=cfg.training.lr_eta,
            lr_phi=cfg.training.lr_phi,
            weight_decay=cfg.training.weight_decay,
        ),
        betas=(0.9, 0.999),
    )

    batch_docs = args.grad_accum_docs or cfg.training.outer_batch_size
    use_stabilization = not args.no_stabilization
    use_block_ckpt = cfg.training.block_gradient_checkpointing and not args.no_block_checkpointing
    b_grad_cap = cfg.training.grad_clip_b_steps if use_stabilization else None
    rel_clipper = (
        PerLayerRelativeGradClipper(
            multiplier=cfg.training.relative_grad_clip_multiplier,
            window=cfg.training.relative_grad_clip_window,
        )
        if use_stabilization and cfg.training.relative_grad_clip_multiplier is not None
        else None
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        for step in range(1, total_steps + 1):
            for pg in optimizer.param_groups:
                pg["lr"] = lr_for_step(step, cfg, pg["name"])

            optimizer.zero_grad(set_to_none=True)
            is_phase1 = step <= cfg.training.phase1_steps
            pool = phase1_records if is_phase1 else phase2_records
            by_role = p1_by_role if is_phase1 else p2_by_role
            role_weights = (
                cfg.training.phase1_role_weights if is_phase1 else cfg.training.phase2_role_weights
            )
            stage_label = "Phase 1" if is_phase1 else "Phase 2"

            qa_loss_sum = 0.0
            prot_loss_sum = 0.0

            for _ in range(batch_docs):
                rec = sample_role_weighted_record(
                    pool,
                    by_role,
                    role_weights,
                    rng,
                    strict_roles=args.strict_role_mixture,
                    stage_label=stage_label,
                )
                blocks = compiler.tokenize_blocks(rec["body"])
                adapter = compiler.compile_for_meta_training(
                    blocks,
                    truncated_full_steps=cfg.training.truncated_full_steps,
                    checkpoint_blocks=use_block_ckpt,
                    b_step_grad_cap=b_grad_cap,
                )

                q_item = rng.choice(rec["questions"])
                open_prompt = render_query(
                    cfg.host.family,
                    q_item["q"],
                    mode="qa_open_book",
                    document=rec["body"],
                )
                closed_prompt = render_query(cfg.host.family, q_item["q"], mode="qa_compiled")
                ans_ids, teacher_lp = teacher_answer_and_logprobs(
                    host,
                    open_prompt,
                    max_new_tokens=cfg.training.max_teacher_tokens,
                )
                loss_qa = kl_on_sequence(host, adapter, closed_prompt, ans_ids, teacher_lp)
                qa_weight = cfg.training.multi_role_loss_weight if rec.get("role") == "multi" else 1.0
                total_loss = qa_weight * loss_qa

                if prot_records and cfg.training.protection_weight > 0.0:
                    prot_rec = prot_records[rng.randrange(len(prot_records))]
                    prot_q = (
                        prot_rec["q"]
                        if "q" in prot_rec
                        else rng.choice(prot_rec["questions"])["q"]
                    )
                    prot_prompt = render_query(cfg.host.family, prot_q, mode="protection")
                    p_ans_ids, base_lp = teacher_answer_and_logprobs(host, prot_prompt, max_new_tokens=64)
                    loss_prot = kl_on_sequence(host, adapter, prot_prompt, p_ans_ids, base_lp)
                    total_loss = total_loss + cfg.training.protection_weight * loss_prot
                    prot_loss_sum += float(loss_prot.detach())

                (total_loss / float(batch_docs)).backward()
                qa_loss_sum += float(loss_qa.detach())

            if rel_clipper is not None:
                rel_clipper.apply(writer)
            if use_stabilization and cfg.training.use_group_grad_clip:
                clip_writer_gradient_groups(writer, total_max_norm=cfg.training.grad_clip_norm)
            else:
                torch.nn.utils.clip_grad_norm_(writer.parameters(), max_norm=cfg.training.grad_clip_norm)
            optimizer.step()

            if step == 1 or step % 10 == 0 or step == total_steps:
                mean_qa = qa_loss_sum / batch_docs
                mean_prot = prot_loss_sum / batch_docs if prot_records else 0.0
                print(
                    f"[step {step:05d}/{total_steps:05d}] "
                    f"qa_kl={mean_qa:.4f} prot_kl={mean_prot:.4f} "
                    f"lr_main={optimizer.param_groups[0]['lr']:.2e}"
                )

            if step % args.save_every == 0 or step == total_steps:
                ckpt_path = args.output_dir / f"tacit_writer_step_{step:05d}.pt"
                payload = {
                    "step": step,
                    "writer_state_dict": writer.state_dict(),
                    "step_sizes_folded": writer.step_sizes_folded,
                    "optimizer_state_dict": optimizer.state_dict(),
                }
                if rel_clipper is not None:
                    payload["relative_clip_history"] = rel_clipper.state_dict()
                torch.save(payload, ckpt_path)
    finally:
        host.close()


if __name__ == "__main__":
    main()
