#!/usr/bin/env python3
"""Single-GPU deployment latency, BF16 state size, and NVML peak memory profiler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import tempfile
import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tacit.compiler import TacitCompiler
from tacit.config import load_config
from tacit.host import AdapterState, FrozenHost
from tacit.prompts import render_query
from tacit.writer import TacitWriter


def resolve_nvml_handle(logical_index: int = 0):
    initialized = False
    try:
        import pynvml

        pynvml.nvmlInit()
        initialized = True
        raw = torch.cuda.get_device_properties(logical_index).uuid
        uuid = raw.decode("ascii") if isinstance(raw, bytes) else str(raw)
        if not uuid.startswith(("GPU-", "MIG-")):
            uuid = "GPU-" + uuid
        handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        actual = pynvml.nvmlDeviceGetUUID(handle)
        if isinstance(actual, bytes):
            actual = actual.decode("ascii")
        if actual.lower() != uuid.lower():
            raise ValueError("NVML device UUID mismatch")
        return pynvml, handle
    except Exception:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        return None, None


class _NVMLPeakMonitor:
    def __init__(self, logical_index: int = 0, interval_s: float = 0.01) -> None:
        self.pynvml, self.handle = resolve_nvml_handle(logical_index)
        self.interval_s = interval_s
        self.peak_gib: float | None = None
        self.failed = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        if self.pynvml is None or self.handle is None:
            return
        if self.failed:
            return
        try:
            info = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            if not 0 < info.used <= info.total:
                raise ValueError("Invalid memory sample")
            used = float(info.used) / (1024.0 ** 3)
        except Exception:
            self.failed = True
            self.peak_gib = None
            return
        if self.peak_gib is None or used > self.peak_gib:
            self.peak_gib = used

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "_NVMLPeakMonitor":
        self.peak_gib = None
        self._stop.clear()
        self._sample()
        if self.handle is not None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        if self.pynvml is not None:
            try:
                self.pynvml.nvmlShutdown()
            except Exception:
                pass


def make_synthetic_document(tokenizer, target_tokens: int) -> str:
    seed_sentence = (
        "The coastal archive records river levels, bridge spans, and vessel departures "
        "for regional surveys each autumn. "
    )
    if target_tokens < 2:
        raise ValueError("Synthetic documents require at least two tokens")
    unit = len(tokenizer.encode(seed_sentence, add_special_tokens=False))
    if unit < 1:
        raise ValueError("Empty seed tokenization")
    text = seed_sentence * (target_tokens // unit + 2)
    ids = tokenizer.encode(text, add_special_tokens=False)
    while len(ids) < target_tokens:
        text *= 2
        expanded = tokenizer.encode(text, add_special_tokens=False)
        if len(expanded) <= len(ids):
            raise ValueError("Tokenizer failed to reach requested document length")
        ids = expanded
    document = tokenizer.decode(ids[:target_tokens], skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
    encoded = tokenizer.encode(document, add_special_tokens=False)
    if len(encoded) != target_tokens:
        raise ValueError(f"Requested {target_tokens} tokens, got {len(encoded)} after re-tokenization")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Tacit compilation latency and peak memory.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--writer-checkpoint", type=str, default=None)
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[512, 2048, 4096, 8192, 16384, 32768, 61440],
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.repeats < 1 or min(args.lengths) < 2:
        parser.error("Supply positive repeats and document lengths of at least two tokens")
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_cost.py requires a CUDA GPU.")

    cfg = load_config(args.config)
    dtype = torch.bfloat16 if cfg.host.dtype == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(cfg.host.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(cfg.host.model_name_or_path, torch_dtype=dtype).cuda()
    writer = TacitWriter(cfg.host, cfg.compiler, seed=cfg.training.seed)
    if args.writer_checkpoint is not None:
        writer.load_checkpoint(args.writer_checkpoint)
    writer = writer.eval().cuda()
    host = FrozenHost(model, tokenizer, cfg.host)
    try:
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16, cache_enabled=False
        ):
            benchmark(args, cfg, host, writer)
    finally:
        host.close()


def benchmark(args, cfg, host, writer):
    compiler = TacitCompiler(host, writer)
    tokenizer = host.tokenizer
    logical_dev = torch.cuda.current_device()
    theoretical_mb = writer.content_bf16_bytes() / 1.0e6
    query = render_query(cfg.host.family, "What does the coastal archive record?", mode="qa_compiled")
    warm_doc = make_synthetic_document(tokenizer, 512)
    warm_adapter = compiler.compile_document(warm_doc)
    pred_fp32 = host.generate_greedy(query, max_new_tokens=32, adapter=warm_adapter)
    with tempfile.TemporaryDirectory() as tmp:
        bf16_path = Path(tmp) / "content_bf16.pt"
        TacitWriter.save_content_bf16(warm_adapter.content_b, bf16_path)
        serialized_mb = bf16_path.stat().st_size / 1.0e6
        reloaded = TacitWriter.load_content_bf16(bf16_path, device=host.device)
        pred_bf16 = host.generate_greedy(
            query,
            max_new_tokens=32,
            adapter=AdapterState(key_a=warm_adapter.key_a, content_b=reloaded),
        )
    warmup_bf16_match = pred_fp32 == pred_bf16
    del warm_adapter, reloaded
    torch.cuda.synchronize()

    rows = []
    for length in args.lengths:
        doc = make_synthetic_document(tokenizer, length)
        input_ids = compiler.tokenize_blocks(doc)
        actual = (len(input_ids) - 1) * cfg.compiler.block_stride + len(input_ids[-1])
        bos = int(cfg.host.prepend_bos and tokenizer.bos_token_id is not None)
        if actual != length + bos:
            raise ValueError("Compiler block coverage differs from the re-tokenized document")
        encode_ms_runs = []
        query_ms_runs = []
        compile_peak_alloc_gib = 0.0
        compile_nvml_peak_gib: float | None = None
        e2e_nvml_peak_gib: float | None = None

        compile_valid = e2e_valid = True
        for _ in range(args.repeats):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

            with _NVMLPeakMonitor(logical_index=logical_dev, interval_s=0.01) as e2e_mon:
                with _NVMLPeakMonitor(logical_index=logical_dev, interval_s=0.01) as comp_mon:
                    t0 = time.perf_counter()
                    adapter = compiler.compile_document(doc)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()

                compile_peak_alloc_gib = max(
                    compile_peak_alloc_gib, torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                )
                compile_valid &= comp_mon.peak_gib is not None
                if comp_mon.peak_gib is not None:
                    compile_nvml_peak_gib = (
                        comp_mon.peak_gib
                        if compile_nvml_peak_gib is None
                        else max(compile_nvml_peak_gib, comp_mon.peak_gib)
                    )

                tq0 = time.perf_counter()
                _ = host.generate_greedy(query, max_new_tokens=32, adapter=adapter)
                torch.cuda.synchronize()
                tq1 = time.perf_counter()

            del adapter
            e2e_valid &= e2e_mon.peak_gib is not None
            if e2e_mon.peak_gib is not None:
                e2e_nvml_peak_gib = (
                    e2e_mon.peak_gib
                    if e2e_nvml_peak_gib is None
                    else max(e2e_nvml_peak_gib, e2e_mon.peak_gib)
                )

            encode_ms_runs.append((t1 - t0) * 1000.0)
            query_ms_runs.append((tq1 - tq0) * 1000.0)

        rows.append(
            {
                "tokens": length,
                "compiler_tokens_including_bos": actual,
                "blocks": len(input_ids),
                "processed_tokens_with_overlap": sum(map(len, input_ids)),
                "encode_ms_median": round(median(encode_ms_runs), 1),
                "query_ms_median": round(median(query_ms_runs), 1),
                "compile_pytorch_peak_gib": round(compile_peak_alloc_gib, 2),
                "compile_nvml_peak_gib": (
                    round(compile_nvml_peak_gib, 2) if compile_valid else None
                ),
                "end_to_end_nvml_peak_gib": (
                    round(e2e_nvml_peak_gib, 2) if e2e_valid else None
                ),
                "state_bf16_payload_mb": round(theoretical_mb, 2),
                "state_bf16_file_mb": round(serialized_mb, 2),
            }
        )

    report = {
        "synthetic_untrained_writer": args.writer_checkpoint is None,
        "autocast": "bfloat16" if cfg.host.dtype == "bfloat16" else "disabled",
        "nvml": "UUID-matched device usage sampled every 10 ms. Null if unavailable or invalid.",
        "pytorch_peak": "Peak bytes allocated by PyTorch during compilation, reported in GiB.",
        "token_count": "Re-tokenized source without special tokens",
        "repeats": args.repeats,
        "warmup_512_bf16_roundtrip_greedy_match": warmup_bf16_match,
        "measurements": rows,
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
