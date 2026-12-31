<p align="center">
  <img src="assets/banner.jpg" width="100%" alt="Tacit: Forward-Only Document Internalization">
</p>

<div align="center">

<h1>Tacit: Learning to Learn from a Poor Gradient<br>for Forward-Only Document Internalization</h1>

<p align="center">
  <img src="assets/logo_rednote.png" height="20" align="absmiddle" alt="RedNote">&nbsp;<strong>Xiaohongshu</strong>
  &nbsp;&nbsp;&middot;&nbsp;&nbsp;
  <img src="assets/logo_gt.png" height="18" align="absmiddle" alt="Georgia Tech">&nbsp;<strong>Georgia Institute of Technology</strong>
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.23880"><img src="https://img.shields.io/badge/arXiv-2612.23880-B31B1B?style=flat-square&logo=arxiv&logoColor=white" height="20" alt="arXiv:2612.23880"></a>
  <a href="https://arxiv.org/pdf/2612.23880"><img src="https://img.shields.io/badge/Paper-PDF-C81E2B?style=flat-square&logo=adobeacrobatreader&logoColor=white" height="20" alt="Paper PDF"></a>
  <a href="#model-zoo"><img src="https://img.shields.io/badge/Weights-Hugging%20Face-C9A96E?style=flat-square&logo=huggingface&logoColor=18181B" height="20" alt="Model Zoo"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-18181B?style=flat-square&logo=python&logoColor=white" height="20" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.3%2B-18181B?style=flat-square&logo=pytorch&logoColor=EE4C2C" height="20" alt="PyTorch">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-374151?style=flat-square" height="20" alt="License"></a>
</p>

<p align="center">
  <em>Zhiyuan Gu<sup>1,&dagger;</sup>, Xinxin Hu<sup>1,&dagger;</sup>, Zehan Chen<sup>1</sup>, Maofei Que<sup>1</sup>, Weiyu Ning<sup>1</sup>, Zicun Wang<sup>1</sup>,<br>
  Zherui Deng<sup>1</sup>, Cen Luo<sup>1</sup>, Yao Hu<sup>1</sup>, Xiaolong Jiang<sup>1,&ast;</sup>, Pan Li<sup>2,&ast;</sup></em><br>
  <sup>1</sup>Xiaohongshu &nbsp;&middot;&nbsp; <sup>2</sup>Georgia Institute of Technology &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&ast;</sup>Corresponding authors
</p>

</div>

---

**Tacit** compiles arbitrary-length documents into **fixed-rank, fixed-memory LoRA weights** using **forward-only iterative passes**—eliminating test-time backpropagation, KV-cache retention, and growing chunk adapters.

<p align="center">
  <img src="assets/tacit.gif" width="100%" alt="Tacit compiles a ferry timetable into LoRA weights in four forward passes, then answers two questions without the document.">
</p>

<table>
  <tr>
    <td width="25%" valign="top">
      <strong>Constant Memory to 60K+</strong><br>
      Streams 1,024-token blocks into fixed-size buffers: <strong>7.8 GiB</strong> on Gemma-2-2B and <strong>21.8 GiB</strong> on Qwen3-8B at 60K tokens (vs. 75.5 GiB for SHINE and OOM at 4K for standard backprop).
    </td>
    <td width="25%" valign="top">
      <strong>Compact Fixed-Rank State</strong><br>
      Stores only per-document content matrix <code>B</code> in BF16: <strong>15.3 MB</strong> (2B) and <strong>75.5 MB</strong> (8B, r=256), independent of document length.
    </td>
    <td width="25%" valign="top">
      <strong>7.5% Training Documents</strong><br>
      Meta-trained from scratch under the deployment pseudo-gradient, beating D2L and SHINE in document binding across all four panels on Gemma-2-2B (and achieving higher mean binding than both SHINE checkpoints on Qwen3-8B), while succeeding where same-data D2L collapses.
    </td>
    <td width="25%" valign="top">
      <strong>Multi-Document Writing</strong><br>
      RMS-damped sequential updates write up to <strong>N=16</strong> documents into a single fixed-rank adapter with zero retraining and flat host protection.
    </td>
  </tr>
</table>

---

## Method Overview

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Tacit Forward-Only Iterative Compilation Architecture">
</p>

At deployment, Tacit runs $K=4$ forward-only passes over a document without autograd:

1. **Residual-Stream Pseudo-Gradient**: Projects the per-token next-token prediction error once through the frozen LM head and final RMSNorm Jacobian, then sends it directly down the residual stream to every layer's FFN LoRA adapter.
2. **Damped Key-Space Whitening**: Solves $G_{\mathrm{w}} = (1+\gamma)\,\hat{G}(I + \gamma\widetilde{C})^{-1}$ with meta-learned whitening strength $\gamma_{\ell,k} = 6\,\sigma(\phi_{\ell,k})$ to precondition correlated key addresses (reducing Gram condition number by $38.3\times$).
3. **Closed-Form Adam & Shared Keys**: Updates only the per-document value matrix $B_\ell$ using meta-learned signed layerwise-stepwise learning rates $\eta_{\ell,k}$ while switching across meta-learned shared keys $A^{(0:K)}$.
4. **Meta-Training under the Deployment Signal**: Although the pseudo-gradient is nearly orthogonal to the exact gradient in early layers (dropping an exact-gradient learner from 60.0 to 45.8 F1), meta-training directly under the same signal recovers 9.4 F1 points at the same 2K budget.

---

## Model Zoo

All checkpoints store only the compact shared meta-learned `TacitWriter` parameters in pure `safetensors` format (base host weights remain untouched official releases).

| Checkpoint | Base Host | Rank | Writer Size (BF16) | Doc State | 60K Peak Mem | Avg F1 / Binding | Weights |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tacit-Gemma2-2B-r128** | `google/gemma-2-2b-it` | 128 | 322.6 MB | 15.3 MB | 7.8 GiB | **46.10 / 33.33** | [🤗 `zhyGuGu/Tacit-Gemma2-2B-r128`](https://huggingface.co/zhyGuGu/Tacit-Gemma2-2B-r128) |
| **Tacit-Qwen3-8B-r256** | `Qwen/Qwen3-8B` | 256 | 1.21 GB | 75.5 MB | 21.8 GiB | **44.87 / 31.08** | [🤗 `zhyGuGu/Tacit-Qwen3-8B-r256`](https://huggingface.co/zhyGuGu/Tacit-Qwen3-8B-r256) |
| **Tacit-Qwen3-8B-r128** | `Qwen/Qwen3-8B` | 128 | 605.0 MB | 37.8 MB | 19.7 GiB | 42.43 / 27.78 | [🤗 `zhyGuGu/Tacit-Qwen3-8B-r128`](https://huggingface.co/zhyGuGu/Tacit-Qwen3-8B-r128) |

---

## Quickstart

### Installation

```bash
# Run at the root of this checkout.
pip install -e .
```

Optional NVML support for full-device memory profiling:

```bash
pip install -e ".[nvml]"
```

### Forward-Only Document Compilation & QA

Obtain access to the base model and load the matching released `TacitWriter` checkpoint directly from Hugging Face via `hf://owner/repository` (optionally pinning `revision`), or pass a local directory containing `model.safetensors` and `config.json`. The loader also accepts legacy checkpoints with only `tacit_config.json` for metadata. Missing local paths fail locally.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from tacit import load_config, render_query
from tacit.host import FrozenHost
from tacit.compiler import TacitCompiler
from tacit.writer import TacitWriter

cfg = load_config("configs/gemma2_2b_r128.yaml")
tokenizer = AutoTokenizer.from_pretrained(cfg.host.model_name_or_path)
model = AutoModelForCausalLM.from_pretrained(
    cfg.host.model_name_or_path, torch_dtype=torch.bfloat16
).cuda()

host = FrozenHost(model, tokenizer, cfg.host)
writer = TacitWriter.from_pretrained(
    "hf://zhyGuGu/Tacit-Gemma2-2B-r128", cfg.host, cfg.compiler, device="cuda"
)
compiler = TacitCompiler(host, writer)

# Compile arbitrary-length document with zero backpropagation
with open("data/toy_documents.jsonl", encoding="utf-8") as stream:
    document = json.loads(next(stream))["body"]
adapter = compiler.compile_document(document)

# Answer questions without retaining the document or KV cache
prompt = render_query(cfg.host.family, "When was the Lumen Bridge completed?", mode="qa_compiled")
answer = host.generate_greedy(prompt, max_new_tokens=64, adapter=adapter)
print(answer)
host.close()
```

---

## Main Results

### Gemma-2-2B & External Adapter Comparison

| Method | Host | Fixed State | Iterative | In-Dom. Val (F1 / Bind) | In-Dom. Test (F1 / Bind) | LongBench (F1 / Bind) | Cross-Dom. (F1 / Bind) | Average (F1 / Bind) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base | 2B | — | — | 28.41 / 0.00 | 25.73 / 0.00 | 14.43 / 0.00 | 6.82 / 0.00 | 18.85 / 0.00 |
| 8K ICL *(upper bound)* | 2B | &times; | — | 78.53 / 55.70 | 76.24 / 55.34 | 34.97 / 20.33 | 67.17 / 57.96 | 64.23 / 47.33 |
| D2L | 2B | &times; | &times; | 54.24 / 41.61 | 48.10 / 37.45 | 17.30 / 6.09 | 41.93 / 32.78 | 40.39 / 29.48 |
| SHINE-1QA | 8B | &check; | &times; | 58.89 / 36.74 | **56.34** / 38.57 | 23.80 / 11.44 | 38.45 / 28.80 | 44.37 / 28.89 |
| SHINE-MQA | 8B | &check; | &times; | 56.28 / 39.73 | 51.43 / 37.92 | 19.94 / 7.75 | 35.91 / 27.84 | 40.89 / 28.31 |
| D2L-Matched *(181K docs)* | 2B | &times; | &times; | 31.22 / 4.02 | 25.85 / 2.56 | 13.67 / 0.59 | 11.05 / 0.28 | 20.45 / 1.86 |
| **Tacit-Matched** *(181K docs)* | 2B | &check; | &check; | 58.24 / 41.35 | 55.49 / **42.52** | **27.01** / 13.86 | 41.32 / 31.82 | 45.51 / 32.39 |
| **Tacit** | 2B | &check; | &check; | **58.97 / 42.71** | 55.66 / 42.50 | 26.39 / **13.96** | **43.37 / 34.14** | **46.10 / 33.33** |

<p align="center">
  <img src="assets/long_ood.png" width="68%" alt="Zero-shot LongBench and Cross-Domain Performance">
</p>

### Host-Matched Transfer on Qwen3-8B

| Method (Qwen3-8B) | Doc State | In-Dom. Val (F1 / Bind) | In-Dom. Test (F1 / Bind) | LongBench (F1 / Bind) | Cross-Dom. (F1 / Bind) | Average (F1 / Bind) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base | — | 30.50 / 0.00 | 27.03 / 0.00 | 16.86 / 0.00 | 9.61 / 0.00 | 21.00 / 0.00 |
| SHINE-1QA | 87.3 MB | **58.89** / 36.74 | **56.34** / 38.57 | 23.80 / **11.44** | 38.45 / 28.80 | 44.37 / 28.89 |
| SHINE-MQA | 87.3 MB | 56.28 / **39.73** | 51.43 / 37.92 | 19.94 / 7.75 | 35.91 / 27.84 | 40.89 / 28.31 |
| **Tacit (r=128)** | **37.8 MB** | 53.60 / 35.15 | 51.01 / 35.44 | 24.31 / 8.93 | 40.82 / 31.61 | 42.43 / 27.78 |
| **Tacit (r=256)** | 75.5 MB | 56.15 / 37.92 | 53.83 / **40.51** | **24.45** / 9.72 | **45.07 / 36.17** | **44.87 / 31.08** |

### Single-GPU Deployment Efficiency up to 60K Tokens

| Method | Host | Doc State (BF16) | 4K (ms / GiB) | 8K (ms / GiB) | 60K (ms / GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| D2L | 2B | 4.8–38.3 MB | 233 / 18.3 | 406 / 18.3 | 4,624 / 39.1 |
| Exact-Grad ($K=4$) | 2B | 15.3 MB | OOM | OOM | OOM |
| Exact-Grad (chunk + ckpt) | 2B | 15.3 MB | 3,320 / 10.0 | 5,848 / 10.0 | 39,881 / 10.5 |
| **Tacit ($K=4$)** | 2B | **15.3 MB** | 1,313 / **7.8** | 2,458 / **7.8** | 17,411 / **7.8** |
| SHINE-1QA | 8B | 87.3 MB | 309 / 39.5 | 520 / 42.6 | 6,359 / 75.5 |
| **Tacit ($r=128$)** | 8B | **37.8 MB** | 1,895 / **19.7** | 3,330 / **19.7** | 22,991 / **19.7** |
| **Tacit ($r=256$)** | 8B | 75.5 MB | 1,769 / 21.7 | 3,400 / 21.8 | 23,752 / 21.8 |

---

## Reproducing Data Preparation, Training, and Evaluation

<details>
<summary><strong>1. Offline Verification &amp; Public Data Preparation</strong></summary>

This builds the [three-source reference recipe](data/README.md). Use a fresh output directory. The `all` option prepares all panels and both training and protection pools. Skip to step 3 for existing data. CUAD downloads from the Hub by default. For a local JSON or ZIP, pass `--cuad-json` to the preparation script.

```bash
python -m unittest discover -s tests -v

python scripts/prepare_data.py \
  --panels all \
  --output-dir data/prepared

python scripts/build_packed_data.py \
  --input data/prepared/train_unpacked.jsonl \
  --output data/prepared/train_packed.jsonl \
  --tokenizer google/gemma-2-2b-it \
  --min-blocks 4 --max-blocks 8 --pack-fraction 0.20

python scripts/build_counterfactual.py \
  --input data/prepared/cross_domain.jsonl data/prepared/in_domain_val.jsonl \
  --output data/prepared/counterfactual_pairs.jsonl \
  --strict-paper-screen --tokenizer google/gemma-2-2b-it
```

</details>

<details>
<summary><strong>2. Two-Stage Meta-Training from Scratch</strong></summary>

```bash
python scripts/train.py \
  --config configs/gemma2_2b_r128.yaml \
  --train-data data/prepared/train_unpacked.jsonl \
  --phase2-data data/prepared/train_packed.jsonl \
  --protection-data data/prepared/protection_train.jsonl \
  --strict-role-mixture \
  --output-dir outputs/gemma2_2b_r128
```

`train.py` is a reference implementation with online question sampling and teacher generation; per-block activation checkpointing and gradient stabilization (per-step `B` hooks, 200-step 10x per-layer relative clipping, and five-group clipping) are enabled by default (`--no-stabilization` / `--no-block-checkpointing` to disable). See [data notes](data/README.md) for differences in corpora, ordering and cached supervision. For Qwen3-8B, rerun `build_packed_data.py` with `--tokenizer Qwen/Qwen3-8B --no-prepend-bos`, write to a separate file and pass that file to `--phase2-data`. Use `configs/qwen3_8b_r256.yaml` or `configs/qwen3_8b_r128.yaml` for Qwen3-8B.

</details>

<details>
<summary><strong>3. Evaluation &amp; Cost Profiling (Single-Doc, LongBench, Multi-Doc, Counterfactual)</strong></summary>

```bash
# In-Domain Val
python scripts/evaluate.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --panel in_domain_val \
  --data data/prepared/in_domain_val.jsonl \
  --donors data/prepared/in_domain_val_donors.json \
  --protection-data data/prepared/protection_eval.jsonl \
  --mode single

# LongBench (automatic compiled wrapper & 128/128/64/32 per-source budgets)
python scripts/evaluate.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --panel longbench \
  --data data/prepared/longbench.jsonl \
  --donors data/prepared/longbench_donors.json \
  --mode single

# RMS-Damped Multi-Document Writing
python scripts/evaluate.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --data data/prepared/in_domain_val.jsonl \
  --protection-data data/prepared/protection_eval.jsonl \
  --mode multidoc --multidoc-mode rms_damped --multidoc-n 8 --multidoc-alpha 0.80

# Blind Counterfactual Evaluation
python scripts/evaluate.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --data data/prepared/counterfactual_pairs.jsonl \
  --mode counterfactual

# Single-GPU Latency & NVML Memory Profiler
python scripts/benchmark_cost.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --lengths 512 2048 4096 8192 16384 32768 61440
```

The multi-document example groups the supplied data. For the strict 656-document cohort, use the corresponding Val selectors and add `--paper-cohort --cohort-manifest PATH` with the original ordered groups. These manifests are not bundled. LongBench omits protection probes by default. Benchmarks report NVML device usage separately from PyTorch allocations. Unavailable NVML readings are `null`. The benchmark uses BF16 autocast on BF16 hosts. The reported serialization check compares greedy answers on the 512-token warmup only.

</details>

---

## Citation

If you find Tacit useful in your research, please cite our paper ([arXiv:2612.23880](https://arxiv.org/abs/2612.23880), [PDF](https://arxiv.org/pdf/2612.23880)):

```bibtex
@article{gu2026tacit,
  title         = {Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization},
  author        = {Gu, Zhiyuan and Hu, Xinxin and Chen, Zehan and Que, Maofei and Ning, Weiyu and Wang, Zicun and Deng, Zherui and Luo, Cen and Hu, Yao and Jiang, Xiaolong and Li, Pan},
  journal       = {arXiv preprint arXiv:2612.23880},
  year          = {2026},
  eprint        = {2612.23880},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.23880}
}
```

## Contact & License

Correspondence: Xiaolong Jiang (`laige@xiaohongshu.com`), Pan Li (`pan.li@scheller.gatech.edu`).

Released under the [MIT License](LICENSE). Base host models (Gemma-2, Qwen3) and public benchmarks remain subject to their respective licenses.
