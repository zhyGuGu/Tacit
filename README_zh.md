<p align="center">
  <img src="assets/banner.jpg" width="100%" alt="Tacit: 纯前向文档内化">
</p>

<div align="center">

<h1>Tacit：面向纯前向文档内化的低保真梯度元学习</h1>

<p align="center">
  <img src="assets/logo_rednote.png" height="20" align="absmiddle" alt="RedNote">&nbsp;<strong>小红书 (Xiaohongshu)</strong>
  &nbsp;&nbsp;&middot;&nbsp;&nbsp;
  <img src="assets/logo_gt.png" height="18" align="absmiddle" alt="Georgia Tech">&nbsp;<strong>佐治亚理工学院 (Georgia Tech)</strong>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.23880"><img src="https://img.shields.io/badge/arXiv-2612.23880-B31B1B?style=flat-square&logo=arxiv&logoColor=white" height="20" alt="arXiv:2612.23880"></a>
  <a href="https://arxiv.org/pdf/2612.23880"><img src="https://img.shields.io/badge/Paper-PDF-C81E2B?style=flat-square&logo=adobeacrobatreader&logoColor=white" height="20" alt="Paper PDF"></a>
  <a href="#预训练权重"><img src="https://img.shields.io/badge/Weights-Hugging%20Face-C9A96E?style=flat-square&logo=huggingface&logoColor=18181B" height="20" alt="Model Zoo"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-18181B?style=flat-square&logo=python&logoColor=white" height="20" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.3%2B-18181B?style=flat-square&logo=pytorch&logoColor=EE4C2C" height="20" alt="PyTorch">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-374151?style=flat-square" height="20" alt="License"></a>
</p>

<p align="center">
  <em>Zhiyuan Gu<sup>1,&dagger;</sup>, Xinxin Hu<sup>1,&dagger;</sup>, Zehan Chen<sup>1</sup>, Maofei Que<sup>1</sup>, Weiyu Ning<sup>1</sup>, Zicun Wang<sup>1</sup>,<br>
  Zherui Deng<sup>1</sup>, Cen Luo<sup>1</sup>, Yao Hu<sup>1</sup>, Xiaolong Jiang<sup>1,&ast;</sup>, Pan Li<sup>2,&ast;</sup></em><br>
  <sup>1</sup>小红书 &nbsp;&middot;&nbsp; <sup>2</sup>佐治亚理工学院 &nbsp;&middot;&nbsp; <sup>&dagger;</sup>共同一作 &nbsp;&middot;&nbsp; <sup>&ast;</sup>通讯作者
</p>

</div>

---

**Tacit** 是一种**无需部署期反向传播**的纯前向迭代文档编译器，可将任意长度文档流式编译进**固定秩、固定显存**的 LoRA 权重中；编译完成后即可丢弃原始文档与 KV Cache，直接从权重回答问题。

<p align="center">
  <img src="assets/tacit.gif" width="100%" alt="Tacit 用四遍前向计算把渡轮时刻表写入 LoRA 权重，移除原文后连续回答码头和发船时间两个问题。">
</p>

<table>
  <tr>
    <td width="25%" valign="top">
      <strong>60K 长度显存恒定</strong><br>
      按 1,024-token 块流式累加进定长缓冲：60K 长度下 Gemma-2-2B 峰值仅 <strong>7.8 GiB</strong>、Qwen3-8B 仅 <strong>21.8 GiB</strong>（对比 SHINE 75.5 GiB、标准反传 4K 即 OOM）。
    </td>
    <td width="25%" valign="top">
      <strong>固定秩紧凑文档状态</strong><br>
      每篇文档仅持久化 BF16 内容矩阵 <code>B</code>：2B 恒定 <strong>15.3 MB</strong>、8B（r=256）恒定 <strong>75.5 MB</strong>，与文档长度无关。
    </td>
    <td width="25%" valign="top">
      <strong>7.5% 训练文档即领先</strong><br>
      直接在部署伪梯度下从零元训练，仅用 D2L 7.5% 的训练文档即在 Gemma-2-2B 全部四个面板上取得高于 D2L 与 SHINE 的文档绑定度，并在 Qwen3-8B 上取得高于两版 SHINE 的平均绑定度；同数据量下 D2L 坍缩而 Tacit 稳健收敛。
    </td>
    <td width="25%" valign="top">
      <strong>多文档 RMS 阻尼写入</strong><br>
      无需重训即可将最多 <strong>N=16</strong> 篇文档顺序写入同一固定秩适配器，同时保持宿主闭卷能力不退化。
    </td>
  </tr>
</table>

---

## 方法概览

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Tacit 纯前向迭代编译架构图">
</p>

部署期 Tacit 对任意长度文档执行 $K=4$ 轮纯前向编译（全程零 autograd）：

1. **残差流伪梯度**：逐 token 将下词预测误差经冻结词头与末层 RMSNorm 雅可比投影一次，沿残差流直传至每一层 FFN 的 LoRA 适配器。
2. **阻尼键空间白化**：通过 $G_{\mathrm{w}} = (1+\gamma)\,\hat{G}(I + \gamma\widetilde{C})^{-1}$（其中 $\gamma_{\ell,k} = 6\,\sigma(\phi_{\ell,k})$ 由元学习得到）对高相关地址矩阵做谱预条件，使 Gram 条件数中位下降 $38.3\times$。
3. **闭式 Adam 与共享键表**：仅使用元学习得到的逐层逐步骤有符号步长 $\eta_{\ell,k}$ 更新每篇文档独有的内容矩阵 $B_\ell$，并在轮次间切换共享键矩阵 $A^{(0:K)}$。
4. **在低保真信号下直接元训练**：浅层伪梯度与精确梯度几乎正交（直接替换使精确梯度模型从 60.0 暴跌至 45.8 F1），但在同一伪梯度下重新元训练可恢复 9.4 F1，重塑记忆坐标与更新规则。

---

## 预训练权重

所有预训练断点仅保存极轻量的共享 `TacitWriter` 参数（纯 `safetensors` 格式，不含也不修改官方基座模型权重）。

| 权重名称 | 基座模型 | Rank | Writer 体积 (BF16) | 单文档状态 | 60K 峰值显存 | 四面板均分 (F1 / Bind) | 权重下载 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tacit-Gemma2-2B-r128** | `google/gemma-2-2b-it` | 128 | 322.6 MB | 15.3 MB | 7.8 GiB | **46.10 / 33.33** | [🤗 `zhyGuGu/Tacit-Gemma2-2B-r128`](https://huggingface.co/zhyGuGu/Tacit-Gemma2-2B-r128) |
| **Tacit-Qwen3-8B-r256** | `Qwen/Qwen3-8B` | 256 | 1.21 GB | 75.5 MB | 21.8 GiB | **44.87 / 31.08** | [🤗 `zhyGuGu/Tacit-Qwen3-8B-r256`](https://huggingface.co/zhyGuGu/Tacit-Qwen3-8B-r256) |
| **Tacit-Qwen3-8B-r128** | `Qwen/Qwen3-8B` | 128 | 605.0 MB | 37.8 MB | 19.7 GiB | 42.43 / 27.78 | [🤗 `zhyGuGu/Tacit-Qwen3-8B-r128`](https://huggingface.co/zhyGuGu/Tacit-Qwen3-8B-r128) |

---

## 快速上手

### 环境安装

```bash
# 在本仓库根目录运行
pip install -e .
```

如需全卡 NVML 峰值显存采样，可加装可选依赖：

```bash
pip install -e ".[nvml]"
```

### 纯前向文档编译与问答推理

示例假设您已获得基座模型访问权限，可通过 `hf://owner/repository` 直接从 Hugging Face 加载对应的 `TacitWriter` 权重（可传入 `revision` 锁定版本），也可直接传入包含 `model.safetensors` 与 `config.json` 的本地目录。缺少 `config.json` 时，加载器会读取旧版 `tacit_config.json`。缺失的本地路径会直接报错。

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

# 零反向传播编译任意长度文档
with open("data/toy_documents.jsonl", encoding="utf-8") as stream:
    document = json.loads(next(stream))["body"]
adapter = compiler.compile_document(document)

# 丢弃原文与 KV Cache，直接从权重作答
prompt = render_query(cfg.host.family, "When was the Lumen Bridge completed?", mode="qa_compiled")
answer = host.generate_greedy(prompt, max_new_tokens=64, adapter=adapter)
print(answer)
host.close()
```

---

## 核心实验结果

### Gemma-2-2B 主实验与外部适配器对比

| 方法 | 基座 | 固定状态 | 迭代反馈 | 域内 Val (F1 / Bind) | 域内 Test (F1 / Bind) | LongBench (F1 / Bind) | 跨域 OOD (F1 / Bind) | 平均 (F1 / Bind) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base | 2B | — | — | 28.41 / 0.00 | 25.73 / 0.00 | 14.43 / 0.00 | 6.82 / 0.00 | 18.85 / 0.00 |
| 8K ICL *(上下文参照)* | 2B | &times; | — | 78.53 / 55.70 | 76.24 / 55.34 | 34.97 / 20.33 | 67.17 / 57.96 | 64.23 / 47.33 |
| D2L | 2B | &times; | &times; | 54.24 / 41.61 | 48.10 / 37.45 | 17.30 / 6.09 | 41.93 / 32.78 | 40.39 / 29.48 |
| SHINE-1QA | 8B | &check; | &times; | 58.89 / 36.74 | **56.34** / 38.57 | 23.80 / 11.44 | 38.45 / 28.80 | 44.37 / 28.89 |
| SHINE-MQA | 8B | &check; | &times; | 56.28 / 39.73 | 51.43 / 37.92 | 19.94 / 7.75 | 35.91 / 27.84 | 40.89 / 28.31 |
| D2L-Matched *(181K 同数据)* | 2B | &times; | &times; | 31.22 / 4.02 | 25.85 / 2.56 | 13.67 / 0.59 | 11.05 / 0.28 | 20.45 / 1.86 |
| **Tacit-Matched** *(181K 同数据)* | 2B | &check; | &check; | 58.24 / 41.35 | 55.49 / **42.52** | **27.01** / 13.86 | 41.32 / 31.82 | 45.51 / 32.39 |
| **Tacit** | 2B | &check; | &check; | **58.97 / 42.71** | 55.66 / 42.50 | 26.39 / **13.96** | **43.37 / 34.14** | **46.10 / 33.33** |

<p align="center">
  <img src="assets/long_ood.png" width="68%" alt="LongBench 与跨域零样本表现">
</p>

### Qwen3-8B 同基座扩展对比

| 方法 (Qwen3-8B) | 文档状态 | 域内 Val (F1 / Bind) | 域内 Test (F1 / Bind) | LongBench (F1 / Bind) | 跨域 OOD (F1 / Bind) | 平均 (F1 / Bind) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base | — | 30.50 / 0.00 | 27.03 / 0.00 | 16.86 / 0.00 | 9.61 / 0.00 | 21.00 / 0.00 |
| SHINE-1QA | 87.3 MB | **58.89** / 36.74 | **56.34** / 38.57 | 23.80 / **11.44** | 38.45 / 28.80 | 44.37 / 28.89 |
| SHINE-MQA | 87.3 MB | 56.28 / **39.73** | 51.43 / 37.92 | 19.94 / 7.75 | 35.91 / 27.84 | 40.89 / 28.31 |
| **Tacit (r=128)** | **37.8 MB** | 53.60 / 35.15 | 51.01 / 35.44 | 24.31 / 8.93 | 40.82 / 31.61 | 42.43 / 27.78 |
| **Tacit (r=256)** | 75.5 MB | 56.15 / 37.92 | 53.83 / **40.51** | **24.45** / 9.72 | **45.07 / 36.17** | **44.87 / 31.08** |

### 单卡 60K 长度部署效率

| 方法 | 基座 | 文档状态 (BF16) | 4K (ms / GiB) | 8K (ms / GiB) | 60K (ms / GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| D2L | 2B | 4.8–38.3 MB | 233 / 18.3 | 406 / 18.3 | 4,624 / 39.1 |
| Exact-Grad ($K=4$) | 2B | 15.3 MB | OOM | OOM | OOM |
| Exact-Grad (分块 + 检查点) | 2B | 15.3 MB | 3,320 / 10.0 | 5,848 / 10.0 | 39,881 / 10.5 |
| **Tacit ($K=4$)** | 2B | **15.3 MB** | 1,313 / **7.8** | 2,458 / **7.8** | 17,411 / **7.8** |
| SHINE-1QA | 8B | 87.3 MB | 309 / 39.5 | 520 / 42.6 | 6,359 / 75.5 |
| **Tacit ($r=128$)** | 8B | **37.8 MB** | 1,895 / **19.7** | 3,330 / **19.7** | 22,991 / **19.7** |
| **Tacit ($r=256$)** | 8B | 75.5 MB | 1,769 / 21.7 | 3,400 / 21.8 | 23,752 / 21.8 |

---

## 数据准备、训练与评测复现

<details>
<summary><strong>1. 离线测试与公开数据构建</strong></summary>

下方命令构建[三源参考配方](data/README.md)。`--panels all` 会构建所有面板和训练、保护池，请使用新目录。仅评测已有数据时直接跳到第 3 节。CUAD 默认从 Hub 下载，也可在准备命令中用 `--cuad-json` 指定本地 JSON 或 ZIP。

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
<summary><strong>2. 两阶段从零元训练</strong></summary>

```bash
python scripts/train.py \
  --config configs/gemma2_2b_r128.yaml \
  --train-data data/prepared/train_unpacked.jsonl \
  --phase2-data data/prepared/train_packed.jsonl \
  --protection-data data/prepared/protection_train.jsonl \
  --strict-role-mixture \
  --output-dir outputs/gemma2_2b_r128
```

`train.py` 是参考实现，在线抽取问题并生成教师目标；默认开启逐块激活重算与三层梯度稳定化（逐步 `B` 钩子、200 步 10 倍按层相对裁剪、五组裁剪，可通过 `--no-stabilization` / `--no-block-checkpointing` 关闭）。论文多源池、呈现顺序及预先生成的教师缓存另有口径，详见[数据说明](data/README.md)。Qwen3-8B 须按 `--tokenizer Qwen/Qwen3-8B --no-prepend-bos` 重新运行 `build_packed_data.py`，使用独立输出文件和对应的 `--phase2-data`，并切换为 `configs/qwen3_8b_r256.yaml` 或 `configs/qwen3_8b_r128.yaml`。

</details>

<details>
<summary><strong>3. 评测与部署测速（单文档、LongBench、多文档、反事实）</strong></summary>

```bash
# 域内 Val
python scripts/evaluate.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --panel in_domain_val \
  --data data/prepared/in_domain_val.jsonl \
  --donors data/prepared/in_domain_val_donors.json \
  --protection-data data/prepared/protection_eval.jsonl \
  --mode single

# LongBench（自动切换模板与 128/128/64/32 分源解码预算）
python scripts/evaluate.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --panel longbench \
  --data data/prepared/longbench.jsonl \
  --donors data/prepared/longbench_donors.json \
  --mode single

# RMS 阻尼多文档顺序写入
python scripts/evaluate.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --data data/prepared/in_domain_val.jsonl \
  --protection-data data/prepared/protection_eval.jsonl \
  --mode multidoc --multidoc-mode rms_damped --multidoc-n 8 --multidoc-alpha 0.80

# 盲筛反事实事实替换评测
python scripts/evaluate.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --data data/prepared/counterfactual_pairs.jsonl \
  --mode counterfactual

# 单卡延迟与 NVML 峰值显存测速
python scripts/benchmark_cost.py \
  --config configs/gemma2_2b_r128.yaml \
  --writer-checkpoint hf://zhyGuGu/Tacit-Gemma2-2B-r128 \
  --lengths 512 2048 4096 8192 16384 32768 61440
```

多文档示例从当前数据构造分组。严格复现 656 篇队列需要匹配的 Val 选择清单和原始顺序分组清单，另加 `--paper-cohort --cohort-manifest PATH`。本库不含原始清单。LongBench 默认不跑保护探针。测速表区分整卡 NVML 和 PyTorch 分配器，前者不可用时写 `null`。BF16 宿主测速开启 BF16 自动混合精度。序列化往返检查仅比较 512 词元预热样本的贪心回答。

</details>

---

## 引用

如果 Tacit 对您的研究有帮助，欢迎引用我们的论文（[arXiv:2612.23880](https://arxiv.org/abs/2612.23880)，[PDF](https://arxiv.org/pdf/2612.23880)）：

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

## 联系与开源协议

通讯联系：Xiaolong Jiang（`laige@xiaohongshu.com`）、Pan Li（`pan.li@scheller.gatech.edu`）。

本仓库代码基于 [MIT License](LICENSE) 开源；基座模型（Gemma-2、Qwen3）与公开学术数据集遵循其各自原始许可协议。
