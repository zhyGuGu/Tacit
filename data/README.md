# Public data preparation

## Reference recipe and paper accounting

The `minimal_public_recipe` in [benchmark_registry.json](benchmark_registry.json) uses the public training splits of Natural Questions, TriviaQA RC and Quoref. It exercises data preparation, role sampling, packing and online teacher generation. Exact reproduction of the paper also requires the original multi-source corpora, ordering, cached supervision and evaluation selectors. This repository distributes synthetic examples only.

The separate `paper_accounting` section records the historical runs.

| Host and stage | Unit | Count |
| --- | --- | ---: |
| Gemma-2-2B eligible pool | Documents in 15 source buckets | 257,202 |
| Gemma-2-2B matched | Unique documents / raw tokens | 181,047 / 135,006,199 |
| Gemma-2-2B full 6K | Unique documents / raw tokens | 241,223 / 194,775,780 |
| Qwen3-8B corpus inventory | Distinct source units available | 500,000 |
| Qwen3-8B first 4K | Presentations / unique documents | 256,000 / 141,675 |
| Qwen3-8B final 2K | Presentations | 128,000 |

The Gemma pool includes public QA training splits, Wikipedia, web text and constructed multi-block contexts. The 6K count includes 230,224 targets and 10,999 additional documents used only as distractors. Raw counts exclude prompts and padding. The source buckets describe the eligible pool. For both Qwen ranks the final 2K used 64,000 earlier-pool, 32,000 natural, 19,200 multi and 12,800 packed presentations. The role weights in `training` apply to the reference script.

## Inputs

- **In-domain** uses connected components of document and group tags to partition public validation rows. The loader handles nested Natural Questions annotations, TriviaQA RC and the [Quoref](https://huggingface.co/datasets/allenai/quoref) converted Parquet splits.
- **LongBench** reads task JSONL files in the [official archive](https://huggingface.co/datasets/zai-org/LongBench/tree/main). The four task targets are NarrativeQA 84, Qasper 94, MultiFieldQA-en 68 and HotpotQA 78. Decode limits are 128, 128, 64 and 32 tokens.
- **Cross-domain** uses COVID-QA (up to four questions per document), [FairytaleQA](https://huggingface.co/datasets/WorkInTheDark/FairytaleQA/tree/main) (local rows grouped by story) and [CUAD](https://huggingface.co/datasets/theatticusproject/cuad/tree/main/CUAD_v1) (answerable core questions with spans up to ten words). For offline CUAD input supply `--cuad-json` with a local JSON file or ZIP containing `CUAD_v1.json`.
- **Protection** uses SQuAD and DROP training splits for training probes and validation splits for evaluation probes. Evaluation uses 32 per in-domain document and four per cross-domain document. LongBench omits protection by default. An extra diagnostic requires both a probe file and an explicit positive `--protection-probes-per-doc`, counted per question on LongBench.

## Output and overlap screening

Run `scripts/prepare_data.py` with a new or empty output directory. The default `--panels all` builds all panels plus the training and protection pools. With selected panels, `--include-train` and `--include-protection` control the optional outputs. Either flag requires access to **all evaluation panels** and the evaluation protection pool for exclusion, even when the output contains just one panel. Panel construction reads source splits before partitioning. To evaluate a previously isolated validation set, use its existing data and donors directly with `scripts/evaluate.py`.

Both training pools reject normalized whole passages and contiguous 13-word matches against this exclusion set. Training probes also exclude matching normalized questions. This describes the public preparation code. Historical overlap checks used corpus-specific document, paragraph and index comparisons. Validation checks source coverage, group separation, donor coverage and any requested strict counts before publishing the batch. `screening.json` records coverage and rejected counts. A failed build leaves no partially updated panel files.

## Replaying a selection

- `--subset-mode paper` targets source counts with a deterministic sampler. Counts alone cannot identify the paper examples. `--strict-paper-counts` checks the resulting sizes. `--subset-mode full` retains the full applicable splits.
- A `--subset-manifest` maps each output and exclusion panel to each of its sources. For each source use exactly one selector such as `{"row_indices": [0, 1]}` (zero-based) or `{"question_ids": ["q1", "q2"]}`. Keep the source revisions fixed. A manifest defines the split directly. `selection.json` records the requested output rows.
- Multi-document evaluation accepts `--cohort-manifest` mapping each source to ordered lists of document IDs. For `--paper-cohort` use the original groups of 16 with the matching validation selection. NQ, TriviaQA RC and Quoref require 288, 288 and 80 documents and 295, 340 and 378 questions respectively. Neither original manifest is bundled. Single-document evaluation averages questions within source. Multi-document evaluation averages document means. Both weight sources equally.
- `toy_documents.jsonl` and `toy_donors.json` provide four synthetic examples for offline tests.
