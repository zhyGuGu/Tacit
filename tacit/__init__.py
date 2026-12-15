"""Tacit: Forward-Only Document Internalization via Meta-Learned Poor Gradients."""

from tacit.config import CompilerConfig, HostConfig, TacitConfig, TrainingConfig, load_config
from tacit.metrics import (
    equal_weight_macro_average,
    exact_match,
    max_over_ground_truths,
    normalize_answer,
    summarize_panel_scores,
    token_f1,
)
from tacit.prompts import (
    load_benchmark_registry,
    load_prompt_templates,
    render_query,
    truncate_middle_token_ids,
)
from tacit.stats import holm_bonferroni, paired_clustered_test

__all__ = [
    "CompilerConfig",
    "HostConfig",
    "TacitConfig",
    "TrainingConfig",
    "load_config",
    "equal_weight_macro_average",
    "exact_match",
    "max_over_ground_truths",
    "normalize_answer",
    "summarize_panel_scores",
    "token_f1",
    "load_benchmark_registry",
    "load_prompt_templates",
    "render_query",
    "truncate_middle_token_ids",
    "holm_bonferroni",
    "paired_clustered_test",
]
