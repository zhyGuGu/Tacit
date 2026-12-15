"""Frozen prompt templates and 8K middle-drop truncation (Appendix I)."""

from __future__ import annotations

from importlib import resources
import json
import math
from pathlib import Path
from typing import Any, Optional


def load_prompt_templates(path: str | Path | None = None) -> dict[str, Any]:
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    resource = resources.files("tacit.resources").joinpath("prompts.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def load_benchmark_registry(path: str | Path | None = None) -> dict[str, Any]:
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    resource = resources.files("tacit.resources").joinpath("benchmark_registry.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def render_query(
    family: str,
    question: str,
    *,
    mode: str = "qa_compiled",
    document: Optional[str] = None,
    templates: Optional[dict[str, Any]] = None,
) -> str:
    tpl_map = templates if templates is not None else load_prompt_templates()
    if family not in tpl_map:
        raise ValueError(f"Unsupported host family: {family}")
    template = tpl_map[family][mode]
    out = template.replace("{{QUESTION}}", question)
    if "{{DOCUMENT}}" in out:
        if document is None:
            raise ValueError(f"Mode '{mode}' requires a document string.")
        out = out.replace("{{DOCUMENT}}", document)
    return out


def truncate_middle_token_ids(
    token_ids: list[int],
    *,
    max_input_tokens: int,
) -> list[int]:
    if len(token_ids) <= max_input_tokens:
        return list(token_ids)
    prefix = math.ceil(max_input_tokens / 2)
    suffix = max_input_tokens - prefix
    return list(token_ids[:prefix]) + (list(token_ids[-suffix:]) if suffix > 0 else [])


def render_icl_8k_token_ids(
    tokenizer,
    family: str,
    document: str,
    question: str,
    *,
    task: str = "qa",
    max_context_tokens: int = 8192,
    max_new_tokens: int = 256,
    templates: Optional[dict[str, Any]] = None,
) -> list[int]:
    mode = "longbench_open_book" if task == "longbench" else "qa_open_book"
    rendered = render_query(
        family,
        question,
        mode=mode,
        document=document,
        templates=templates,
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    budget = max_context_tokens - max_new_tokens
    return truncate_middle_token_ids(ids, max_input_tokens=budget)

def render_val_query(family: str, question: str, *, mode: str = "qa_compiled") -> str:
    """Match the per-host input boundary for QA and closed-book probes."""
    if mode == "qa_compiled" or (mode == "protection" and family == "gemma2"):
        question = question.rstrip()
    return render_query(family, question, mode=mode)
