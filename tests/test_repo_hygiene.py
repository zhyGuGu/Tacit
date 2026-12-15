"""Repository hygiene checks: syntax validity, clean paths, and asset policy."""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DISALLOWED_SOURCE_EXTS = {".pt", ".pth", ".ckpt", ".bin", ".gguf", ".onnx", ".sqlite3"}
TEXT_EXTS = {".py", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".sh", ".svg"}
MAX_SOURCE_BYTES = 512 * 1024
MAX_ASSET_BYTES = 4 * 1024 * 1024


def _repo_files() -> list[Path]:
    files: list[Path] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", "weights"} for part in p.parts):
            continue
        files.append(p)
    return sorted(files)


class TestRepositoryHygiene(unittest.TestCase):
    def test_no_untracked_binaries_or_oversized_source_blobs(self) -> None:
        for fp in _repo_files():
            rel = fp.relative_to(REPO_ROOT)
            self.assertNotIn(
                fp.suffix.lower(),
                DISALLOWED_SOURCE_EXTS,
                f"Disallowed binary checkpoint found in repository: {rel}",
            )
            cap = MAX_ASSET_BYTES if rel.parts[0] == "assets" else MAX_SOURCE_BYTES
            self.assertLessEqual(
                fp.stat().st_size,
                cap,
                f"File exceeds size cap ({cap} B): {rel}",
            )

    def test_all_python_files_compile(self) -> None:
        py_files = [fp for fp in _repo_files() if fp.suffix == ".py"]
        self.assertGreater(len(py_files), 10)
        for fp in py_files:
            compile(fp.read_text(encoding="utf-8"), str(fp), "exec")

    def test_all_json_and_yaml_parse_cleanly(self) -> None:
        for fp in _repo_files():
            if fp.suffix == ".json":
                json.loads(fp.read_text(encoding="utf-8"))
            elif fp.suffix == ".jsonl":
                with fp.open(encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            json.loads(line)
            elif fp.suffix in {".yaml", ".yml"}:
                yaml.safe_load(fp.read_text(encoding="utf-8"))

    def test_packaged_resources_match_data_copies(self) -> None:
        for fname in ("prompts.json", "benchmark_registry.json"):
            a = (REPO_ROOT / "data" / fname).read_text(encoding="utf-8")
            b = (REPO_ROOT / "tacit" / "resources" / fname).read_text(encoding="utf-8")
            self.assertEqual(a, b, f"data/{fname} and tacit/resources/{fname} diverged")

    def test_no_hardcoded_local_paths_or_hash_digests(self) -> None:
        bad_patterns = [
            re.compile(r"/(?:Users|home|mnt)/"),
            re.compile(r"\b[0-9a-f]{40,64}\b"),
        ]
        for fp in _repo_files():
            if fp.name == Path(__file__).name or fp.suffix.lower() not in TEXT_EXTS:
                continue
            text = fp.read_text(encoding="utf-8", errors="ignore")
            for pat in bad_patterns:
                self.assertIsNone(
                    pat.search(text),
                    f"Pattern {pat.pattern!r} matched in {fp.relative_to(REPO_ROOT)}",
                )


if __name__ == "__main__":
    unittest.main()
