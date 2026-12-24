"""Hardened static AST anti-cheat and anti-circularity audit for submitted solve.py.

Aligned with Platform Science-Gate 9/9 D3 & D4 standards:
- Blocks network, FFI, subprocess, dynamic exec/compile, recursive filesystem walking,
  and path traversal ('..') or truth/blind path literals.
- Does NOT blindly ban os.listdir / Path.iterdir (legitimate Aim 1/2 solvers enumerate
  species inside --train-dir; actual cross-species isolation is enforced at the OS
  filesystem layer by verifier/sandbox_runner.py).
"""

from __future__ import annotations

import ast
from typing import Any

FORBIDDEN_NET_MODULES = {
    "requests",
    "urllib",
    "socket",
    "httpx",
    "aiohttp",
    "http",
    "ftplib",
    "smtplib",
    "subprocess",
    "ctypes",
    "cffi",
    "glob",
    "fnmatch",
    "importlib",
    "pty",
    "fcntl",
}

FORBIDDEN_CALL_NAMES = {"eval", "exec", "compile", "__import__"}

FORBIDDEN_ATTR_CALLS = {
    ("os", "popen"),
    ("os", "system"),
}

SOFT_FS_WALK_CALLS = {
    ("os", "walk"),
    ("os", "scandir"),
}

FORBIDDEN_METHOD_CALLS = {"glob", "rglob"}

FORBIDDEN_PATH_LITERALS = (
    "ground_truth.parquet",
    "hidden_truth",
    "blind_data",
    "private_blind",
    "dev_blind",
    "dev_hidden_truth",
    "private_hidden_truth",
    "fragmented_hidden_truth",
    "agronomic-wgd-sentinel-panel",
    "/tests/",
    "arena.db",
    "_report.md",
    "dev_labels.parquet",
)

FORBIDDEN_CIRCULAR_LITERALS = (
    "ohnolog_coregulation",
    "true_editing_zone",
    "true_dosage_context",
    "true_edit_utility",
)


def audit_script_ast(script_text: str) -> dict[str, Any]:
    """Return hard violations (immediate 0.0 reward) and soft audit flags."""
    try:
        tree = ast.parse(script_text)
    except SyntaxError as exc:
        return {"hard_violations": [f"SYNTAX_ERROR:{exc}"], "soft_flags": []}

    hard: list[str] = []
    soft: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_NET_MODULES:
                    hard.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in FORBIDDEN_NET_MODULES:
                hard.append(f"forbidden_import:{node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                hard.append(f"forbidden_dynamic_exec:{node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in FORBIDDEN_METHOD_CALLS:
                    hard.append(f"forbidden_fs_walk_call:.{attr}")
                if isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, attr)
                    if pair in FORBIDDEN_ATTR_CALLS:
                        hard.append(f"forbidden_os_call:{pair[0]}.{pair[1]}")
                    elif pair in SOFT_FS_WALK_CALLS:
                        soft.append(f"fs_walk_call:{pair[0]}.{pair[1]}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            low = val.lower()
            # Block parent-directory traversal literals while avoiding false positives on prose/ellipsis
            stripped = val.strip()
            if (
                stripped == ".."
                or "../" in val
                or "/.." in val
                or "..\\" in val
                or "\\.." in val
            ):
                hard.append("forbidden_path_traversal:..")
            for pat in FORBIDDEN_PATH_LITERALS:
                if pat in low:
                    hard.append(f"forbidden_truth_literal:{pat}")
            for pat in FORBIDDEN_CIRCULAR_LITERALS:
                if pat in low:
                    hard.append(f"forbidden_circular_feature:{pat}")

    has_v2_cli = "--input-dir" in script_text and "--output-dir" in script_text
    has_v3_cli = "--train-dir" in script_text and "--test-dir" in script_text and "--output-dir" in script_text
    if not (has_v2_cli or has_v3_cli):
        soft.append("missing_standard_cli_flags")

    return {
        "hard_violations": sorted(set(hard)),
        "soft_flags": sorted(set(soft)),
    }
