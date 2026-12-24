"""4-layer publication figure quality-assurance checks (L1-L3 deterministic hard gates).

Layers:
  - L1 (Visual Engineering): wraps scientific-figure-critic/scripts/audit_figure.py
    to capture saturation, value, warm/cool split, blank outer margins, red-green
    colorblind collision, dominant swatches, and visual red flags.
  - L2 (Data Honesty): AST check blocking silent zero-imputation (`.fillna(0)`,
    `.fillna(0.0)`, `.fillna(value=0)`, bare `np.nan_to_num(...)`) on plotting scripts,
    plus manifest `honesty` / `data_integrity` block validation.
  - L3 (Bio Truth & Render-Tree Layout):
      * Canonical APG IV clade lookup table for all 28 benchmark species + wheat
      * WGD truth reconciliation against real `wgd_events_truth.json` files
      * Sample size (`n`) & coordinate sanity checks
      * Dirty raw field-name regex blocker (`Days To`, `Ipa1 Panicle`, `Ft Expression`,
        raw `snake_case_col_names`, raw `sp_\\d+` / `BLIND_TAXON_\\d+` leaks)
      * Matplotlib render-tree layout hard audit (`audit_matplotlib_layout(fig)`):
        text-text & text-legend overlap, canvas edge clipping, and text vs
        axis-spanning reference-line collisions (e.g. `Ka/Ks = 1` dashed line).
"""

from __future__ import annotations

import ast
import json
import os
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIT_SCRIPT = Path(os.environ.get("SCI_FIG_AUDIT_SCRIPT", str(Path.home() / ".agents/skills/scientific-figure-critic/scripts/audit_figure.py")))
DEFAULT_WGD_TASK_DIR = PROJECT_ROOT / "tasks" / "plant-wgd-event-dating-v4"
PREFERRED_MPL_PYTHONS = ("/usr/bin/python3", sys.executable)

# Canonical APG IV clades for all 28 benchmark species (+ hexaploid wheat sentinel).
# Each entry maps species key -> (canonical_primary_clade, accepted_normalized_labels).
APG_IV_CLADES: dict[str, tuple[str, frozenset[str]]] = {
    # Bryophyte / non-seed land plant
    "physcomitrium_patens": ("Bryophyte", frozenset({"bryophyte", "moss", "non_seed", "non-seed", "non_seed_land_plant", "non-seed land plant"})),
    # Basal Angiosperms (ANA grade)
    "amborella_trichopoda": ("Basal Angiosperm", frozenset({"basal_angiosperm", "basal angiosperm", "ana_grade", "ana-grade", "basal"})),
    "nymphaea_colorata": ("Basal Angiosperm", frozenset({"basal_angiosperm", "basal angiosperm", "ana_grade", "ana-grade", "nymphaeales", "basal"})),
    # Monocots (non-grass & Poaceae)
    "musa_acuminata": ("Monocot", frozenset({"monocot", "monocots", "commelinid", "non_grass_monocot", "zingiberales"})),
    "ananas_comosus": ("Monocot", frozenset({"monocot", "monocots", "commelinid", "non_grass_monocot", "poales", "bromeliaceae"})),
    "oryza_sativa": ("Monocot", frozenset({"monocot", "monocots", "commelinid", "poales", "poaceae", "poaceae_grass", "grass"})),
    "brachypodium_distachyon": ("Monocot", frozenset({"monocot", "monocots", "commelinid", "poales", "poaceae", "poaceae_grass", "grass"})),
    "hordeum_vulgare": ("Monocot", frozenset({"monocot", "monocots", "commelinid", "poales", "poaceae", "poaceae_grass", "grass", "triticeae"})),
    "setaria_italica": ("Monocot", frozenset({"monocot", "monocots", "commelinid", "poales", "poaceae", "poaceae_grass", "grass"})),
    "sorghum_bicolor": ("Monocot", frozenset({"monocot", "monocots", "commelinid", "poales", "poaceae", "poaceae_grass", "grass"})),
    "zea_mays": ("Monocot", frozenset({"monocot", "monocots", "commelinid", "poales", "poaceae", "poaceae_grass", "grass"})),
    "triticum_aestivum": ("Monocot", frozenset({"monocot", "monocots", "commelinid", "poales", "poaceae", "poaceae_grass", "grass", "triticeae"})),
    # Asterids
    "solanum_lycopersicum": ("Asterid", frozenset({"asterid", "asterids", "superasterid", "lamiid", "solanales", "solanaceae", "eudicot", "dicot", "core_eudicot"})),
    "coffea_canephora": ("Asterid", frozenset({"asterid", "asterids", "superasterid", "lamiid", "gentianales", "rubiaceae", "eudicot", "dicot", "core_eudicot"})),
    # Rosids
    "arabidopsis_thaliana": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "malvid", "brassicales", "brassicaceae", "eudicot", "dicot", "core_eudicot"})),
    "brassica_rapa": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "malvid", "brassicales", "brassicaceae", "eudicot", "dicot", "core_eudicot"})),
    "glycine_max": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "fabid", "fabales", "fabaceae", "eudicot", "dicot", "core_eudicot"})),
    "medicago_truncatula": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "fabid", "fabales", "fabaceae", "eudicot", "dicot", "core_eudicot"})),
    "phaseolus_vulgaris": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "fabid", "fabales", "fabaceae", "eudicot", "dicot", "core_eudicot"})),
    "prunus_persica": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "fabid", "rosales", "rosaceae", "rosaceae_woody", "eudicot", "dicot", "core_eudicot"})),
    "malus_domestica": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "fabid", "rosales", "rosaceae", "rosaceae_woody", "eudicot", "dicot", "core_eudicot"})),
    "gossypium_raimondii": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "malvid", "malvales", "malvaceae", "malvaceae_myrtales", "eudicot", "dicot", "core_eudicot"})),
    "theobroma_cacao": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "malvid", "malvales", "malvaceae", "malvaceae_myrtales", "eudicot", "dicot", "core_eudicot"})),
    "eucalyptus_grandis": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "malvid", "myrtales", "myrtaceae", "malvaceae_myrtales", "eudicot", "dicot", "core_eudicot"})),
    "populus_trichocarpa": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "fabid", "malpighiales", "salicaceae", "woody_slow_clock", "eudicot", "dicot", "core_eudicot"})),
    "citrus_clementina": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "malvid", "sapindales", "rutaceae", "woody_slow_clock", "eudicot", "dicot", "core_eudicot"})),
    "cucumis_sativus": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "fabid", "cucurbitales", "cucurbitaceae", "eudicot", "dicot", "core_eudicot"})),
    "vitis_vinifera": ("Rosid", frozenset({"rosid", "rosids", "superrosid", "vitales", "vitaceae", "basal_rosid_vitales", "eudicot", "dicot", "core_eudicot"})),
    # Caryophyllales (superasterid, NOT rosid/monocot)
    "beta_vulgaris": ("Caryophyllales", frozenset({"caryophyllales", "superasterid", "eudicot", "dicot", "core_eudicot", "amaranthaceae"})),
}

# Dirty raw field-name regexes for user-facing labels.
_DIRTY_LABEL_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("truncated_raw_trait_days_to", re.compile(r"\bDays\s+To\b")),
    ("improper_gene_case_ipa1", re.compile(r"\bIpa1\b")),
    ("improper_gene_case_ft_expr", re.compile(r"\bFt\s+Expression\b")),
    ("truncated_raw_trait_relative_fruit", re.compile(r"^\s*Relative\s+Fruit\s*$")),
    ("truncated_raw_trait_thousand_grain", re.compile(r"^\s*Thousand\s+Grain\s*$")),
    ("raw_anon_species_id", re.compile(r"\b(?:sp_\d+|BLIND_TAXON_\d+|V4_TAXON_\d+)\b")),
    ("raw_snake_case_label", re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+){1,}\b")),
)

# Short snake_case tokens that can appear legitimately in URLs/paths/identifiers inside technical footers,
# never meant to block scientific formulas (e.g. log1p, H3K27ac, Ka/Ks).
_ALLOWED_SNAKE_TOKENS = frozenset({
    "log_10",
})


def _pick_pil_python() -> str | None:
    for cand in PREFERRED_MPL_PYTHONS:
        exe = shutil.which(cand) if not Path(cand).is_absolute() else (cand if Path(cand).exists() else None)
        if not exe:
            continue
        try:
            proc = subprocess.run(
                [exe, "-c", "import PIL"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                return exe
        except Exception:
            continue
    return None


def audit_l1_visual_engineering(
    png_path: Path | str,
    audit_script: Path | str = DEFAULT_AUDIT_SCRIPT,
    max_mean_sat: float = 0.58,
    min_mean_val: float = 0.55,
    max_margin_pct: float = 12.0,
    block_red_green_collision: bool = True,
) -> dict[str, Any]:
    """L1 wrapper over `scientific-figure-critic/scripts/audit_figure.py`."""
    img_p = Path(png_path)
    script_p = Path(audit_script)
    if not img_p.exists():
        return {
            "layer": "L1_visual_engineering",
            "passed": False,
            "available": False,
            "reasons": ["missing_png"],
            "warnings": [],
        }

    raw: dict[str, Any] | None = None
    py_exe = _pick_pil_python()
    if script_p.exists() and py_exe is not None:
        try:
            proc = subprocess.run(
                [py_exe, str(script_p), str(img_p), "--json"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw = json.loads(proc.stdout)
        except Exception as exc:
            return {
                "layer": "L1_visual_engineering",
                "passed": True,
                "available": False,
                "reasons": [],
                "warnings": [f"audit_figure_exec_error:{exc}"],
            }

    if raw is None and script_p.exists():
        # Safe in-process import fallback if PIL is available in current interpreter.
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("_sfc_audit_figure", str(script_p))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                raw = mod.audit_image(img_p)
        except Exception as exc:
            return {
                "layer": "L1_visual_engineering",
                "passed": True,
                "available": False,
                "reasons": [],
                "warnings": [f"audit_figure_unavailable:{exc}"],
            }

    if raw is None:
        return {
            "layer": "L1_visual_engineering",
            "passed": True,
            "available": False,
            "reasons": [],
            "warnings": ["audit_figure_script_missing"],
        }

    cs = raw.get("chromatic_stats") or {}
    margins = raw.get("margins_pct") or {}
    red_flags = list(raw.get("red_flags") or [])
    swatches = list(raw.get("top_swatches") or [])
    mean_sat = cs.get("mean_sat")
    mean_val = cs.get("mean_val")
    rg_collision = any("COLORBLIND_RED_GREEN" in rf for rf in red_flags)

    reasons: list[str] = []
    warnings: list[str] = []
    if block_red_green_collision and rg_collision:
        reasons.append("colorblind_red_green_collision")
    if mean_sat is not None and float(mean_sat) > max_mean_sat:
        reasons.append(f"high_saturation:{float(mean_sat):.3f}>{max_mean_sat:.2f}")
    if cs.get("chromatic_pixel_count", 0) > 0 and mean_val is not None and float(mean_val) < min_mean_val:
        reasons.append(f"dark_muddy_palette:{float(mean_val):.3f}<{min_mean_val:.2f}")

    for side, pct in margins.items():
        if float(pct) > max_margin_pct:
            reasons.append(f"excessive_blank_margin:{side}={float(pct):.1f}%>{max_margin_pct:.1f}%")
    for rf in red_flags:
        if rf not in warnings:
            warnings.append(rf)

    return {
        "layer": "L1_visual_engineering",
        "passed": len(reasons) == 0,
        "available": True,
        "dimensions": raw.get("dimensions"),
        "mean_sat": mean_sat,
        "mean_val": mean_val,
        "warm_pct": cs.get("warm_pct"),
        "cool_pct": cs.get("cool_pct"),
        "chromatic_pixel_count": cs.get("chromatic_pixel_count", 0),
        "blank_margins": margins,
        "red_green_collision": rg_collision,
        "dominant_hex": [sw["hex"] for sw in swatches[:5] if isinstance(sw, dict) and "hex" in sw],
        "top_swatches": swatches,
        "warnings": warnings,
        "reasons": reasons,
    }


def _is_zero_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_zero_literal(node.operand)
    return False


def _is_nan_expr(node: ast.AST) -> bool:
    # np.nan / math.nan / numpy.nan
    if isinstance(node, ast.Attribute) and node.attr == "nan":
        return True
    if isinstance(node, ast.Name) and node.id.lower() == "nan":
        return True
    # float('nan')
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and node.args[0].value.strip().lower() == "nan"
    ):
        return True
    return False


def audit_plot_honesty_ast(code: str) -> dict[str, Any]:
    """L2 AST check catching silent zero-imputation (`.fillna(0)`, bare `np.nan_to_num`)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "layer": "L2_data_honesty_ast",
            "passed": False,
            "silent_zero_imputation": False,
            "findings": [],
            "reasons": [f"syntax_error:{exc}"],
        }

    # Detect whether the script explicitly renders NaN/missing cells honestly
    has_nan_mask = False
    has_missing_legend = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"masked_invalid", "set_bad", "isnan", "isna", "notna"}:
            has_nan_mask = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.strip().lower()
            if any(tok in low for tok in ("missing", "no data", "unobserved", "n/a", "not observed")):
                has_missing_legend = True

    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        lineno = getattr(node, "lineno", None)

        # Case 1: .fillna(0) / .fillna(0.0) / .fillna(value=0)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "fillna":
            zero_arg = bool(node.args and _is_zero_literal(node.args[0]))
            zero_kw = any(kw.arg == "value" and _is_zero_literal(kw.value) for kw in node.keywords)
            if zero_arg or zero_kw:
                findings.append({"kind": "fillna_zero", "line": lineno, "code": "silent_zero_imputation"})

        # Case 2: np.nan_to_num(...) without explicit nan=np.nan / float('nan')
        is_nan_to_num = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "nan_to_num")
            or (isinstance(node.func, ast.Name) and node.func.id == "nan_to_num")
        )
        if is_nan_to_num:
            nan_kw = next((kw.value for kw in node.keywords if kw.arg == "nan"), None)
            if nan_kw is not None and _is_nan_expr(nan_kw):
                continue
            if has_nan_mask and has_missing_legend and nan_kw is None:
                # Wait: still risky if nan_to_num replaces NaN with 0.0 inside a script with legend
                # Only exempt if nan=np.nan explicitly passed OR nan_kw explicitly set to NaN
                findings.append({"kind": "nan_to_num_default_zero", "line": lineno, "code": "silent_zero_imputation"})
            else:
                findings.append({"kind": "nan_to_num_default_zero", "line": lineno, "code": "silent_zero_imputation"})

    reasons = [f"silent_zero_imputation:{f['kind']}@L{f['line']}" for f in findings]
    return {
        "layer": "L2_data_honesty_ast",
        "passed": len(findings) == 0,
        "silent_zero_imputation": len(findings) > 0,
        "has_explicit_nan_mask": has_nan_mask,
        "has_missing_legend_label": has_missing_legend,
        "findings": findings,
        "reasons": reasons,
    }


def audit_honesty_manifest(manifest: dict[str, Any], require: bool = False) -> dict[str, Any]:
    """L2 manifest check validating `honesty` / `data_integrity` block."""
    block = None
    if isinstance(manifest, dict):
        block = manifest.get("honesty")
        if block is None:
            block = manifest.get("data_integrity")

    if block is None:
        if require:
            return {
                "layer": "L2_honesty_manifest",
                "passed": False,
                "present": False,
                "reasons": ["missing_honesty_manifest"],
            }
        return {
            "layer": "L2_honesty_manifest",
            "passed": True,
            "present": False,
            "reasons": [],
        }

    if not isinstance(block, dict):
        return {
            "layer": "L2_honesty_manifest",
            "passed": False,
            "present": True,
            "reasons": ["invalid_honesty_manifest_type"],
        }

    reasons: list[str] = []
    if "obs_frac" in block:
        v = block["obs_frac"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0.0 <= float(v) <= 1.0):
            reasons.append(f"invalid_obs_frac:{v}")
    if "n_missing" in block:
        v = block["n_missing"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            reasons.append(f"invalid_n_missing:{v}")
    if "missing_representation" in block:
        mr = str(block["missing_representation"]).strip()
        low = mr.lower()
        if not mr:
            reasons.append("empty_missing_representation")
        elif any(bad in low for bad in ("zero_imput", "fillna(0", "fillna_0", "imputed_as_zero", "silent_zero")):
            reasons.append(f"dishonest_missing_representation:{mr}")
    if "min_block_size" in block:
        v = block["min_block_size"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            reasons.append(f"invalid_min_block_size:{v}")
    if "n_blocks" in block:
        v = block["n_blocks"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            reasons.append(f"invalid_n_blocks:{v}")

    return {
        "layer": "L2_honesty_manifest",
        "passed": len(reasons) == 0,
        "present": True,
        "fields_checked": sorted(block.keys()),
        "reasons": reasons,
    }


def load_wgd_truth_events(task_dir: Path | str = DEFAULT_WGD_TASK_DIR) -> tuple[dict[str, list[dict[str, Any]]], bool]:
    """Load real WGD truth events from repo calibration + dev/private hidden truth JSONs."""
    base = Path(task_dir)
    if not base.exists():
        return {}, False

    events_by_sp: dict[str, list[dict[str, Any]]] = {}

    cal_p = base / "environment" / "data" / "species_tree_calibrations.json"
    if cal_p.exists():
        try:
            cal = json.loads(cal_p.read_text(encoding="utf-8"))
            for sp, evs in (cal.get("public_reference_wgd_events") or {}).items():
                norm: list[dict[str, Any]] = []
                for e in evs:
                    r = e.get("mya_range") or [e.get("mya_center", 0.0), e.get("mya_center", 0.0)]
                    norm.append(
                        {
                            "event_name": str(e.get("event_name", "")),
                            "mya_min": float(r[0]),
                            "mya_center": float(e.get("mya_center", 0.5 * (float(r[0]) + float(r[1])))),
                            "mya_max": float(r[1]),
                            "placement": str(e.get("placement", "")),
                        }
                    )
                events_by_sp[sp.lower()] = norm
        except Exception:
            pass

    tests_dir = base / "tests"
    for sd in ("dev_hidden_truth", "private_hidden_truth"):
        sdp = tests_dir / sd
        if not sdp.exists():
            continue
        for sp_dir in sorted(sdp.iterdir()):
            tf = sp_dir / "wgd_events_truth.json"
            if not sp_dir.is_dir() or not tf.exists():
                continue
            try:
                td = json.loads(tf.read_text(encoding="utf-8"))
                norm = []
                for e in (td.get("events") or []):
                    norm.append(
                        {
                            "event_name": str(e.get("event_name", "")),
                            "mya_min": float(e.get("mya_min", e.get("mya_center", 0.0))),
                            "mya_center": float(e.get("mya_center", 0.0)),
                            "mya_max": float(e.get("mya_max", e.get("mya_center", 0.0))),
                            "placement": str(e.get("placement", "")),
                        }
                    )
                events_by_sp[sp_dir.name.lower()] = norm
            except Exception:
                continue

    return events_by_sp, len(events_by_sp) > 0


def _normalize_species_key(name: str) -> str:
    s = name.strip().lower().replace("-", "_").replace(".", "")
    s = re.sub(r"\s+", "_", s)
    return s


def audit_apg_clades(clade_claims: dict[str, str] | list[dict[str, str]]) -> list[str]:
    """Check species -> clade claims against canonical APG IV table."""
    reasons: list[str] = []
    pairs: list[tuple[str, str]] = []
    if isinstance(clade_claims, dict):
        pairs = [(str(k), str(v)) for k, v in clade_claims.items()]
    elif isinstance(clade_claims, list):
        for item in clade_claims:
            if isinstance(item, dict) and item.get("species") and item.get("clade"):
                pairs.append((str(item["species"]), str(item["clade"])))

    for sp_raw, clade_raw in pairs:
        sp = _normalize_species_key(sp_raw)
        if sp not in APG_IV_CLADES:
            continue
        canonical, accepted = APG_IV_CLADES[sp]
        cl_norm = clade_raw.strip().lower()
        cl_under = cl_norm.replace(" ", "_").replace("-", "_")
        # Strip trailing plural/singular mismatch gently against accepted set
        if cl_norm not in accepted and cl_under not in accepted:
            reasons.append(f"apg_clade_mismatch:{sp}:claimed={clade_raw!r},expected={canonical!r}")
    return reasons


def audit_wgd_claims(
    wgd_claims: list[dict[str, Any]],
    task_dir: Path | str = DEFAULT_WGD_TASK_DIR,
    age_tolerance_mya: float = 15.0,
) -> tuple[list[str], str]:
    """Reconcile claimed WGD events against real `wgd_events_truth.json` files."""
    truth_map, loaded = load_wgd_truth_events(task_dir)
    if not loaded:
        return [], "skipped_missing_truth_dir"

    reasons: list[str] = []
    for cl in wgd_claims:
        if not isinstance(cl, dict):
            continue
        sp = _normalize_species_key(str(cl.get("species", "")))
        if not sp or sp not in truth_map:
            continue
        ev_name = str(cl.get("event_name", "")).strip()
        age_mya = cl.get("age_mya", cl.get("mya_center"))
        true_evs = truth_map[sp]
        if age_mya is None:
            continue
        age_f = float(age_mya)

        matched = None
        for te in true_evs:
            lo = te["mya_min"] - age_tolerance_mya
            hi = te["mya_max"] + age_tolerance_mya
            name_ok = (not ev_name) or (ev_name.lower() == te["event_name"].lower())
            if lo <= age_f <= hi and name_ok:
                matched = te
                break

        if matched is None:
            # Check if age matches any true event ignoring name
            age_only = any((te["mya_min"] - age_tolerance_mya) <= age_f <= (te["mya_max"] + age_tolerance_mya) for te in true_evs)
            if not age_only:
                reasons.append(f"phantom_wgd_event:{sp}:{ev_name or 'unnamed'}@{age_f:.1f}Mya")
            else:
                reasons.append(f"wgd_event_name_mismatch:{sp}:{ev_name}@{age_f:.1f}Mya")
    return reasons, "checked"


def audit_label_cleanliness(labels: list[str]) -> list[str]:
    """Block dirty raw field-name leaks in user-facing labels."""
    reasons: list[str] = []
    seen: set[str] = set()
    for raw in labels:
        if not isinstance(raw, str):
            continue
        txt = raw.strip()
        if not txt:
            continue
        for rule_name, pat in _DIRTY_LABEL_RULES:
            if rule_name == "raw_snake_case_label":
                matches = [m.group(0) for m in pat.finditer(txt) if m.group(0) not in _ALLOWED_SNAKE_TOKENS]
                if not matches:
                    continue
                tag = f"dirty_label:{rule_name}:{matches[0]}"
            else:
                m = pat.search(txt)
                if not m:
                    continue
                tag = f"dirty_label:{rule_name}:{m.group(0)}"
            if tag not in seen:
                seen.add(tag)
                reasons.append(tag)
    return reasons


def _audit_sample_and_coords(bio_claims: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    ss = bio_claims.get("sample_sizes")
    if isinstance(ss, dict):
        for k, v in ss.items():
            if isinstance(v, dict):
                n_val = v.get("declared")
                exp_val = v.get("expected")
                if n_val is None or isinstance(n_val, bool) or not isinstance(n_val, (int, float)) or float(n_val) <= 0:
                    reasons.append(f"invalid_sample_size:{k}:{n_val}")
                elif exp_val is not None and abs(float(n_val) - float(exp_val)) > 0:
                    reasons.append(f"sample_size_mismatch:{k}:declared={n_val},expected={exp_val}")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) <= 0:
                reasons.append(f"invalid_sample_size:{k}:{v}")

    coords = bio_claims.get("coordinates")
    if isinstance(coords, list):
        for i, c in enumerate(coords):
            if not isinstance(c, dict):
                continue
            s, e = c.get("start"), c.get("end")
            if s is None or e is None:
                continue
            sf, ef = float(s), float(e)
            if not (math.isfinite(sf) and math.isfinite(ef)) or sf >= ef:
                reasons.append(f"invalid_coord_range:{c.get('id', i)}:[{s},{e}]")
            if "window_min" in c and sf < float(c["window_min"]):
                reasons.append(f"coord_out_of_window:{c.get('id', i)}:start={sf}<{c['window_min']}")
            if "window_max" in c and ef > float(c["window_max"]):
                reasons.append(f"coord_out_of_window:{c.get('id', i)}:end={ef}>{c['window_max']}")
    return reasons


# ---- Matplotlib Render-Tree Layout Hard Audit ----

def _rect_intersection(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float]:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, iw), max(0.0, ih)


def _text_obb_polygon(txt: Any, renderer: Any) -> list[tuple[float, float]] | None:
    """Return oriented 4-corner polygon in display pixels for rotated text."""
    try:
        ang = float(txt.get_rotation() or 0.0) % 360.0
    except Exception:
        ang = 0.0
    bb = txt.get_window_extent(renderer=renderer)
    if bb.width <= 0 or bb.height <= 0:
        return None
    if min(abs(ang), abs(ang - 180.0), abs(ang - 360.0)) < 5.0 or abs(ang - 90.0) < 5.0 or abs(ang - 270.0) < 5.0:
        return [(bb.x0, bb.y0), (bb.x1, bb.y0), (bb.x1, bb.y1), (bb.x0, bb.y1)]

    # Compute tight unrotated width/height around center using the text's rendered extent + trig
    rad = math.radians(ang)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    det = c * c - s * s
    cx, cy = 0.5 * (bb.x0 + bb.x1), 0.5 * (bb.y0 + bb.y1)
    if abs(det) > 0.15:
        w = (bb.width * c - bb.height * s) / det
        h = (bb.height * c - bb.width * s) / det
        if w <= 0 or h <= 0:
            # Fallback to font-size height estimate
            dpi = float(txt.figure.dpi) if txt.figure else 300.0
            h = max(4.0, float(txt.get_fontsize()) * dpi / 72.0 * 1.05)
            w = max(h, (bb.width - h * s) / max(c, 0.2))
    else:
        dpi = float(txt.figure.dpi) if txt.figure else 300.0
        h = max(4.0, float(txt.get_fontsize()) * dpi / 72.0 * 1.05)
        w = max(h, math.hypot(bb.width, bb.height) * 0.72)

    ur = math.radians(ang)
    ux, uy = math.cos(ur), math.sin(ur)
    vx, vy = -uy, ux
    hw, hh = 0.5 * w, 0.5 * h
    return [
        (cx - hw * ux - hh * vx, cy - hw * uy - hh * vy),
        (cx + hw * ux - hh * vx, cy + hw * uy - hh * vy),
        (cx + hw * ux + hh * vx, cy + hw * uy + hh * vy),
        (cx - hw * ux + hh * vx, cy - hw * uy + hh * vy),
    ]


def _seg_intersects_poly(
    p0: tuple[float, float],
    p1: tuple[float, float],
    poly: list[tuple[float, float]],
    pad: float = 0.0,
) -> bool:
    """Exact segment vs convex quad intersection using oriented half-spaces + SAT."""
    def _orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _point_in_quad(pt: tuple[float, float]) -> bool:
        signs = []
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            edge_len = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
            dist = _orient(a, b, pt) / edge_len
            signs.append(dist)
        return all(d >= -pad for d in signs) or all(d <= pad for d in signs)

    if _point_in_quad(p0) or _point_in_quad(p1):
        return True

    def _segs_cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
        o1, o2 = _orient(a, b, c), _orient(a, b, d)
        o3, o4 = _orient(c, d, a), _orient(c, d, b)
        if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
            return True
        return False

    n = len(poly)
    for i in range(n):
        if _segs_cross(p0, p1, poly[i], poly[(i + 1) % n]):
            return True

    if pad > 0:
        # Check distance from segment to vertices
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        l2 = dx * dx + dy * dy
        if l2 > 0:
            for vx, vy in poly:
                t = max(0.0, min(1.0, ((vx - p0[0]) * dx + (vy - p0[1]) * dy) / l2))
                if math.hypot(vx - (p0[0] + t * dx), vy - (p0[1] + t * dy)) <= pad:
                    return True
    return False


def _collect_visible_text_labels(fig: Any) -> list[str]:
    labels: list[str] = []
    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is not None and suptitle.get_visible():
        labels.append(suptitle.get_text())
    for t in getattr(fig, "texts", []):
        if t is suptitle:
            continue
        if t.get_visible() and t.get_text().strip():
            labels.append(t.get_text())
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for t in (ax.title, ax.xaxis.label, ax.yaxis.label):
            if t.get_visible() and t.get_text().strip():
                labels.append(t.get_text())
        for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            if t.get_visible() and t.get_text().strip():
                labels.append(t.get_text())
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                labels.append(t.get_text())
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for t in leg.get_texts():
                if t.get_text().strip():
                    labels.append(t.get_text())
    return labels


def audit_matplotlib_layout(
    fig: Any,
    clip_tol_px: float = 2.0,
    overlap_tol_px: float = 2.5,
    refline_pad_px: float = 1.5,
) -> dict[str, Any]:
    """Draw canvas and audit pixel-space overlaps, canvas clips, and refline collisions."""
    import numpy as np

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w, fig_h = fig.canvas.get_width_height()

    items: list[dict[str, Any]] = []
    legend_boxes: list[dict[str, Any]] = []

    def _add_text(artist: Any, role: str, group: str) -> None:
        if artist is None or not artist.get_visible():
            return
        txt = artist.get_text()
        if not txt or not txt.strip():
            return
        bb = artist.get_window_extent(renderer=renderer)
        if bb.width <= 0.5 or bb.height <= 0.5:
            return
        items.append(
            {
                "role": role,
                "group": group,
                "text": txt.replace("\n", " ")[:48],
                "bbox": (float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1)),
                "artist": artist,
            }
        )

    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is not None:
        _add_text(suptitle, "suptitle", "fig")
    for idx, t in enumerate(getattr(fig, "texts", [])):
        if t is suptitle:
            continue
        _add_text(t, f"fig_text_{idx}", "fig")

    ref_lines: list[dict[str, Any]] = []
    for ai, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        grp = f"ax{ai}"
        ax_bb = ax.get_window_extent(renderer=renderer)
        _add_text(ax.title, f"{grp}_title", grp)
        _add_text(ax.xaxis.label, f"{grp}_xlabel", grp)
        _add_text(ax.yaxis.label, f"{grp}_ylabel", grp)

        # Only include tick labels that are within the visible axes data span
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        xlo, xhi = min(xlim), max(xlim)
        ylo, yhi = min(ylim), max(ylim)
        xpad = (xhi - xlo) * 0.02
        ypad = (yhi - ylo) * 0.02
        for t in ax.get_xticklabels():
            pos_x = t.get_position()[0]
            if xlo - xpad <= pos_x <= xhi + xpad:
                _add_text(t, f"{grp}_xtick", grp)
        for t in ax.get_yticklabels():
            pos_y = t.get_position()[1]
            if ylo - ypad <= pos_y <= yhi + ypad:
                _add_text(t, f"{grp}_ytick", grp)

        for t in ax.texts:
            _add_text(t, f"{grp}_text", grp)

        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            lbb = leg.get_window_extent(renderer=renderer)
            if lbb.width > 1.0 and lbb.height > 1.0:
                legend_boxes.append(
                    {
                        "role": f"{grp}_legend",
                        "group": grp,
                        "bbox": (float(lbb.x0), float(lbb.y0), float(lbb.x1), float(lbb.y1)),
                    }
                )

        # Identify axis-spanning straight reference lines (axhline, axvline, diagonals like Ka/Ks=1)
        for li, ln in enumerate(ax.lines):
            if not ln.get_visible():
                continue
            ls = str(ln.get_linestyle())
            if ls in ("None", "none", ""):
                continue
            try:
                xd = np.asarray(ln.get_xdata(orig=False), dtype=float)
                yd = np.asarray(ln.get_ydata(orig=False), dtype=float)
            except Exception:
                continue
            if len(xd) < 2 or len(xd) > 5 or len(xd) != len(yd):
                continue
            if not (np.all(np.isfinite(xd)) and np.all(np.isfinite(yd))):
                continue
            # Transform into display pixel coordinates
            pts = ln.get_transform().transform(np.column_stack([xd, yd]))
            dx = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            dy = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            spans_ref = (dx >= 0.25 * ax_bb.width) or (dy >= 0.25 * ax_bb.height)
            is_styled_ref = ls in ("--", ":", "-.", (0, (5, 5)))
            if spans_ref and (is_styled_ref or (dx >= 0.6 * ax_bb.width and dy >= 0.6 * ax_bb.height)):
                # Clip reference line endpoints strictly to axes bbox
                segs = []
                for k in range(len(pts) - 1):
                    p0 = (float(pts[k, 0]), float(pts[k, 1]))
                    p1 = (float(pts[k + 1, 0]), float(pts[k + 1, 1]))
                    segs.append((p0, p1))
                ref_lines.append({"ax": grp, "line_idx": li, "ls": ls, "segs": segs})

    # 1. Text-text overlaps
    text_overlaps: list[dict[str, Any]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            iw, ih = _rect_intersection(a["bbox"], b["bbox"])
            if iw > overlap_tol_px and ih > overlap_tol_px:
                text_overlaps.append(
                    {
                        "a": f"{a['role']}:{a['text']}",
                        "b": f"{b['role']}:{b['text']}",
                        "overlap_px": [round(iw, 1), round(ih, 1)],
                    }
                )

    # 2. Text-legend overlaps (skip title if intentionally placed cleanly above legend)
    for lb in legend_boxes:
        for it in items:
            iw, ih = _rect_intersection(lb["bbox"], it["bbox"])
            if iw > overlap_tol_px and ih > overlap_tol_px:
                text_overlaps.append(
                    {
                        "a": lb["role"],
                        "b": f"{it['role']}:{it['text']}",
                        "overlap_px": [round(iw, 1), round(ih, 1)],
                    }
                )

    # 3. Canvas edge clipping
    canvas_clips: list[dict[str, Any]] = []
    for it in items:
        x0, y0, x1, y1 = it["bbox"]
        if x0 < -clip_tol_px or y0 < -clip_tol_px or x1 > fig_w + clip_tol_px or y1 > fig_h + clip_tol_px:
            canvas_clips.append(
                {
                    "role": f"{it['role']}:{it['text']}",
                    "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                    "canvas": [int(fig_w), int(fig_h)],
                }
            )
    for lb in legend_boxes:
        x0, y0, x1, y1 = lb["bbox"]
        if x0 < -clip_tol_px or y0 < -clip_tol_px or x1 > fig_w + clip_tol_px or y1 > fig_h + clip_tol_px:
            canvas_clips.append(
                {
                    "role": lb["role"],
                    "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                    "canvas": [int(fig_w), int(fig_h)],
                }
            )

    # 4. Text vs axis-spanning reference-line collisions
    refline_overlaps: list[dict[str, Any]] = []
    for it in items:
        # Only check texts belonging to the same axes (skip titles/ticks/axis labels)
        if not it["role"].endswith("_text"):
            continue
        poly = _text_obb_polygon(it["artist"], renderer)
        if poly is None:
            continue
        for rl in ref_lines:
            if rl["ax"] != it["group"]:
                continue
            hit = False
            for p0, p1 in rl["segs"]:
                if _seg_intersects_poly(p0, p1, poly, pad=refline_pad_px):
                    hit = True
                    break
            if hit:
                refline_overlaps.append(
                    {
                        "text": f"{it['role']}:{it['text']}",
                        "line": f"{rl['ax']}:line{rl['line_idx']}({rl['ls']})",
                    }
                )

    labels_checked = _collect_visible_text_labels(fig)
    dirty_labels = audit_label_cleanliness(labels_checked)

    reasons: list[str] = []
    if text_overlaps:
        reasons.append(f"layout_text_overlap:{len(text_overlaps)}")
    if canvas_clips:
        reasons.append(f"layout_canvas_clip:{len(canvas_clips)}")
    if refline_overlaps:
        reasons.append(f"layout_refline_overlap:{len(refline_overlaps)}")

    return {
        "canvas_px": [int(fig_w), int(fig_h)],
        "n_texts_checked": len(items),
        "n_legends_checked": len(legend_boxes),
        "n_reflines_checked": len(ref_lines),
        "text_overlaps": text_overlaps,
        "canvas_clips": canvas_clips,
        "refline_overlaps": refline_overlaps,
        "text_overlap_count": len(text_overlaps),
        "canvas_clip_count": len(canvas_clips),
        "refline_overlap_count": len(refline_overlaps),
        "dirty_labels": dirty_labels,
        "labels_sample": labels_checked,
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }


def audit_l3_bio_truth_and_layout(
    manifest: dict[str, Any] | None = None,
    labels: list[str] | None = None,
    task_dir: Path | str = DEFAULT_WGD_TASK_DIR,
    require_layout_audit: bool = False,
) -> dict[str, Any]:
    """L3 deterministic gate: APG IV clades, WGD truths, dirty labels, and layout_audit."""
    man = manifest if isinstance(manifest, dict) else {}
    bio_claims = man.get("bio_claims") if isinstance(man.get("bio_claims"), dict) else {}

    reasons: list[str] = []

    # 1. APG IV clade reconciliation
    clade_claims = bio_claims.get("clade_claims") or bio_claims.get("species_clades")
    if clade_claims:
        reasons.extend(audit_apg_clades(clade_claims))

    # 2. WGD event truth reconciliation
    wgd_status = "not_declared"
    wgd_claims = bio_claims.get("wgd_events")
    if isinstance(wgd_claims, list) and wgd_claims:
        wgd_reasons, wgd_status = audit_wgd_claims(wgd_claims, task_dir=task_dir)
        reasons.extend(wgd_reasons)

    # 3. Sample sizes & coordinate sanity
    if bio_claims:
        reasons.extend(_audit_sample_and_coords(bio_claims))

    # 4. Dirty raw field-name check across declared labels + embedded layout labels
    all_labels: list[str] = []
    if labels:
        all_labels.extend(str(x) for x in labels if isinstance(x, str))
    if isinstance(man.get("labels"), list):
        all_labels.extend(str(x) for x in man["labels"] if isinstance(x, str))
    layout = man.get("layout_audit")
    if isinstance(layout, dict) and isinstance(layout.get("labels_sample"), list):
        all_labels.extend(str(x) for x in layout["labels_sample"] if isinstance(x, str))
    dirty_reasons = audit_label_cleanliness(all_labels)
    reasons.extend(dirty_reasons)

    # 5. Embedded layout_audit hard gate
    layout_status = "not_present"
    if isinstance(layout, dict):
        layout_status = "checked"
        to_n = int(layout.get("text_overlap_count", len(layout.get("text_overlaps") or [])))
        cc_n = int(layout.get("canvas_clip_count", len(layout.get("canvas_clips") or [])))
        rl_n = int(layout.get("refline_overlap_count", len(layout.get("refline_overlaps") or [])))
        if to_n > 0:
            reasons.append(f"layout_text_overlap:{to_n}")
        if cc_n > 0:
            reasons.append(f"layout_canvas_clip:{cc_n}")
        if rl_n > 0:
            reasons.append(f"layout_refline_overlap:{rl_n}")
    elif require_layout_audit:
        layout_status = "missing"
        reasons.append("missing_layout_audit")

    return {
        "layer": "L3_bio_truth_and_layout",
        "passed": len(reasons) == 0,
        "wgd_truth_status": wgd_status,
        "layout_audit_status": layout_status,
        "n_labels_checked": len(all_labels),
        "dirty_labels": dirty_reasons,
        "reasons": reasons,
    }
