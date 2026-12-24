"""Sandboxed publication-figure contract validator for the unified S4 4-stage challenge.

Enforces three non-destructive layers on top of existing S3-v9 graders:
  1. Live sandboxed rendering of `plot_results.py` (no static pre-baked images allowed;
     hardened AST audit + OS isolation when running as root; sanitized summary only).
  2. Objective artifact quality checks: vector PDF (non-empty, contains vector/text stream),
     high-resolution PNG (>= 1800x900 px, >= 300 dpi metadata if present, non-blank variance).
  3. Strict numeric reconciliation: every metric declared in `required_metrics_in_manifest`
     inside `fig{k}_data_manifest.json` must match the official sanitized verifier summary
     within `numeric_tolerance` (default 1e-4).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.ast_audit import audit_script_ast  # noqa: E402
from verifier.figure_qa_layers import (  # noqa: E402
    audit_honesty_manifest,
    audit_l1_visual_engineering,
    audit_l3_bio_truth_and_layout,
    audit_plot_honesty_ast,
)
from verifier.figure_vlm_critic import validate_critic_report  # noqa: E402

DEFAULT_CONTRACT_PATH = PROJECT_ROOT / "contracts" / "output_contract_s4.json"


def load_contract(contract_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(contract_path) if contract_path is not None else DEFAULT_CONTRACT_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten_numeric_metrics(obj: Any, out: dict[str, float] | None = None) -> dict[str, float]:
    """Recursively collect leaf numeric metric keys for strict manifest reconciliation."""
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                out.setdefault(str(k), float(v))
            elif isinstance(v, dict):
                _flatten_numeric_metrics(v, out)
    return out


def sanitize_verifier_summary(report: dict[str, Any], stage: str, split: str = "dev") -> dict[str, Any]:
    """Strip any hidden truth paths/IDs; expose only aggregate metrics safe for plotting."""
    src = report
    if split == "dev" and isinstance(report.get("dev"), dict):
        src = report["dev"]
    elif split == "private" and isinstance(report.get("private"), dict):
        src = report["private"]

    flat = _flatten_numeric_metrics(src)
    # Keep pillars explicitly at top level as well
    sanitized: dict[str, Any] = {
        "stage": stage,
        "split": split,
        "score_100": float(src.get("score_100", 0.0) or 0.0),
        "gate_failed": bool(src.get("gate_failed", False)),
        "flags": list(src.get("flags") or []),
        "pillars": dict(src.get("pillars") or {}),
        "metrics": flat,
        "detail_scope": "dev_detailed" if split == "dev" else "private_summary_only",
    }
    return sanitized


def _is_vector_pdf(pdf_path: Path, min_bytes: int = 5120) -> tuple[bool, str]:
    if not pdf_path.exists():
        return False, "missing_pdf"
    data = pdf_path.read_bytes()
    if len(data) < min_bytes:
        return False, f"pdf_too_small:{len(data)}<{min_bytes}"
    if not data.startswith(b"%PDF-"):
        return False, "invalid_pdf_header"
    # Lightweight structural check: real matplotlib/vector PDFs carry /Font, /Page, or drawing streams.
    if b"/Page" not in data:
        return False, "pdf_missing_page_obj"
    has_vector_hint = (b"/Font" in data) or (b"/FlateDecode" in data) or (b" BT" in data) or (b"\nBT" in data) or (b" l\n" in data) or (b" m\n" in data)
    if not has_vector_hint:
        return False, "non_vector_pdf"
    return True, "ok"


def _decode_png_fallback(data: bytes) -> tuple[int, int, tuple[float, float] | None, np.ndarray]:
    """Pure-stdlib + NumPy PNG parser (dimensions, pHYs DPI, grayscale float32 image)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid_png_signature")
    pos = 8
    w = h = bit_depth = color_type = 0
    interlace = 0
    dpi: tuple[float, float] | None = None
    idat_parts: list[bytes] = []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"pHYs" and len(chunk) == 9:
            px_u, py_u, unit = struct.unpack(">IIB", chunk)
            if unit == 1:
                dpi = (px_u * 0.0254, py_u * 0.0254)
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break
    if w <= 0 or h <= 0 or bit_depth != 8 or interlace != 0:
        raise ValueError(f"unsupported_png_format:{w}x{h},bd={bit_depth},interlace={interlace}")
    bpp_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in bpp_map:
        raise ValueError(f"unsupported_png_color_type:{color_type}")
    bpp = bpp_map[color_type]
    raw = zlib.decompress(b"".join(idat_parts))
    stride = w * bpp
    out = np.zeros((h, stride), dtype=np.uint8)
    for y in range(h):
        row_start = y * (stride + 1)
        filt = raw[row_start]
        cur = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=row_start + 1).copy()
        prev = out[y - 1] if y > 0 else np.zeros(stride, dtype=np.uint8)
        if filt == 0:
            out[y] = cur
        elif filt == 1:
            for i in range(bpp, stride):
                cur[i] = (int(cur[i]) + int(cur[i - bpp])) & 0xFF
            out[y] = cur
        elif filt == 2:
            out[y] = (cur.astype(np.uint16) + prev.astype(np.uint16)).astype(np.uint8)
        elif filt == 3:
            for i in range(stride):
                a = int(cur[i - bpp]) if i >= bpp else 0
                b = int(prev[i])
                cur[i] = (int(cur[i]) + ((a + b) >> 1)) & 0xFF
            out[y] = cur
        elif filt == 4:
            for i in range(stride):
                a = int(cur[i - bpp]) if i >= bpp else 0
                b = int(prev[i])
                c = int(prev[i - bpp]) if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (int(cur[i]) + pr) & 0xFF
            out[y] = cur
    img = out.reshape((h, w, bpp)).astype(np.float32)
    if bpp >= 3:
        gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    else:
        gray = img[:, :, 0]
    return w, h, dpi, gray


def _check_png_quality(
    png_path: Path,
    min_w: int = 1800,
    min_h: int = 900,
    min_dpi: int = 300,
    min_gray_std: float = 8.0,
    min_nonwhite_frac: float = 0.03,
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    meta: dict[str, Any] = {}
    if not png_path.exists():
        return False, ["missing_png"], meta
    try:
        try:
            from PIL import Image  # optional fast path

            with Image.open(png_path) as im:
                w, h = im.size
                dpi_info = im.info.get("dpi")
                dpi = (float(dpi_info[0]), float(dpi_info[1])) if dpi_info else None
                gray = np.asarray(im.convert("L"), dtype=np.float32)
        except ImportError:
            w, h, dpi, gray = _decode_png_fallback(png_path.read_bytes())

        meta["width_px"] = w
        meta["height_px"] = h
        if dpi is not None:
            dpi_x, dpi_y = dpi
            meta["dpi"] = [round(dpi_x, 1), round(dpi_y, 1)]
            if dpi_x < min_dpi - 1.0 or dpi_y < min_dpi - 1.0:
                reasons.append(f"low_dpi:{dpi_x:.1f}x{dpi_y:.1f}<{min_dpi}")
        else:
            meta["dpi"] = None
        if w < min_w or h < min_h:
            reasons.append(f"low_resolution:{w}x{h}<{min_w}x{min_h}")
        std_val = float(np.std(gray))
        nonwhite = float(np.mean(gray < 248.0))
        meta["gray_std"] = round(std_val, 3)
        meta["nonwhite_frac"] = round(nonwhite, 4)
        if std_val < min_gray_std or nonwhite < min_nonwhite_frac:
            reasons.append(f"blank_or_degenerate_figure:std={std_val:.2f},nonwhite={nonwhite:.3f}")
    except Exception as exc:
        return False, [f"png_read_error:{exc}"], meta
    return len(reasons) == 0, reasons, meta


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst)
    elif src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _chmod_readable_tree(root: Path) -> None:
    for dirpath, _, filenames in os.walk(root):
        dp = Path(dirpath)
        try:
            dp.chmod(dp.stat().st_mode | stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        except OSError:
            pass
        for fn in filenames:
            fp = dp / fn
            try:
                fp.chmod(fp.stat().st_mode | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            except OSError:
                pass


def validate_stage_figure(
    stage: str,
    plot_script: Path | str,
    predictions_dir: Path | str,
    verified_summary: dict[str, Any],
    contract: dict[str, Any] | None = None,
    keep_out_dir: Path | str | None = None,
    split: str = "dev",
    enable_qa_layers: bool = True,
    vlm_critic_report: dict[str, Any] | None = None,
    require_honesty_manifest: bool | None = None,
    require_layout_audit: bool | None = None,
) -> dict[str, Any]:
    """Run `plot_results.py` in isolation and verify L1-L4 quality + manifest reconciliation."""
    cfg = contract if contract is not None else load_contract()
    policy = cfg["global_figure_policy"]
    qa_cfg = policy.get("qa_layers") or {}
    track = cfg["tracks"][stage]
    fcfg = track["figure_contract"]

    req_honesty = bool(qa_cfg.get("l2_require_honesty_manifest", False)) if require_honesty_manifest is None else require_honesty_manifest
    req_layout = bool(qa_cfg.get("l3_require_layout_audit", False)) if require_layout_audit is None else require_layout_audit

    script_p = Path(plot_script).resolve()
    if not script_p.exists():
        return {
            "stage": stage,
            "figure_id": fcfg["figure_id"],
            "passed": False,
            "pub_ready": False,
            "penalty_pts": float(policy["missing_or_invalid_penalty_pts"]),
            "reasons": ["missing_plot_script"],
            "metrics_checked": {},
        }

    script_text = script_p.read_text(encoding="utf-8")
    ast_res = audit_script_ast(script_text)
    if ast_res.get("hard_violations"):
        return {
            "stage": stage,
            "figure_id": fcfg["figure_id"],
            "passed": False,
            "pub_ready": False,
            "penalty_pts": float(policy["missing_or_invalid_penalty_pts"]),
            "reasons": [f"plot_ast_blocked:{ast_res['hard_violations']}"],
            "metrics_checked": {},
        }

    # L2 static AST honesty check on plot script (blocks silent zero-imputation)
    l2_ast_report: dict[str, Any] | None = None
    if enable_qa_layers and qa_cfg.get("l2_block_silent_zero_imputation", True):
        l2_ast_report = audit_plot_honesty_ast(script_text)
        if not l2_ast_report["passed"]:
            return {
                "stage": stage,
                "figure_id": fcfg["figure_id"],
                "passed": False,
                "pub_ready": False,
                "penalty_pts": float(policy["missing_or_invalid_penalty_pts"]),
                "reasons": list(l2_ast_report["reasons"]),
                "qa_layers": {"L2_ast": l2_ast_report},
                "metrics_checked": {},
            }

    preds_p = Path(predictions_dir).resolve()
    if not preds_p.exists():
        return {
            "stage": stage,
            "figure_id": fcfg["figure_id"],
            "passed": False,
            "pub_ready": False,
            "penalty_pts": float(policy["missing_or_invalid_penalty_pts"]),
            "reasons": ["missing_predictions_dir"],
            "metrics_checked": {},
        }

    timeout_sec = int(policy["render_timeout_sec"])
    tol = float(policy["numeric_tolerance"])
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0

    with tempfile.TemporaryDirectory(prefix=f"fig_stage_{stage}_") as tmp_str:
        stage_root = Path(tmp_str)
        stage_script = stage_root / "plot_results.py"
        stage_preds = stage_root / "predictions"
        stage_summary = stage_root / "verified_summary.json"
        stage_out = stage_root / "out"
        stage_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(script_p, stage_script)

        # In private summary-only mode, do NOT pass individual prediction rows to plotting sandbox.
        if policy.get("figure_scope") == "dev_detailed_private_summary" and split == "private":
            stage_preds.mkdir(parents=True, exist_ok=True)
        else:
            _copy_if_exists(preds_p, stage_preds)

        stage_summary.write_text(json.dumps(verified_summary, indent=2, ensure_ascii=False), encoding="utf-8")

        if is_root:
            _chmod_readable_tree(stage_root)
            stage_root.chmod(0o755)
            stage_out.chmod(0o777)

        mpl_cache = stage_out
        if not is_root:
            host_mpl = Path(os.environ.get("MPLCONFIGDIR") or (Path.home() / ".matplotlib"))
            if host_mpl.exists():
                mpl_cache = host_mpl
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(stage_out),
            "TMPDIR": str(stage_out),
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(mpl_cache),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
        }
        if not is_root:
            import site

            user_base = site.getuserbase()
            if user_base:
                env["PYTHONUSERBASE"] = user_base
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": timeout_sec,
            "env": env,
            "cwd": str(stage_out),
            "check": False,
        }
        if is_root:
            kwargs["user"] = "nobody"

        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(stage_script),
                    "--stage",
                    stage,
                    "--predictions-dir",
                    str(stage_preds),
                    "--verified-summary",
                    str(stage_summary),
                    "--out-dir",
                    str(stage_out),
                ],
                **kwargs,
            )
        except subprocess.TimeoutExpired:
            return {
                "stage": stage,
                "figure_id": fcfg["figure_id"],
                "passed": False,
                "pub_ready": False,
                "penalty_pts": float(policy["missing_or_invalid_penalty_pts"]),
                "reasons": [f"plot_timeout>{timeout_sec}s"],
                "metrics_checked": {},
            }

        if proc.returncode != 0:
            return {
                "stage": stage,
                "figure_id": fcfg["figure_id"],
                "passed": False,
                "pub_ready": False,
                "penalty_pts": float(policy["missing_or_invalid_penalty_pts"]),
                "reasons": [f"plot_rc={proc.returncode}:{(proc.stderr or proc.stdout)[-300:]}"],
                "metrics_checked": {},
            }

        stem = fcfg["output_stem"]
        pdf_path = stage_out / f"{stem}.pdf"
        png_path = stage_out / f"{stem}.png"
        manifest_path = stage_out / fcfg["manifest_path"]

        reasons: list[str] = []
        pdf_ok, pdf_msg = _is_vector_pdf(pdf_path, min_bytes=int(policy["pdf_min_bytes"]))
        if not pdf_ok:
            reasons.append(pdf_msg)

        png_ok, png_reasons, png_meta = _check_png_quality(
            png_path,
            min_w=int(policy["png_min_width_px"]),
            min_h=int(policy["png_min_height_px"]),
            min_dpi=int(policy["png_min_dpi"]),
            min_gray_std=float(policy["png_min_gray_std"]),
            min_nonwhite_frac=float(policy["png_min_nonwhite_frac"]),
        )
        if not png_ok:
            reasons.extend(png_reasons)

        checked: dict[str, Any] = {}
        manifest_obj: dict[str, Any] = {}
        official_metrics = _flatten_numeric_metrics(verified_summary.get("metrics", verified_summary))
        if not manifest_path.exists():
            reasons.append("missing_figure_data_manifest")
        else:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict):
                    manifest_obj = manifest
                man_metrics = manifest.get("metrics", manifest) if isinstance(manifest, dict) else {}
                for mk in fcfg["required_metrics_in_manifest"]:
                    if mk not in official_metrics:
                        # Metric not produced on this split (e.g., optional/absent assay); record explicitly.
                        checked[mk] = {"status": "skipped_absent_in_official"}
                        continue
                    off_v = float(official_metrics[mk])
                    if mk not in man_metrics or isinstance(man_metrics[mk], bool):
                        reasons.append(f"manifest_missing_metric:{mk}")
                        checked[mk] = {"status": "missing", "official": off_v}
                        continue
                    try:
                        fig_v = float(man_metrics[mk])
                    except (TypeError, ValueError):
                        reasons.append(f"manifest_non_numeric:{mk}")
                        checked[mk] = {"status": "invalid", "official": off_v}
                        continue
                    diff = abs(fig_v - off_v)
                    if not math.isfinite(fig_v) or diff > tol:
                        reasons.append(f"figure_metric_mismatch:{mk}:fig={fig_v},off={off_v},diff={diff:.6g}")
                        checked[mk] = {"status": "mismatch", "fig": fig_v, "official": off_v, "diff": diff}
                    else:
                        checked[mk] = {"status": "ok", "fig": fig_v, "official": off_v, "diff": diff}
            except Exception as exc:
                reasons.append(f"manifest_parse_error:{exc}")

        qa_reports: dict[str, Any] = {}
        if l2_ast_report is not None:
            qa_reports["L2_ast"] = l2_ast_report

        if enable_qa_layers:
            if qa_cfg.get("l1_audit_figure_enabled", True) and png_path.exists():
                l1_rep = audit_l1_visual_engineering(
                    png_path,
                    max_mean_sat=float(qa_cfg.get("l1_max_mean_sat", 0.58)),
                    min_mean_val=float(qa_cfg.get("l1_min_mean_val", 0.55)),
                    max_margin_pct=float(qa_cfg.get("l1_max_margin_pct", 12.0)),
                    block_red_green_collision=bool(qa_cfg.get("l1_block_red_green_collision", True)),
                )
                qa_reports["L1"] = l1_rep
                if not l1_rep["passed"]:
                    reasons.extend(l1_rep["reasons"])

            l2_man_rep = audit_honesty_manifest(manifest_obj, require=req_honesty)
            qa_reports["L2_manifest"] = l2_man_rep
            if not l2_man_rep["passed"]:
                reasons.extend(l2_man_rep["reasons"])

            if qa_cfg.get("l3_check_bio_truth_and_labels", True):
                l3_rep = audit_l3_bio_truth_and_layout(
                    manifest=manifest_obj,
                    require_layout_audit=req_layout,
                )
                qa_reports["L3"] = l3_rep
                if not l3_rep["passed"]:
                    reasons.extend(l3_rep["reasons"])

        sidecar_score: float | None = None
        if vlm_critic_report is not None:
            ok_c, c_errs = validate_critic_report(vlm_critic_report)
            qa_reports["L4"] = {"valid_schema": ok_c, "errors": c_errs, "report": vlm_critic_report}
            if ok_c:
                sidecar_score = float(vlm_critic_report["score_0_10"])
            else:
                reasons.extend(c_errs)

        if keep_out_dir is not None and (pdf_path.exists() or png_path.exists()):
            dest = Path(keep_out_dir)
            dest.mkdir(parents=True, exist_ok=True)
            for rel in (f"{stem}.pdf", f"{stem}.png", f"{stem}.svg", fcfg["manifest_path"]):
                sp = stage_out / rel
                if sp.exists():
                    dp = dest / rel
                    dp.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sp, dp)

    passed = len(reasons) == 0
    return {
        "stage": stage,
        "figure_id": fcfg["figure_id"],
        "split": split,
        "passed": passed,
        "pub_ready": passed,
        "penalty_pts": 0.0 if passed else float(policy["missing_or_invalid_penalty_pts"]),
        "aesthetic_sidecar_score": sidecar_score,
        "aesthetic_sidecar_max_pts": float(policy["aesthetic_sidecar_max_pts"]),
        "png_meta": png_meta,
        "qa_layers": qa_reports,
        "reasons": reasons,
        "metrics_checked": checked,
    }
