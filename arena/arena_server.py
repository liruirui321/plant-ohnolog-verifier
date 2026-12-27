#!/usr/bin/env python3
"""Local HTTP Competition Arena Server (Pure Python stdlib, port 8787)."""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import subprocess
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from arena_core import (
    ARENA_DIR,
    CURRENT_SEASON,
    PROJECT_ROOT,
    SUBMISSIONS_DIR,
    TASKS,
    create_submission_record,
    execute_submission,
    get_conn,
    init_db,
)
from solver_explainer import explain_submission

_SUB_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_GENE_SPECIES_RE = re.compile(r"^[a-z_]{3,40}$")
_GENE_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
GENE_CACHE_DIR = ARENA_DIR / "gene_explorer_cache"
GENE_FIGS_DIR = GENE_CACHE_DIR / "figs"
GENE_DETAILS_DIR = GENE_CACHE_DIR / "details"
SYS_PY_MPL = "/usr/bin/python3"

_GENE_CAT_LOCK = threading.Lock()
_GENE_CAT_CACHE: tuple[float, dict[str, Any]] | None = None
_GENE_DETAIL_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_MC_ANN_SERVER_CACHE: tuple[float, dict[str, Any]] | None = None
_GENE_FIG_LOCKS_GUARD = threading.Lock()
_GENE_FIG_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def _attach_metacell_atlas(species: str, rec: dict[str, Any]) -> dict[str, Any]:
    global _MC_ANN_SERVER_CACHE
    ap = GENE_CACHE_DIR / "metacell_annotations.json"
    if not ap.exists():
        return rec
    mtime = ap.stat().st_mtime
    with _GENE_CAT_LOCK:
        if _MC_ANN_SERVER_CACHE is None or _MC_ANN_SERVER_CACHE[0] != mtime:
            _MC_ANN_SERVER_CACHE = (mtime, json.loads(ap.read_text(encoding="utf-8")))
        ann = _MC_ANN_SERVER_CACHE[1].get(species)
    if not ann:
        return rec
    out = dict(rec)
    mc_expr = rec.get("metacell_expr") or []
    mcs = ann.get("metacells") or []
    top_groups: list[dict[str, Any]] = []
    if len(mc_expr) == 50 and len(mcs) == 50:
        g_stats: dict[str, dict[str, Any]] = {}
        for m_info, val in zip(mcs, mc_expr):
            if float(val or 0.0) <= 0.0:
                continue
            gzh = str(m_info.get("group_zh") or m_info.get("group") or "")
            gs = g_stats.setdefault(gzh, {"zh": gzh, "active": 0, "sum_expr": 0.0})
            gs["active"] += 1
            gs["sum_expr"] += float(val)
        top_groups = sorted(
            [
                {"zh": v["zh"], "active": v["active"], "mean_expr": round(v["sum_expr"] / max(v["active"], 1), 2)}
                for v in g_stats.values()
            ],
            key=lambda x: (-x["active"], -x["mean_expr"]),
        )[:3]
    out["metacell_atlas"] = {
        "organ_zh": ann.get("organ_zh"),
        "atlas_id": ann.get("atlas_id"),
        "top_groups": top_groups,
    }
    return out


def _get_gene_fig_lock(species: str, gene_key: str) -> threading.Lock:
    key = (species, gene_key)
    with _GENE_FIG_LOCKS_GUARD:
        lk = _GENE_FIG_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _GENE_FIG_LOCKS[key] = lk
        return lk


def _load_gene_catalog() -> dict[str, Any]:
    global _GENE_CAT_CACHE
    cat_path = GENE_CACHE_DIR / "catalog.json"
    if not cat_path.exists():
        return {"ready": False, "species_meta": {}, "species_counts": {}, "total_genes": 0, "genes": []}
    mtime = cat_path.stat().st_mtime
    with _GENE_CAT_LOCK:
        if _GENE_CAT_CACHE is None or _GENE_CAT_CACHE[0] != mtime:
            data = json.loads(cat_path.read_text(encoding="utf-8"))
            data["ready"] = True
            _GENE_CAT_CACHE = (mtime, data)
        return _GENE_CAT_CACHE[1]


def _load_gene_detail_record(species: str, gene_key: str) -> dict[str, Any] | None:
    dp = (GENE_DETAILS_DIR / f"{species}.json").resolve()
    if not str(dp).startswith(str(GENE_DETAILS_DIR.resolve())) or not dp.exists():
        return None
    mtime = dp.stat().st_mtime
    with _GENE_CAT_LOCK:
        cached = _GENE_DETAIL_CACHE.get(species)
        if cached is None or cached[0] != mtime:
            data = json.loads(dp.read_text(encoding="utf-8"))
            _GENE_DETAIL_CACHE[species] = (mtime, data)
        else:
            data = cached[1]
    return data.get(gene_key)


def _render_gene_figure_ondemand(species: str, gene_key: str, force: bool = False) -> Path | None:
    out_dir = (GENE_FIGS_DIR / species).resolve()
    if not str(out_dir).startswith(str(GENE_FIGS_DIR.resolve())):
        return None
    png_path = out_dir / f"{gene_key}.png"
    if png_path.exists() and not force:
        return png_path
    lk = _get_gene_fig_lock(species, gene_key)
    with lk:
        if png_path.exists() and not force:
            return png_path
        plotter = ARENA_DIR / "gene_explorer_plotter.py"
        if not plotter.exists():
            return None
        py_exe = SYS_PY_MPL if Path(SYS_PY_MPL).exists() else "python3"
        cmd = [py_exe, str(plotter), "--species", species, "--gene-id", gene_key]
        if force:
            cmd.append("--force")
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=45)
        if proc.returncode != 0 or not png_path.exists():
            return None
        return png_path


def parse_row(r: Any) -> dict[str, Any]:
    d = dict(r)
    for k, out_k in [
        ("flags_json", "flags"),
        ("pillars_json", "pillars"),
        ("raw_report_json", "raw_report"),
        ("review_json", "review"),
    ]:
        try:
            d[out_k] = json.loads(d.pop(k) or ("[]" if out_k == "flags" else "{}"))
        except Exception:
            d[out_k] = [] if out_k == "flags" else {}
    d["gate_failed"] = bool(d.get("gate_failed"))
    return d


REFERENCE_AGENTS = {"official-baseline", "blind-solver-ref", "agront-1b-ref"}


def is_reference_row(r: dict[str, Any]) -> bool:
    return (r.get("agent_name") or "").strip() in REFERENCE_AGENTS


def competitor_key(r: dict[str, Any]) -> str:
    md = (r.get("model_name") or "").strip()
    if md and md.lower() not in ("unspecified", "baseline"):
        return md
    return (r.get("agent_name") or "local-agent").strip()


def build_overview(season: str = CURRENT_SEASON) -> dict[str, Any]:
    s_clean = (season or CURRENT_SEASON).strip().upper()
    if s_clean not in ("S1", "S2", "S3", "S4"):
        s_clean = CURRENT_SEASON
    with get_conn() as conn:
        rows = [
            parse_row(r)
            for r in conn.execute(
                "SELECT * FROM submissions WHERE COALESCE(season, 'S1') = ? ORDER BY created_at ASC, rowid ASC",
                (s_clean,),
            ).fetchall()
        ]
    rows = [r for r in rows if not is_reference_row(r)]

    task_summaries: list[dict[str, Any]] = []
    running_count = 0
    for tid, meta in TASKS.items():
        t_rows = [r for r in rows if r["task_id"] == tid]
        done_rows = [r for r in t_rows if r["status"] == "done" and r["score_100"] is not None]
        run_rows = [r for r in t_rows if r["status"] == "running"]
        running_count += len(run_rows)
        best = max(done_rows, key=lambda x: x["score_100"]) if done_rows else None
        latest = t_rows[-1] if t_rows else None
        agents = sorted({competitor_key(r) for r in t_rows})
        task_summaries.append(
            {
                **meta,
                "submission_count": len(t_rows),
                "done_count": len(done_rows),
                "running_count": len(run_rows),
                "agent_count": len(agents),
                "best_score": best["score_100"] if best else None,
                "best_agent": competitor_key(best) if best else None,
                "leader_model": competitor_key(best) if best else None,
                "last_submitted_at": latest["created_at"] if latest else None,
            }
        )

    return {
        "season": s_clean,
        "tasks": task_summaries,
        "total_submissions": len(rows),
        "running_count": running_count,
    }


def build_task_detail(task_id: str, season: str = CURRENT_SEASON) -> dict[str, Any]:
    if task_id not in TASKS:
        raise KeyError(task_id)
    s_clean = (season or CURRENT_SEASON).strip().upper()
    if s_clean not in ("S1", "S2", "S3", "S4"):
        s_clean = CURRENT_SEASON
    with get_conn() as conn:
        rows = [
            parse_row(r)
            for r in conn.execute(
                "SELECT * FROM submissions WHERE task_id = ? AND COALESCE(season, 'S1') = ? ORDER BY created_at ASC, rowid ASC",
                (task_id, s_clean),
            ).fetchall()
        ]
    rows = [r for r in rows if not is_reference_row(r)]

    # Group by (agent_name · model_name) so different models get independent curves & deltas
    round_counter: dict[str, int] = {}
    prev_score_by_comp: dict[str, float] = {}
    for r in rows:
        comp = competitor_key(r)
        round_counter[comp] = round_counter.get(comp, 0) + 1
        r["competitor"] = comp
        r["model_round"] = round_counter[comp]
        if r["status"] == "done" and r["score_100"] is not None:
            if comp in prev_score_by_comp:
                r["delta_prev"] = round(r["score_100"] - prev_score_by_comp[comp], 2)
            else:
                r["delta_prev"] = None
            prev_score_by_comp[comp] = r["score_100"]
        else:
            r["delta_prev"] = None

    # Build Leaderboard per competitor (agent · model)
    by_comp: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_comp.setdefault(r["competitor"], []).append(r)

    # Attach plain-Chinese structured explainer + S4 figure/QA metadata per submission
    for r in rows:
        r["explainer"] = explain_submission(
            task_id=task_id,
            script_path=r.get("script_path") or "",
            model_name=competitor_key(r),
            score_100=r.get("score_100"),
            pillars=r.get("pillars") or {},
            gate_failed=bool(r.get("gate_failed")),
            flags=r.get("flags") or [],
            note=r.get("note") or "",
        )
        fig_dir = SUBMISSIONS_DIR / r["id"]
        fig_path = fig_dir / "figure_s4.png"
        qa_path = fig_dir / "figure_qa.json"
        r["has_figure"] = fig_path.exists()
        r["figure_url"] = f"/api/submissions/{r['id']}/figure" if r["has_figure"] else None
        if qa_path.exists():
            try:
                r["figure_qa"] = json.loads(qa_path.read_text(encoding="utf-8"))
            except Exception:
                r["figure_qa"] = None
        else:
            r["figure_qa"] = None
        bio_path = fig_dir / "figure_bio.png"
        bio_qa_path = fig_dir / "bio_qa.json"
        r["has_bio_figure"] = bio_path.exists()
        r["bio_figure_url"] = f"/api/submissions/{r['id']}/bio-figure" if r["has_bio_figure"] else None
        if bio_qa_path.exists():
            try:
                r["bio_qa"] = json.loads(bio_qa_path.read_text(encoding="utf-8"))
            except Exception:
                r["bio_qa"] = None
        else:
            r["bio_qa"] = None

    leaderboard: list[dict[str, Any]] = []
    for comp, a_rows in by_comp.items():
        done = [x for x in a_rows if x["status"] == "done" and x["score_100"] is not None]
        best = max(done, key=lambda x: x["score_100"]) if done else None
        first_score = done[0]["score_100"] if done else None
        latest = a_rows[-1]
        leaderboard.append(
            {
                "agent_name": latest["agent_name"],
                "competitor": comp,
                "best_model": comp,
                "best_submission_id": best["id"] if best else latest["id"],
                "models_used": sorted({x.get("model_name") for x in a_rows if x.get("model_name")}),
                "submissions": len(a_rows),
                "best_score": best["score_100"] if best else None,
                "best_round": best["model_round"] if best else None,
                "latest_score": done[-1]["score_100"] if done else None,
                "gain_total": round(best["score_100"] - first_score, 2) if (best and first_score is not None and len(done) > 1) else None,
                "running": any(x["status"] == "running" for x in a_rows),
                "last_submitted_at": latest["created_at"],
                "gate_ok": not best["gate_failed"] if best else True,
            }
        )
    leaderboard.sort(key=lambda x: (x["best_score"] is not None, x["best_score"] or -1.0), reverse=True)

    # Series for iteration curve (each competitor's done submissions indexed 1..N)
    series: dict[str, list[dict[str, Any]]] = {}
    for comp, a_rows in by_comp.items():
        pts = [
            {
                "id": x["id"],
                "round_num": x["model_round"],
                "global_round": x["round_num"],
                "model_name": x.get("model_name") or "",
                "score_100": x["score_100"],
                "delta_prev": x["delta_prev"],
                "created_at": x["created_at"],
                "note": x["note"],
                "gate_failed": x["gate_failed"],
            }
            for x in a_rows
            if x["status"] == "done" and x["score_100"] is not None
        ]
        if pts:
            series[comp] = pts

    return {
        "season": s_clean,
        "task": TASKS[task_id],
        "leaderboard": leaderboard,
        "series": series,
        "submissions": list(reversed(rows)),  # newest first for log table
    }


def _run_in_bg(sub_id: str) -> None:
    try:
        execute_submission(sub_id)
    except Exception:
        pass


class ArenaHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal quiet and clean
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        ctype, _ = mimetypes.guess_type(str(path))
        if path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_file(ARENA_DIR / "arena_ui.html")
            return
        if path == "/visualizer":
            self._send_file(PROJECT_ROOT / "verifier_visualizer.html")
            return
        if path.startswith("/figures/"):
            rel = path.lstrip("/")
            target = (PROJECT_ROOT / rel).resolve()
            if str(target).startswith(str((PROJECT_ROOT / "figures").resolve())):
                self._send_file(target)
                return
            self.send_error(403, "Forbidden")
            return
        if path == "/api/overview":
            season = (qs.get("season") or [CURRENT_SEASON])[0]
            self._send_json(build_overview(season))
            return
        if path == "/api/submissions":
            tid = (qs.get("task_id") or ["aim1"])[0]
            season = (qs.get("season") or [CURRENT_SEASON])[0]
            try:
                self._send_json(build_task_detail(tid, season))
            except KeyError:
                self._send_json({"error": f"Unknown task_id: {tid}"}, status=400)
            return
        if path == "/api/genes/catalog":
            cat = _load_gene_catalog()
            sp_filter = (qs.get("species") or ["all"])[0].strip().lower()
            q = (qs.get("q") or [""])[0].strip().lower()
            flt = (qs.get("filter") or ["all"])[0].strip().lower()
            try:
                offset = max(0, int((qs.get("offset") or ["0"])[0]))
                limit = max(1, min(500, int((qs.get("limit") or ["120"])[0])))
            except ValueError:
                offset, limit = 0, 120

            genes = cat.get("genes", [])
            if sp_filter and sp_filter != "all":
                genes = [g for g in genes if g.get("species") == sp_filter]
            else:
                genes = sorted(
                    genes,
                    key=lambda g: (
                        0 if g.get("has_wetlab_crispr") else 1,
                        0 if g.get("is_star") else 1,
                        0 if g.get("aim1_gene_id") else 1,
                        0 if g.get("dup_mode") == "WGD Ohnolog" else 1,
                        -((g.get("max_cre_score") or 0.0) + (g.get("max_gazing_score") or 0.0)),
                    ),
                )
            if flt == "star":
                genes = [g for g in genes if g.get("is_star")]
            elif flt == "crispr":
                genes = [g for g in genes if g.get("has_wetlab_crispr")]
            elif flt == "wgd":
                genes = [g for g in genes if g.get("dup_mode") == "WGD Ohnolog"]
            elif flt == "full3":
                genes = [g for g in genes if int(g.get("aim_coverage") or 0) >= 3]
            if q:
                genes = [
                    g for g in genes
                    if q in (g.get("display_name") or "").lower()
                    or q in (g.get("symbol") or "").lower()
                    or q in (g.get("gene_key") or "").lower()
                    or q in (g.get("locus_id") or "").lower()
                    or q in (g.get("aim1_gene_id") or "").lower()
                    or q in (g.get("trait_family") or "").lower()
                ]
            total_filtered = len(genes)
            items = genes[offset : offset + limit]
            self._send_json(
                {
                    "ready": bool(cat.get("ready")),
                    "built_at": cat.get("built_at"),
                    "species_meta": cat.get("species_meta", {}),
                    "species_counts": cat.get("species_counts", {}),
                    "total_genes": int(cat.get("total_genes") or 0),
                    "total_filtered": total_filtered,
                    "offset": offset,
                    "limit": limit,
                    "items": items,
                }
            )
            return
        if path.startswith("/api/genes/") and (path.endswith("/detail") or path.endswith("/figure")):
            parts = path.split("/")
            # ['', 'api', 'genes', '<species>', '<gene_key>', 'detail'|'figure']
            if len(parts) == 6 and _GENE_SPECIES_RE.match(parts[3]) and _GENE_KEY_RE.match(parts[4]):
                sp, gkey, action = parts[3], parts[4], parts[5]
                if action == "detail":
                    rec = _load_gene_detail_record(sp, gkey)
                    if rec is None:
                        self._send_json({"error": "Gene not found"}, status=404)
                        return
                    self._send_json(_attach_metacell_atlas(sp, rec))
                    return
                if action == "figure":
                    force = (qs.get("refresh") or ["0"])[0] == "1"
                    try:
                        png_path = _render_gene_figure_ondemand(sp, gkey, force=force)
                    except subprocess.TimeoutExpired:
                        self._send_json({"error": "Figure render timed out"}, status=504)
                        return
                    if png_path is None or not png_path.exists():
                        self.send_error(404, "Gene figure not found")
                        return
                    data = png_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "public, max-age=300")
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_error(404, "Invalid gene route")
            return
        if path.startswith("/api/submissions/") and path.endswith("/bio-figure"):
            parts = path.split("/")
            if len(parts) == 5 and _SUB_ID_RE.match(parts[3]):
                sub_id = parts[3]
                target = (SUBMISSIONS_DIR / sub_id / "figure_bio.png").resolve()
                if str(target).startswith(str(SUBMISSIONS_DIR.resolve())) and target.exists():
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_error(404, "Biological figure not found")
            return
        if path.startswith("/api/submissions/") and path.endswith("/figure"):
            parts = path.split("/")
            # ['', 'api', 'submissions', '<sub_id>', 'figure']
            if len(parts) == 5 and _SUB_ID_RE.match(parts[3]):
                sub_id = parts[3]
                target = (SUBMISSIONS_DIR / sub_id / "figure_s4.png").resolve()
                if str(target).startswith(str(SUBMISSIONS_DIR.resolve())) and target.exists():
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_error(404, "Figure not found")
            return
        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/submit":
            self.send_error(404, "Not found")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
            return

        task_id = str(body.get("task_id", "")).strip()
        season = str(body.get("season", CURRENT_SEASON)).strip().upper()
        agent_name = str(body.get("agent_name", "local-agent")).strip()
        model_name = str(body.get("model_name", "")).strip()
        script_path = body.get("script_path")
        script_code = body.get("script_code")
        note = str(body.get("note", "")).strip()
        sync = bool(body.get("sync", False))

        try:
            rec = create_submission_record(
                task_id=task_id,
                agent_name=agent_name,
                script_source_path=script_path,
                script_code=script_code,
                note=note,
                model_name=model_name,
                season=season,
            )
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)
            return

        if sync:
            res = execute_submission(rec["id"])
            self._send_json(parse_row(res), status=200)
        else:
            t = threading.Thread(target=_run_in_bg, args=(rec["id"],), daemon=True)
            t.start()
            self._send_json({"status": "running", **rec}, status=202)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Local Plant Ohnolog Competition Arena")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    init_db()
    server = ThreadingHTTPServer((args.host, args.port), ArenaHandler)
    print(f"Plant Ohnolog Local Competition Arena running at http://{args.host}:{args.port}", flush=True)
    print(f"Verifier Visualizer also available at http://{args.host}:{args.port}/visualizer", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Arena server.")
        server.server_close()


if __name__ == "__main__":
    main()
