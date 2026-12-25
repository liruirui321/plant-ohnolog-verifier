#!/usr/bin/env python3
"""Local HTTP Competition Arena Server (Pure Python stdlib, port 8787)."""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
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
    if s_clean not in ("S1", "S2", "S3"):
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
    if s_clean not in ("S1", "S2", "S3"):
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
