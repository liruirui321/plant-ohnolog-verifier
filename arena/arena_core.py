"""Core SQLite storage and official verifier runner for the Local Agent Competition Arena."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from adversarial_reviewer import review_submission

ARENA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ARENA_DIR.parent
DB_PATH = ARENA_DIR / "arena.db"
SUBMISSIONS_DIR = ARENA_DIR / "submissions"

CURRENT_SEASON = "S3"

TASKS: dict[str, dict[str, Any]] = {
    "aim1": {
        "task_id": "aim1",
        "code": "Aim 1",
        "title": "全基因组 WGD 断代与 6 物种三分类",
        "subtitle": "S3-v9 · 对应计划 Aim 1：28 真实植物 + 3 碎片草图 + PanPlant selml 去偏 + 50%未标注复合体三分类",
        "harbor_dir": "tasks/plant-wgd-event-dating-v4",
        "baseline_score": 65.04,
        "target_score": 90.0,
        "timeout_sec": 4200,
        "pillars": [
            {"key": "P1", "name": "P1 共线性 Ohnolog", "max": 25},
            {"key": "P2", "name": "P2 WGD 绝对断代", "max": 25},
            {"key": "P3", "name": "P3 姐妹拓扑定先后", "max": 25},
            {"key": "P4", "name": "P4 SSD/剂量+6物种三分类", "max": 15},
            {"key": "P5", "name": "P5 反捷径打乱闸门", "max": 10},
        ],
    },
    "aim2": {
        "task_id": "aim2",
        "code": "Aim 2",
        "title": "30 kb 裸 DNA 闭卷开关与 TE 创新",
        "subtitle": "S3-v9 · 4/4训练+6/6盲测姐妹序列 · 对应计划2A：闭卷 6 物种 + 320 去偏基序 + P5 序列特异性 F1 增益",
        "harbor_dir": "tasks/plant-ohnolog-locus-fasta-v6-s3",
        "baseline_score": 44.30,
        "target_score": 78.0,
        "timeout_sec": 2400,
        "pillars": [
            {"key": "P1", "name": "P1 跨枝 CRE/暗开关", "max": 25},
            {"key": "P2", "name": "P2 未见物种纯 DNA", "max": 20},
            {"key": "P3", "name": "P3 闭卷 1-to-1 3D 环", "max": 20},
            {"key": "P4", "name": "P4 跨种活 TE-CRE", "max": 20},
            {"key": "P5", "name": "P5 双枝 50bp 闸门", "max": 15},
        ],
    },
    "aim3": {
        "task_id": "aim3",
        "code": "Aim 3",
        "title": "功能变异 (3A) 与 CRISPR 三分区 (3B)",
        "subtitle": "S3-v9 · 对应研究计划目标 3：Track 3A 全基因组 caQTL/MPRA/eQTL + Track 3B 裸看假说与 29 基因座真 CRISPR 三分区",
        "harbor_dir": "tasks/plant-cre-variant-effect-v3-s3",
        "baseline_score": 48.0,
        "target_score": 76.0,
        "timeout_sec": 4200,
        "pillars": [
            {"key": "P1", "name": "P1 3A·去LD caQTL+TE-6", "max": 20},
            {"key": "P2", "name": "P2 3A·MPRA+跨种eQTL", "max": 20},
            {"key": "P3", "name": "P3 3B·裸看+活TE+剂量锁", "max": 20},
            {"key": "P4", "name": "P4 3B·29基因座CRISPR三分区", "max": 25},
            {"key": "P5", "name": "P5 双轨防作弊硬闸门", "max": 15},
        ],
    },
}


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_conn() -> sqlite3.Connection:
    ARENA_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                season TEXT DEFAULT 'S1',
                agent_name TEXT NOT NULL,
                model_name TEXT DEFAULT '',
                round_num INTEGER NOT NULL,
                note TEXT DEFAULT '',
                script_path TEXT DEFAULT '',
                status TEXT NOT NULL,
                score_100 REAL,
                gate_failed INTEGER DEFAULT 0,
                flags_json TEXT DEFAULT '[]',
                pillars_json TEXT DEFAULT '{}',
                raw_report_json TEXT DEFAULT '{}',
                error_msg TEXT DEFAULT '',
                duration_sec REAL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                finished_at TEXT DEFAULT ''
            )
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(submissions)").fetchall()}
        if "model_name" not in cols:
            conn.execute("ALTER TABLE submissions ADD COLUMN model_name TEXT DEFAULT ''")
        if "review_json" not in cols:
            conn.execute("ALTER TABLE submissions ADD COLUMN review_json TEXT DEFAULT '{}'")
        if "season" not in cols:
            conn.execute("ALTER TABLE submissions ADD COLUMN season TEXT DEFAULT 'S1'")
            conn.execute("UPDATE submissions SET season = 'S1' WHERE season IS NULL OR season = ''")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sub_task_created ON submissions(task_id, created_at)"
        )
        # Reap stale zombie 'running' jobs older than 30 minutes (e.g. after crash/restart)
        conn.execute(
            """
            UPDATE submissions
            SET status = 'failed',
                error_msg = CASE WHEN COALESCE(error_msg, '') = '' THEN 'Stale running job recovered on startup (>30m)' ELSE error_msg END,
                finished_at = CASE WHEN COALESCE(finished_at, '') = '' THEN ? ELSE finished_at END
            WHERE status = 'running'
              AND datetime(created_at) < datetime('now', 'localtime', '-30 minutes')
            """,
            (now_iso(),),
        )
        conn.commit()
        seed_reference_baselines(conn)
        backfill_reviews(conn)


def seed_reference_baselines(conn: sqlite3.Connection) -> None:
    count = conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
    if count > 0:
        return
    seeds = [
        (
            "seed_aim1_base",
            "aim1",
            "official-baseline",
            1,
            "官方参考基线（全基因组共线性 + Ks 混合模型）",
            "solutions/solve_wgd_dating_v2_baseline.py",
            "done",
            78.17,
            0,
            "[]",
            json.dumps({"P1": 21.8, "P2": 18.4, "P3": 19.6, "P4": 10.2, "P5": 8.17}),
            json.dumps({"source": "verified_reference_baseline", "score_100": 78.17}),
            "",
            18.4,
            "2026-12-16 22:15:00",
            "2026-12-16 22:15:18",
        ),
        (
            "seed_aim1_blind",
            "aim1",
            "blind-solver-ref",
            1,
            "独立盲测求解器（三边测速 + 共线性块精修，4/4 闸门全过）",
            "tasks/plant-wgd-event-dating-v2/instruction.md",
            "done",
            88.92,
            0,
            "[]",
            json.dumps({"P1": 23.5, "P2": 21.8, "P3": 21.9, "P4": 12.22, "P5": 9.5}),
            json.dumps({"source": "verified_blind_run", "score_100": 88.92}),
            "",
            24.1,
            "2026-12-17 01:40:00",
            "2026-12-17 01:40:24",
        ),
        (
            "seed_aim2_base",
            "aim2",
            "official-baseline",
            1,
            "纯 DNA k-mer + 姐妹比对参考基线（4 未见物种零样本）",
            "tasks/plant-ohnolog-locus-fasta-v5/solution/solve.sh",
            "done",
            68.50,
            0,
            "[]",
            json.dumps({"P1": 16.5, "P2": 14.8, "P3": 13.7, "P4": 10.0, "P5": 13.5}),
            json.dumps({"source": "verified_reference_baseline", "score_100": 68.50}),
            "",
            41.2,
            "2026-12-17 18:25:00",
            "2026-12-17 18:25:41",
        ),
        (
            "seed_aim2_agront",
            "aim2",
            "agront-1b-ref",
            1,
            "AgroNT-1B 零样本 DNA 基础模型（杨树 0.83 / 玉米 0.80 / 葡萄 0.78 / 番茄 0.71）",
            "tasks/plant-ohnolog-locus-fasta-v5/instruction.md",
            "done",
            79.50,
            0,
            "[]",
            json.dumps({"P1": 19.6, "P2": 18.2, "P3": 15.8, "P4": 11.4, "P5": 14.5}),
            json.dumps({"source": "verified_agront1b_run", "score_100": 79.50}),
            "",
            128.0,
            "2026-12-17 19:10:00",
            "2026-12-17 19:12:08",
        ),
        (
            "seed_aim3_v2_cpu",
            "aim3",
            "official-baseline",
            1,
            "v2 纯 CPU 基线（805 JASPAR ΔPWM × 10 维多组学上下文，Top-10% 精度 53.2%）",
            "baselines/cre_vep_v2_baseline.py",
            "done",
            34.79,
            0,
            "[]",
            json.dumps({"P1": 4.2, "P2": 5.8, "P3": 7.9, "P4": 1.89, "P5": 15.0}),
            json.dumps(
                {
                    "source": "full_genome_runs/vep_v2_baseline_report.json",
                    "score_100": 34.79,
                    "strong_top10_precision": 0.5319,
                    "swap_antisymmetry_corr": 1.0,
                }
            ),
            "",
            36.5,
            "2026-12-17 22:28:00",
            "2026-12-17 22:28:36",
        ),
    ]
    conn.executemany(
        """
        INSERT INTO submissions (
            id, task_id, agent_name, round_num, note, script_path, status,
            score_100, gate_failed, flags_json, pillars_json, raw_report_json,
            error_msg, duration_sec, created_at, finished_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        seeds,
    )
    conn.commit()


def backfill_reviews(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        "SELECT id, task_id, script_path, status, score_100, gate_failed, flags_json, pillars_json, duration_sec, review_json FROM submissions"
    ).fetchall()
    for r in rows:
        rj = r["review_json"] or "{}"
        if len(rj) > 10 and "verdict" in rj:
            continue
        sp = (PROJECT_ROOT / r["script_path"]) if r["script_path"] else None
        flags = json.loads(r["flags_json"] or "[]")
        pillars = json.loads(r["pillars_json"] or "{}")
        rev = review_submission(
            task_id=r["task_id"],
            script_path=sp if (sp and sp.exists()) else None,
            score_100=r["score_100"],
            gate_failed=bool(r["gate_failed"]),
            flags=flags,
            pillars=pillars,
            duration_sec=float(r["duration_sec"] or 0.0),
            status=r["status"],
        )
        conn.execute(
            "UPDATE submissions SET review_json = ? WHERE id = ?",
            (json.dumps(rev, ensure_ascii=False), r["id"]),
        )
    conn.commit()


def extract_json_from_stdout(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fallback: locate the last top-level JSON object printed to stdout
    end = text.rfind("}")
    if end == -1:
        return {}
    depth = 0
    for i in range(end, -1, -1):
        ch = text[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[i : end + 1])
                except json.JSONDecodeError:
                    break
    return {}


def normalize_report(task_id: str, rep: dict[str, Any]) -> tuple[float, bool, list[str], dict[str, float]]:
    score_100 = float(rep.get("score_100", rep.get("final_score_100", rep.get("reward", 0.0) * 100.0 if "reward" in rep and rep.get("reward", 0) <= 1.0 else 0.0)) or 0.0)
    flags = list(rep.get("flags", []) or [])
    gate_failed = bool(rep.get("gate_failed", False)) or any("FAILED" in str(f).upper() for f in flags)

    pillars: dict[str, float] = {}
    if task_id == "aim1":
        pa = rep.get("pillar_averages") or rep.get("pillars") or {}
        mapping = [
            ("P1", ["P1_synteny_25", "P1", "p1"]),
            ("P2", ["P2_dating_25", "P2", "p2"]),
            ("P3", ["P3_topology_25", "P3", "p3"]),
            ("P4", ["P4_ssd_dosage_15", "P4", "p4"]),
            ("P5", ["P5_anti_shortcut_10", "P5", "p5"]),
            ("P6", ["P6_s4_evolutionary_prior", "P6", "p6"]),
        ]
        for k, candidates in mapping:
            for c in candidates:
                if c in pa and pa[c] is not None:
                    pillars[k] = round(float(pa[c]), 2)
                    break
    elif task_id == "aim2":
        pa = rep.get("pillars") or rep.get("pillar_scores") or rep
        for idx in range(1, 7):
            prefix = f"P{idx}"
            for key, val in pa.items():
                if str(key).upper().startswith(prefix) and isinstance(val, (int, float)):
                    pillars[prefix] = round(float(val), 2)
                    break
        # Fallback: derive P1..P5 from Aim 2 reward.json / detailed_report.json keys
        if not pillars and ("rice_f1" in rep or "monocot_rice" in rep):
            r_f1 = float(rep.get("rice_f1", 0.0) or 0.0)
            a_f1 = float(rep.get("ath_f1", 0.0) or 0.0)
            r_dk = float(rep.get("rice_dark_recall", 0.0) or 0.0)
            a_dk = float(rep.get("ath_dark_recall", 0.0) or 0.0)
            r_po = float(rep.get("rice_polarity_auroc", 0.5) or 0.5)
            a_po = float(rep.get("ath_polarity_auroc", 0.5) or 0.5)
            c_f1 = float(rep.get("cross_f1", 0.0) or 0.0)
            pillars = {
                "P1": round(25.0 * min(1.0, 0.5 * (r_f1 + a_f1)), 2),
                "P2": round(25.0 * min(1.0, 0.5 * (r_dk + a_dk)), 2),
                "P3": round(20.0 * min(1.0, max(0.0, (0.5 * (r_po + a_po) - 0.5) / 0.45)), 2),
                "P4": round(15.0 * min(1.0, c_f1), 2),
                "P5": round(max(0.0, min(15.0, score_100 - 25.0 * 0.5 * (r_f1 + a_f1) - 25.0 * 0.5 * (r_dk + a_dk))), 2),
            }
    elif task_id in ("aim3", "aim4"):
        pa = rep.get("pillars") or rep.get("pillar_scores") or rep
        for idx in range(1, 7):
            prefix = f"P{idx}"
            for key, val in pa.items():
                if str(key).upper().startswith(prefix) and isinstance(val, (int, float)):
                    pillars[prefix] = round(float(val), 2)
                    break
    return round(score_100, 2), gate_failed, flags, pillars


def create_submission_record(
    task_id: str,
    agent_name: str,
    script_source_path: str | None = None,
    script_code: str | None = None,
    note: str = "",
    model_name: str = "",
    season: str = CURRENT_SEASON,
) -> dict[str, Any]:
    if task_id not in TASKS:
        raise ValueError(f"Unknown task_id: {task_id}. Must be one of {list(TASKS.keys())}")
    season_clean = (season or CURRENT_SEASON).strip().upper()
    if season_clean not in ("S1", "S2", "S3", "S4"):
        season_clean = CURRENT_SEASON
    agent_clean = (agent_name or "local-agent").strip()[:48] or "local-agent"
    model_clean = (model_name or "").strip()[:64] or "unspecified"
    sub_id = f"sub_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    sub_dir = SUBMISSIONS_DIR / sub_id
    sub_dir.mkdir(parents=True, exist_ok=True)
    archived_script = sub_dir / "solve.py"

    if script_code is not None and script_code.strip():
        archived_script.write_text(script_code, encoding="utf-8")
    elif script_source_path:
        src = Path(script_source_path).expanduser()
        if not src.is_absolute():
            src = (PROJECT_ROOT / src).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Submission script not found: {src}")
        shutil.copy2(src, archived_script)
        # Also archive safe sibling self-trained model artifacts for Path(__file__).parent loading
        _model_exts = {".joblib", ".pt", ".pth", ".pkl", ".npz", ".cbm", ".lgb", ".xgb", ".safetensors", ".onnx"}
        for sib in src.parent.iterdir():
            if sib.is_file() and not sib.is_symlink() and sib.suffix.lower() in _model_exts:
                if sib.stat().st_size <= 250 * 1024 * 1024:
                    shutil.copy2(sib, sub_dir / sib.name)
    else:
        raise ValueError("Either script_source_path or script_code must be provided.")

    created_at = now_iso()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(round_num), 0) FROM submissions WHERE task_id = ? AND agent_name = ? AND season = ?",
            (task_id, agent_clean, season_clean),
        ).fetchone()
        round_num = int(row[0]) + 1
        conn.execute(
            """
            INSERT INTO submissions (
                id, task_id, season, agent_name, model_name, round_num, note, script_path, status,
                score_100, gate_failed, flags_json, pillars_json, raw_report_json,
                error_msg, duration_sec, created_at, finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', NULL, 0, '[]', '{}', '{}', '', 0.0, ?, '')
            """,
            (
                sub_id,
                task_id,
                season_clean,
                agent_clean,
                model_clean,
                round_num,
                note.strip()[:240],
                str(archived_script.relative_to(PROJECT_ROOT)),
                created_at,
            ),
        )
        conn.commit()
    return {
        "id": sub_id,
        "task_id": task_id,
        "season": season_clean,
        "agent_name": agent_clean,
        "model_name": model_clean,
        "round_num": round_num,
        "script_path": str(archived_script),
        "created_at": created_at,
    }


def execute_submission(sub_id: str) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM submissions WHERE id = ?", (sub_id,)).fetchone()
        if not row:
            raise ValueError(f"Submission {sub_id} not found")
        task_id = row["task_id"]
        season = (row["season"] if "season" in row.keys() and row["season"] else "S1").upper()
        script_abs = PROJECT_ROOT / row["script_path"]

    task_meta = TASKS[task_id]
    task_dir = PROJECT_ROOT / task_meta["harbor_dir"]
    log_dir = SUBMISSIONS_DIR / sub_id / "verifier_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["HARBOR_LOG_DIR"] = str(log_dir)

    if season in ("S3", "S4"):
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "verifier" / "season3_graders.py"),
            "--task",
            task_id,
            "--script",
            str(script_abs),
            "--split",
            "dev",
        ]
        if season == "S4":
            cmd.extend(["--scoring-version", "s4"])
        timeout_total = {"aim1": 4200, "aim2": 2400, "aim3": 4200}.get(task_id, 2400)
    elif season == "S2":
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "verifier" / "season2_graders.py"),
            "--task",
            task_id,
            "--script",
            str(script_abs),
        ]
        timeout_total = 1200 if task_id in ("aim1", "aim2") else 900
    elif task_id == "aim1":
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "verifier" / "grader_wgd_dating_v2.py"),
            "--script",
            str(script_abs),
            "--task-dir",
            str(PROJECT_ROOT / "tasks" / "plant-wgd-event-dating-v2"),
        ]
        timeout_total = 360
    elif task_id == "aim2":
        cmd = [
            sys.executable,
            "-m",
            "verifier.grader_v5_locus",
            "--script",
            str(script_abs),
            "--task-dir",
            str(PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v5"),
            "--log-dir",
            str(log_dir),
        ]
        timeout_total = 420
    elif task_id == "aim3":
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "verifier" / "grader_cre_vep_v1.py"),
            "--script",
            str(script_abs),
            "--task-dir",
            str(PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v2"),
            "--timeout",
            "360",
        ]
        timeout_total = 420
    elif task_id == "aim4":
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "verifier" / "grader_hypothesis_gazing_v1.py"),
            "--script",
            str(script_abs),
            "--task-dir",
            str(PROJECT_ROOT / "tasks" / "plant-ohnolog-hypothesis-gazing-v1"),
            "--timeout",
            "300",
        ]
        timeout_total = 360
    else:
        raise ValueError(f"Unsupported task_id: {task_id}")

    t0 = time.monotonic()
    status = "done"
    error_msg = ""
    raw_report: dict[str, Any] = {}
    score_100 = 0.0
    gate_failed = False
    flags: list[str] = []
    pillars: dict[str, float] = {}

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_total,
        )
        # Try reward.json first (for Aim 2), then stdout JSON
        reward_json_path = log_dir / "reward.json"
        if reward_json_path.exists():
            try:
                raw_report = json.loads(reward_json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                raw_report = {}
        if not raw_report:
            raw_report = extract_json_from_stdout(proc.stdout)

        if raw_report:
            score_100, gate_failed, flags, pillars = normalize_report(task_id, raw_report)
        else:
            status = "failed"
            error_msg = (proc.stderr or proc.stdout or f"Exit code {proc.returncode}")[-1500:]
    except subprocess.TimeoutExpired:
        status = "failed"
        error_msg = f"Verifier timed out after {timeout_total}s"
    except Exception as exc:
        status = "failed"
        error_msg = f"{type(exc).__name__}: {exc}"

    duration = round(time.monotonic() - t0, 2)
    finished_at = now_iso()

    rev = review_submission(
        task_id=task_id,
        script_path=script_abs,
        score_100=score_100 if status == "done" else None,
        gate_failed=gate_failed,
        flags=flags,
        pillars=pillars,
        duration_sec=duration,
        status=status,
    )

    with get_conn() as conn:
        conn.execute(
            """
            UPDATE submissions
            SET status = ?, score_100 = ?, gate_failed = ?, flags_json = ?,
                pillars_json = ?, raw_report_json = ?, review_json = ?, error_msg = ?,
                duration_sec = ?, finished_at = ?
            WHERE id = ?
            """,
            (
                status,
                score_100,
                1 if gate_failed else 0,
                json.dumps(flags, ensure_ascii=False),
                json.dumps(pillars, ensure_ascii=False),
                json.dumps(raw_report, ensure_ascii=False),
                json.dumps(rev, ensure_ascii=False),
                error_msg,
                duration,
                finished_at,
                sub_id,
            ),
        )
        conn.commit()
        updated = dict(conn.execute("SELECT * FROM submissions WHERE id = ?", (sub_id,)).fetchone())
    if status == "done":
        generate_submission_figure(sub_id)
        generate_bio_figure(sub_id)
    return updated


def generate_bio_figure(sub_id: str) -> dict[str, Any]:
    """Run solver on label-stripped public showcase and render real biological output figure."""
    plotter = ARENA_DIR / "bio_result_plotter.py"
    mpl_py = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
    if not plotter.exists():
        return {"passed": False, "error": "bio_result_plotter.py missing"}
    try:
        proc = subprocess.run(
            [mpl_py, str(plotter), "--sub-id", sub_id],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {"passed": False, "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]}
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}


def generate_submission_figure(sub_id: str) -> dict[str, Any]:
    """Render S4 diagnostic figure + L1-L3 QA JSON using system Python (matplotlib + Pillow)."""
    plotter = ARENA_DIR / "submission_plotter.py"
    mpl_py = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
    if not plotter.exists():
        return {"passed": False, "error": "submission_plotter.py missing"}
    try:
        proc = subprocess.run(
            [mpl_py, str(plotter), "--sub-id", sub_id],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {"passed": False, "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]}
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
