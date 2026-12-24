#!/usr/bin/env python3
"""Master S3-v10 Colab A100 Orchestrator (Strictly train_public ONLY)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_v10 import load_aim2_records, load_aim3_records, set_seed
from stage1_aim3_v10 import run_stage1_aim3
from stage2_aim2_v10 import run_stage2_aim2
from stage3_aim4_v10 import run_stage3_aim4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stages", default="aim3,aim2,aim4")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    assert torch.cuda.is_available(), "CUDA GPU required for S3-v10 Colab training!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    from common_v10 import detect_amp_config
    amp_dtype, use_scaler = detect_amp_config(device)
    print(f"=== S3-v10 MASTER START | GPU={gpu_name} ({vram_gb:.1f} GB, cap={torch.cuda.get_device_capability(0)}) | torch={torch.__version__} | amp={amp_dtype} scaler={use_scaler} ===", flush=True)

    metrics_path = os.path.join(args.out_dir, "training_metrics.json")
    all_m: dict = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            all_m = json.load(f)
    all_m["gpu_name"] = gpu_name
    all_m["vram_gb"] = round(vram_gb, 2)
    all_m["torch_version"] = torch.__version__
    all_m["seed"] = args.seed
    all_m["zero_leakage_note"] = "Strictly train_public ONLY (0 dev_blind / private_blind / hidden_truth files)"

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    t0 = time.time()

    aim2_data = None
    aim3_data = None
    pcad_id = all_m.get("stage1_aim3", {}).get("plantcad2_model_id", "kuleshov-group/PlantCAD2-Small-l24-d0768")

    if "aim3" in stages:
        aim2_data = load_aim2_records(args.data_root)
        aim3_data = load_aim3_records(args.data_root)
        m1, pcad_id = run_stage1_aim3(aim2_data, aim3_data, args.out_dir, device)
        all_m["stage1_aim3"] = m1
        with open(metrics_path, "w") as f:
            json.dump(all_m, f, indent=2)

    if "aim2" in stages:
        if aim2_data is None:
            aim2_data = load_aim2_records(args.data_root)
        m2 = run_stage2_aim2(aim2_data, args.out_dir, device, pcad_id=pcad_id)
        all_m["stage2_aim2"] = m2
        with open(metrics_path, "w") as f:
            json.dump(all_m, f, indent=2)

    if "aim4" in stages:
        if aim3_data is None:
            aim3_data = load_aim3_records(args.data_root)
        m3 = run_stage3_aim4(args.data_root, aim3_data, args.out_dir, device)
        all_m["stage3_aim4"] = m3
        with open(metrics_path, "w") as f:
            json.dump(all_m, f, indent=2)

    all_m["total_seconds"] = round(time.time() - t0, 1)
    with open(metrics_path, "w") as f:
        json.dump(all_m, f, indent=2)
    print(f"=== S3-v10 MASTER COMPLETE in {all_m['total_seconds']}s | metrics={metrics_path} ===", flush=True)


if __name__ == "__main__":
    main()
