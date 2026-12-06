"""Benchmark one frozen input-pipeline configuration with real timed training."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time


def main():
    root = Path(__file__).resolve().parent
    snapshot = root / "source"
    plan = json.loads((snapshot / "study_plan.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, required=True, choices=range(len(plan["cases"])))
    args = parser.parse_args()
    if int(os.environ.get("SLURM_NTASKS", "0")) != 4 or int(os.environ.get("SLURM_JOB_NUM_NODES", "0")) != 1:
        raise SystemExit("This study requires one GPU node and four tasks")
    for relative, expected in plan["source_sha256"].items():
        if hashlib.sha256((snapshot / relative).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Captured source changed: {relative}")

    case = plan["cases"][args.case]
    array_id = os.environ["SLURM_ARRAY_JOB_ID"]
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    run_dir = root / "runs" / f"{array_id}_{args.case}" / f"attempt_{restart}"
    run_dir.mkdir(parents=True, exist_ok=False)
    hardware = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv,noheader,nounits",
    ], text=True)
    (run_dir / "gpu_hardware.csv").write_text(hardware, encoding="utf-8")
    measured = 0.0
    images = 0
    process_elapsed = 0.0
    weighted_util = 0.0
    util_samples = 0
    peak_memory = 0.0
    steps = 30
    windows = []
    target = plan["seconds_per_case"]

    while measured < target:
        output = run_dir / f"window_{len(windows) + 1:02d}"
        output.mkdir()
        command = [
            "srun", "--ntasks=4", "--cpus-per-task=32", "--gpus-per-node=4", "--gpu-bind=none",
            "bash", str(snapshot / "run_ddp.sh"), "train_asl.py",
            "--splits_dir", str(snapshot / "splits_block"), "--data_root", plan["data_root"],
            "--model", case["model"], "--batch_size", "256", "--workers", str(case["workers"]),
            "--img_size", "224", "--aug", case["augmentation"],
            "--precision", "fp32", "--bucket_mb", "25", "--optimizer", "adamw", "--lr", "0.001",
            "--warmup_steps", "50", "--timed_steps", str(steps),
            "--gpu_util", "--tag", "philip-input-ablation", "--out_dir", str(output),
        ]
        if case["pipeline"] == "gpures":
            command.append("--gpu_resident")
        (output / "command.json").write_text(json.dumps(command, indent=2))
        print(f"Case {args.case}: {case}; timed steps={steps}; log={output / 'training.log'}", flush=True)
        started = time.monotonic()
        with (output / "training.log").open("x") as log:
            subprocess.run(command, cwd=snapshot, stdout=log, stderr=subprocess.STDOUT, check=True)
        process_elapsed += time.monotonic() - started
        history = json.loads((output / "history.json").read_text())
        timed = history["timed"]
        seconds = float(timed["elapsed_s"])
        processed = int(timed["images_processed"])
        if history["world_size"] != 4 or not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError("Invalid world size or measured duration")
        if int(timed["timed_steps"]) != steps or processed != steps * 256 * 4:
            raise RuntimeError("The reported workload differs from the requested workload")
        measured += seconds
        images += processed
        util = timed.get("gpu_util") or {}
        samples = int(util.get("n_samples", 0))
        weighted_util += float(util.get("mean_util_pct", 0)) * samples
        util_samples += samples
        peak_memory = max(peak_memory, float(timed.get("peak_mem_GB") or 0))
        windows.append({"directory": output.name, "seconds": seconds, "median_step_ms": timed["median_step_ms"], "p90_step_ms": timed["p90_step_ms"]})
        print(f"Measured training: {measured:.1f}s / {target}s", flush=True)
        steps = max(30, math.ceil((target - measured) * 1.10 * steps / seconds))

    dominant = max(windows, key=lambda window: window["seconds"])
    summary = {
        **case, "case_index": args.case, "array_job_id": array_id,
        "gpus": 4, "nodes": 1, "precision": "fp32", "bucket_mb": 25, "per_gpu_batch": 256,
        "minimum_measured_seconds": target, "measured_seconds": measured,
        "images_processed": images, "throughput_img_s": images / measured,
        "mean_step_ms": measured / (images / 1024) * 1000,
        "dominant_window_median_step_ms": dominant["median_step_ms"],
        "dominant_window_p90_step_ms": dominant["p90_step_ms"],
        "rank0_gpu_util_pct": weighted_util / util_samples if util_samples else None,
        "peak_mem_GB": peak_memory, "process_elapsed_s": process_elapsed,
        "outside_timed_region_s": process_elapsed - measured,
        "measured_node_hours": measured / 3600, "measured_gpu_hours": measured * 4 / 3600,
        "git_commit": plan["git_commit"], "slurm_nodes": os.environ.get("SLURM_JOB_NODELIST"),
        "windows": windows,
    }
    temporary = run_dir / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(run_dir / "summary.json")
    print("STUDY_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
