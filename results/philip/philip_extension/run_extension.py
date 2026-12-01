"""Run one repeated pipeline/precision/bucket benchmark on four GPUs.

Each case accumulates at least 420 seconds inside successful timed training
windows. A short first window estimates the work for a longer window. The
existing train_asl.py handles each window, including its own warm-up.
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


SETTINGS = [
    ("cpu", "fp32", 25),
    ("gpures", "fp32", 25),
    ("gpures", "bf16", 25),
    ("gpures", "fp32", 10),
    ("gpures", "fp32", 50),
]
CASES = []
for model in ("mobilenet_v2", "resnet18"):
    for pipeline, precision, bucket_mb in SETTINGS:
        for repeat in (1, 2, 3):
            CASES.append({
                "model": model,
                "pipeline": pipeline,
                "precision": precision,
                "bucket_mb": bucket_mb,
                "repeat": repeat,
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, required=True, choices=range(len(CASES)))
    parser.add_argument("--target-seconds", type=float, default=420)
    args = parser.parse_args()
    if not math.isfinite(args.target_seconds) or args.target_seconds <= 0:
        parser.error("--target-seconds must be finite and positive")
    if int(os.environ.get("SLURM_NTASKS", "0")) != 4:
        raise SystemExit("This experiment requires a four-task GPU allocation")

    repo = Path(os.environ["SCRATCH"]) / "asl" / "repo"
    os.chdir(repo)
    case = CASES[args.case]
    array_id = os.environ["SLURM_ARRAY_JOB_ID"]
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    run_dir = repo / "results/philip/philip_extension/runs" / f"{array_id}_{args.case}" / f"attempt_{restart}"
    run_dir.mkdir(parents=True, exist_ok=False)
    code_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (run_dir / "code_diff.patch").write_text(
        subprocess.check_output(["git", "diff", "HEAD"], text=True), encoding="utf-8"
    )
    (run_dir / "environment.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8"
    )

    measured_seconds = 0.0
    images = 0
    process_seconds = 0.0
    utilization_sum = 0.0
    utilization_samples = 0
    peak_memory_gb = 0.0
    steps = 300
    windows = []

    while measured_seconds < args.target_seconds:
        window_dir = run_dir / f"window_{len(windows) + 1:02d}"
        command = [
            "srun", "--ntasks=4", "--cpus-per-task=32",
            "--gpus-per-node=4", "--gpu-bind=none",
            "bash", "./run_ddp.sh", "train_asl.py",
            "--splits_dir", "splits_block",
            "--data_root", str(repo.parent / "asl_alphabet_train/asl_alphabet_train"),
            "--model", case["model"], "--batch_size", "256",
            "--workers", "8", "--img_size", "224", "--aug", "heavy",
            "--precision", case["precision"], "--bucket_mb", str(case["bucket_mb"]),
            "--warmup_steps", "50", "--timed_steps", str(steps),
            "--gpu_util", "--tag", "philip-extension", "--out_dir", str(window_dir),
        ]
        if case["pipeline"] == "gpures":
            command.append("--gpu_resident")
        print("CASE", args.case, json.dumps(case), "STEPS", steps, flush=True)
        (run_dir / f"command_{len(windows) + 1:02d}.json").write_text(json.dumps(command, indent=2))
        started = time.monotonic()
        subprocess.run(command, check=True)
        process_seconds += time.monotonic() - started
        history = json.loads((window_dir / "history.json").read_text())
        timed = history["timed"]
        seconds = float(timed["elapsed_s"])
        processed = int(timed["images_processed"])
        if history["world_size"] != 4 or not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError("Invalid world size or measured duration in history.json")
        if int(timed["timed_steps"]) != steps or processed != steps * 256 * 4:
            raise RuntimeError("The reported measured workload differs from the requested workload")

        measured_seconds += seconds
        images += processed
        utilization = timed.get("gpu_util") or {}
        samples = int(utilization.get("n_samples", 0))
        utilization_sum += float(utilization.get("mean_util_pct", 0)) * samples
        utilization_samples += samples
        peak_memory_gb = max(peak_memory_gb, float(timed.get("peak_mem_GB") or 0))
        windows.append(str(window_dir.relative_to(run_dir)))
        print(f"Measured training accumulated: {measured_seconds:.1f}s / {args.target_seconds:.1f}s", flush=True)
        remaining = args.target_seconds - measured_seconds
        steps = max(50, math.ceil(remaining * 1.20 * steps / seconds))

    summary = {
        **case, "case_index": args.case, "gpus": 4,
        "array_job_id": array_id, "code_commit": code_commit,
        "minimum_measured_seconds": args.target_seconds,
        "measured_seconds": measured_seconds,
        "images_processed": images,
        "throughput_img_s": images / measured_seconds,
        "gpu_util_pct": utilization_sum / utilization_samples if utilization_samples else None,
        "gpu_util_samples": utilization_samples,
        "peak_mem_GB": peak_memory_gb,
        "process_elapsed_s": process_seconds,
        "outside_timed_region_s": process_seconds - measured_seconds,
        "measured_gpu_hours": measured_seconds * 4 / 3600,
        "windows": windows,
    }
    temporary = run_dir / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(run_dir / "summary.json")
    print("EXTENSION_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
