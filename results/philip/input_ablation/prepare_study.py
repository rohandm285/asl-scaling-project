"""Freeze the code and plan for Philip's CPU-worker and augmentation study."""

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-node-hours", type=float, default=8)
    args = parser.parse_args()
    if not math.isfinite(args.target_node_hours) or args.target_node_hours <= 0:
        parser.error("The target must be finite and positive")

    root = Path(__file__).resolve().parent
    repo = Path(os.environ["SCRATCH"]) / "asl/repo"
    snapshot = root / "source"
    if snapshot.exists():
        plan = json.loads((snapshot / "study_plan.json").read_text())
        if plan["requested_measured_node_hours"] != args.target_node_hours:
            raise SystemExit("This folder already holds a different study target. Keep its existing plan.")
        print(f"Existing plan retained: {len(plan['cases'])} cases, {plan['planned_measured_node_hours']:.3f} measured node-hours")
        return

    data_root = repo.parent / "asl_alphabet_train/asl_alphabet_train"
    source_files = sorted(repo.glob("*.py")) + [repo / "run_ddp.sh"]
    split_files = [repo / "splits_block" / name for name in ("train.txt", "val.txt", "test.txt", "meta.json")]
    for path in source_files + split_files:
        if not path.is_file():
            raise SystemExit(f"Required file missing: {path}")
    if not (repo / "train_asl.py").is_file() or not (repo / "gpu_pipeline.py").is_file():
        raise SystemExit("Training and GPU-pipeline scripts must exist in the repository root")
    rows = (repo / "splits_block/train.txt").read_text().splitlines()
    if len(rows) < 200:
        raise SystemExit("Training split is incomplete")
    missing = [line.split("\t")[0] for line in rows[:200] if not (data_root / line.split("\t")[0]).is_file()]
    if missing:
        raise SystemExit(f"Dataset check failed: {len(missing)} of the first 200 images are missing")

    # Shuffle the configuration order within each repeat for a recorded, balanced plan.
    settings = [("cpu", workers) for workers in (0, 4, 8, 16)] + [("gpures", 8)]
    rng = random.Random(20261202)
    cases = []
    for repeat in (1, 2, 3):
        configurations = list(itertools.product(("mobilenet_v2", "resnet18"), ("heavy", "none"), settings))
        rng.shuffle(configurations)
        for model, augmentation, (pipeline, workers) in configurations:
            cases.append({"model": model, "augmentation": augmentation, "pipeline": pipeline, "workers": workers, "repeat": repeat})
    seconds = math.ceil(args.target_node_hours * 3600 / len(cases))
    pilots = []
    for index, case in enumerate(cases):
        if case["model"] == "mobilenet_v2" and case["repeat"] == 1:
            if (case["augmentation"] == "heavy" and case["pipeline"] == "cpu" and case["workers"] in (0, 16)) or (case["augmentation"] == "none" and case["pipeline"] == "gpures"):
                pilots.append(index)

    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root) as temporary:
        staging = Path(temporary)
        hashes = {}
        for source in source_files + split_files:
            relative = source.relative_to(repo)
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            hashes[str(relative)] = hashlib.sha256(destination.read_bytes()).hexdigest()
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        help_text = subprocess.check_output([sys.executable, "-B", "train_asl.py", "--help"], cwd=staging, env=environment, text=True)
        required = ["--workers", "--aug", "--gpu_resident", "--timed_steps", "--warmup_steps", "--gpu_util", "--precision", "--bucket_mb", "--data_root", "--splits_dir", "--out_dir", "--batch_size", "--img_size", "--tag", "--optimizer", "--lr"]
        absent = [flag for flag in required if flag not in help_text]
        if absent:
            raise SystemExit(f"Training interface differs from the expected version: {absent}")
        plan = {
            "requested_measured_node_hours": args.target_node_hours,
            "planned_measured_node_hours": len(cases) * seconds / 3600,
            "planned_measured_gpu_hours": len(cases) * seconds * 4 / 3600,
            "seconds_per_case": seconds, "gpus_per_case": 4, "nodes_per_case": 1,
            "precision": "fp32", "per_gpu_batch": 256, "bucket_mb": 25, "optimizer": "adamw", "lr": 0.001,
            "cases": cases, "pilot_indices": pilots,
            "data_root": str(data_root), "source_sha256": hashes,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
            "python": sys.version,
        }
        (staging / "study_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        (staging / "environment.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
        (staging / "code_diff.patch").write_text(subprocess.check_output(["git", "diff", "HEAD"], cwd=repo, text=True), encoding="utf-8")
        staging.rename(snapshot)
    print(f"Prepared {len(cases)} cases, each with at least {seconds} measured training seconds")
    print(f"Measured-work floor: {plan['planned_measured_node_hours']:.3f} GPU node-hours / {plan['planned_measured_gpu_hours']:.3f} GPU-hours")
    print(f"Pilot indices: {pilots}")
    print("One GPU node at a time. Allocation time also includes startup and warm-up.")


if __name__ == "__main__":
    main()
