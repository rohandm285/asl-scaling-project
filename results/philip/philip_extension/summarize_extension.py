"""Collect successful runs, then query allocation time for recorded session jobs."""

import csv
import json
from pathlib import Path
import re
import statistics
import subprocess


def main():
    root = Path(__file__).resolve().parent
    runs = []
    for path in sorted((root / "runs").glob("*/*/summary.json")):
        row = json.loads(path.read_text())
        row["directory"] = str(path.parent.relative_to(root))
        runs.append(row)

    if runs:
        columns = [
            "case_index", "model", "pipeline", "precision", "bucket_mb", "repeat",
            "gpus", "throughput_img_s", "gpu_util_pct", "peak_mem_GB",
            "measured_seconds", "measured_gpu_hours", "outside_timed_region_s", "directory",
        ]
        with (root / "per_run.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(runs)
        groups = {}
        for row in runs:
            key = (row["model"], row["pipeline"], row["precision"], row["bucket_mb"])
            groups.setdefault(key, []).append(row)
        with (root / "comparison.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "pipeline", "precision", "bucket_mb", "completed_runs", "mean_img_s", "sample_sd_img_s"])
            for key, rows in sorted(groups.items()):
                values = [r["throughput_img_s"] for r in rows]
                mean = statistics.mean(values)
                sd = statistics.stdev(values) if len(values) > 1 else None
                writer.writerow([*key, len(rows), mean, sd])
                spread = f"{sd:.1f}" if sd is not None else "pending repeats"
                print(f"{key}: n={len(rows)}, mean={mean:.1f} img/s, sample SD={spread}")
    print(f"Successful extension runs: {len(runs)} / 30")
    print(f"Successful measured benchmark GPU-hours: {sum(r['measured_gpu_hours'] for r in runs):.3f}")

    ids_file = root / "session_jobs.txt"
    if not ids_file.exists():
        print("Create session_jobs.txt with one job or array ID per line to obtain session allocation hours.")
        return
    ids = list(dict.fromkeys(ids_file.read_text().split()))
    if not ids or any(not job.isdigit() for job in ids):
        raise ValueError("session_jobs.txt must contain numeric job IDs, one per line")
    accounting = subprocess.check_output([
        "sacct", "--allocations", "--noheader", "--parsable2", "--jobs", ",".join(ids),
        "--format=JobID%40,State%30,ElapsedRaw,AllocTRES%200",
    ], text=True)
    (root / "session_accounting.psv").write_text(accounting, encoding="utf-8")
    allocated_hours = 0.0
    completed_hours = 0.0
    for line in accounting.splitlines():
        fields = line.split("|")
        if len(fields) < 4:
            continue
        job, state, elapsed, resources = [field.strip() for field in fields[:4]]
        match = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", resources)
        if not match:
            continue
        gpu_hours = int(match.group(1)) * float(elapsed) / 3600
        allocated_hours += gpu_hours
        if state == "COMPLETED":
            completed_hours += gpu_hours
        print(f"Job {job}: {state}, {gpu_hours:.3f} allocated GPU-hours")
    print(f"SESSION ALLOCATED GPU-HOURS: {allocated_hours:.3f}")
    print(f"Allocation hours for COMPLETED jobs: {completed_hours:.3f}")
    print("Allocation hours include initialization, warm-up, and elapsed time in failed jobs. Iris gives charged usage.")


if __name__ == "__main__":
    main()
