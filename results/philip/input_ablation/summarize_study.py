"""Summarize worker/augmentation results and the new batch's allocation hours."""

import csv
import json
from pathlib import Path
import re
import statistics
import subprocess


def main():
    root = Path(__file__).resolve().parent
    plan = json.loads((root / "source/study_plan.json").read_text())
    completed = {}
    for path in sorted((root / "runs").glob("*/*/summary.json")):
        row = json.loads(path.read_text())
        index = row["case_index"]
        if index in completed:
            raise SystemExit(f"Multiple successful attempts exist for case {index}. Select the intended attempt before combining repeats.")
        if not 0 <= index < len(plan["cases"]) or any(row[key] != value for key, value in plan["cases"][index].items()):
            raise SystemExit(f"Summary configuration differs from its plan: {path}")
        if row["nodes"] != 1 or row["gpus"] != 4 or row["measured_seconds"] < plan["seconds_per_case"]:
            raise SystemExit(f"Incomplete or invalid summary: {path}")
        row["directory"] = str(path.parent.relative_to(root))
        completed[index] = row
    rows = [completed[index] for index in sorted(completed)]
    columns = ["case_index", "model", "augmentation", "pipeline", "workers", "repeat", "throughput_img_s", "mean_step_ms", "dominant_window_p90_step_ms", "rank0_gpu_util_pct", "peak_mem_GB", "measured_seconds", "measured_node_hours", "outside_timed_region_s", "directory"]
    with (root / "per_run.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        key = (row["model"], row["augmentation"], row["pipeline"], row["workers"])
        groups.setdefault(key, []).append(row)
    with (root / "worker_comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "augmentation", "pipeline", "workers", "completed_runs", "mean_img_s", "sample_sd_img_s"])
        for key, group in sorted(groups.items()):
            values = [row["throughput_img_s"] for row in group]
            mean = statistics.mean(values)
            sd = statistics.stdev(values) if len(values) > 1 else None
            writer.writerow([*key, len(values), mean, sd])
            print(f"{key}: n={len(values)}, mean={mean:.1f} img/s, sample SD={sd if sd is not None else 'pending'}")
    measured = sum(row["measured_node_hours"] for row in rows)
    print(f"Successful cases: {len(rows)} / {len(plan['cases'])}")
    print(f"Measured training GPU node-hours: {measured:.3f}")
    print(f"Measured training GPU-hours: {measured * 4:.3f}")
    print("Missing case indices:", sorted(set(range(len(plan["cases"]))) - set(completed)))

    receipt_path = root / "submission.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        ids = [receipt[key] for key in ("pilot_job", "remaining_job") if key in receipt]
        if ids:
            accounting = subprocess.check_output([
                "sacct", "--allocations", "--noheader", "--parsable2", "--jobs", ",".join(ids),
                "--format=JobID%40,State%30,ElapsedRaw,AllocNodes,AllocTRES%200",
            ], text=True)
            (root / "batch_accounting.psv").write_text(accounting, encoding="utf-8")
            node_hours = 0.0
            gpu_hours = 0.0
            for line in accounting.splitlines():
                fields = [field.strip() for field in line.split("|")]
                if len(fields) < 5:
                    continue
                job, state, elapsed, nodes, resources = fields[:5]
                seconds = float(elapsed)
                node_hours += seconds * int(nodes) / 3600
                match = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", resources)
                if match:
                    gpu_hours += seconds * int(match.group(1)) / 3600
                print(f"Job {job}: {state}, {seconds / 3600:.3f} elapsed hours, {nodes} allocated node(s)")
            print(f"NEW BATCH ALLOCATED GPU NODE-HOURS: {node_hours:.3f}")
            print(f"NEW BATCH ALLOCATED GPU-HOURS: {gpu_hours:.3f}")
            print("Allocation includes startup and warm-up. Iris provides charged usage.")

    if len(rows) == len(plan["cases"]):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for column, model in enumerate(("mobilenet_v2", "resnet18")):
            for row_index, augmentation in enumerate(("heavy", "none")):
                ax = axes[row_index, column]
                settings = [("cpu", workers) for workers in (0, 4, 8, 16)] + [("gpures", 8)]
                means, deviations = [], []
                for pipeline, workers in settings:
                    values = [item["throughput_img_s"] for item in groups[(model, augmentation, pipeline, workers)]]
                    means.append(statistics.mean(values))
                    deviations.append(statistics.stdev(values))
                ax.bar(range(5), means, yerr=deviations, capsize=4, color=["#748392"] * 4 + ["#138A86"])
                ax.set_title(f"{model}, augmentation={augmentation}")
                ax.set_xticks(range(5), ["0", "4", "8", "16", "GPU"])
                ax.set_ylabel("Throughput (images/s)")
                ax.set_xlabel("CPU workers per GPU, or GPU-resident pipeline")
                ax.grid(axis="y", alpha=0.2)
        fig.suptitle("Input-pipeline study on four GPUs, FP32, batch 256 per GPU\nMean and sample SD across three repeats")
        fig.tight_layout()
        fig.savefig(root / "worker_throughput.png", dpi=200)
        plt.close(fig)
        print("Wrote worker_throughput.png and both CSV tables")


if __name__ == "__main__":
    main()
