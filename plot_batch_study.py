"""
Summary table and figures for the large-batch study (slurm/batch_study.sh).

    python plot_batch_study.py                       # reads out-batch-*/history.json
    python plot_batch_study.py --out_dir results/vincent

Writes:
  batch_summary.csv          one row per run: recipe, batch, GPUs, peak LR,
                             best / final val acc, epochs and seconds to 95%
  fig_batch_acc.png          final-epoch val accuracy vs global batch, one line per recipe
  fig_batch_time_to_95.png   wall-clock seconds to 95% val accuracy
  fig_batch_curves.png       val accuracy per epoch, one panel per batch size

plot_results.py's accuracy-vs-batch figure draws all three recipes in one colour
and labels them all "lr fixed", which is why this script exists.

We plot FINAL-epoch accuracy, not best: val accuracy on the block split swings
by several points between epochs (0.90 to 0.98 in the baseline), so "best of 20
noisy evaluations" flatters every run. Both are in the CSV.
"""

import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RECIPES = [  # (tag, legend label, colour, marker) -- validated palette, fixed order
    ("plain", "AdamW, LR fixed", "#257de0", "o"),
    ("scaled", "AdamW, LR x batch/256", "#f47230", "s"),
    ("lars", "LARS, LR x batch/256", "#00b894", "^"),
]
SHORT = {"plain": "plain", "scaled": "scaled LR", "lars": "LARS"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load(runs_dir):
    runs = {}
    for path in sorted(glob.glob(os.path.join(runs_dir, "out-batch-*", "history.json"))):
        h = json.load(open(path))
        a = h["args"]
        if not (a.get("tag") or "").startswith("batch"):
            continue   # e.g. the ResNet-18 demo checkpoint
        recipe = a["tag"].replace("batch", "")
        ws = h.get("world_size", 1)
        hist = h.get("history", [])
        runs[(recipe, h["global_batch"])] = {
            "recipe": recipe, "global_batch": h["global_batch"], "gpus": ws,
            "optimizer": a.get("optimizer"),
            "peak_lr": a["lr"] * (ws if a.get("scale_lr") else 1),
            "best_val_acc": h.get("best_val_acc", 0.0),
            "final_val_acc": hist[-1]["val_acc"] if hist else 0.0,
            "epochs_to_95": h.get("epochs_to_target") or -1,
            "time_to_95_s": h.get("time_to_target_s") or -1,
            "total_time_s": h.get("total_time_s", -1),
            "epochs_run": len(hist),
            "history": hist, "dir": os.path.dirname(path),
        }
    return runs


def style(ax, xlabel, ylabel, title):
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_xlabel(xlabel, color=INK2); ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def fig_acc(runs, out):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for tag, label, col, mk in RECIPES:
        pts = sorted((gb, r["final_val_acc"] * 100) for (t, gb), r in runs.items() if t == tag)
        if not pts:
            continue
        ax.plot(*zip(*pts), color=col, marker=mk, markersize=8, linewidth=2, label=label)
        ax.annotate(SHORT[tag], pts[-1], xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks([256, 1024, 4096], ["256\n(1 GPU)", "1,024\n(4 GPUs)", "4,096\n(16 GPUs)"])
    style(ax, "Global batch size", "Final-epoch validation accuracy (%)",
          "Does a larger global batch cost accuracy?")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def fig_time(runs, out):
    batches = sorted({gb for _, gb in runs})
    fig, ax = plt.subplots(figsize=(7.5, 5))
    w = 0.26
    for i, (tag, label, col, _) in enumerate(RECIPES):
        xs, ys, miss = [], [], []
        for j, gb in enumerate(batches):
            r = runs.get((tag, gb))
            if r is None:
                continue
            x = j + (i - 1) * w
            if r["time_to_95_s"] > 0:
                xs.append(x); ys.append(r["time_to_95_s"])
            else:
                miss.append(x)
        ax.bar(xs, ys, width=w - 0.03, color=col, label=label)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.0f}s", (x, y), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
        for x in miss:
            ax.annotate("never\nreached", (x, 0), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(batches)), [f"{gb:,}" for gb in batches])
    style(ax, "Global batch size", "Wall-clock seconds to 95% val accuracy",
          "Time to 95%: the comparison that survives if accuracy saturates")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def fig_curves(runs, out):
    batches = sorted({gb for _, gb in runs})
    fig, axes = plt.subplots(1, len(batches), figsize=(4.2 * len(batches), 4.2),
                             sharey=True, squeeze=False)
    for ax, gb in zip(axes[0], batches):
        for tag, label, col, mk in RECIPES:
            r = runs.get((tag, gb))
            if not r or not r["history"]:
                continue
            ax.plot([e["epoch"] for e in r["history"]],
                    [e["val_acc"] * 100 for e in r["history"]],
                    color=col, linewidth=2, marker=mk, markersize=4, label=label)
        ax.axhline(95, color=INK2, linewidth=1, linestyle="--")
        style(ax, "Epoch", "Validation accuracy (%)" if gb == batches[0] else "",
              f"Global batch {gb:,}")
    axes[0][0].legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default=".")
    ap.add_argument("--out_dir", default="figures")
    args = ap.parse_args()

    runs = load(args.runs_dir)
    if not runs:
        raise SystemExit("no out-batch-*/history.json found -- are the jobs finished?")
    os.makedirs(args.out_dir, exist_ok=True)

    cols = ["recipe", "global_batch", "gpus", "optimizer", "peak_lr", "best_val_acc",
            "final_val_acc", "epochs_to_95", "time_to_95_s", "total_time_s",
            "epochs_run", "dir"]
    order = {t: i for i, (t, *_) in enumerate(RECIPES)}
    rows = sorted(runs.values(), key=lambda r: (order.get(r["recipe"], 9), r["global_batch"]))
    with open(os.path.join(args.out_dir, "batch_summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader(); wr.writerows(rows)

    print(f"{'recipe':7s} {'batch':>5s} {'GPUs':>4s} {'peak lr':>8s} {'best':>6s} "
          f"{'final':>6s} {'ep>95':>5s} {'t>95':>6s}")
    for r in rows:
        print(f"{r['recipe']:7s} {r['global_batch']:5d} {r['gpus']:4d} {r['peak_lr']:8.2e} "
              f"{r['best_val_acc']*100:5.2f}% {r['final_val_acc']*100:5.2f}% "
              f"{r['epochs_to_95']:5d} {r['time_to_95_s']:5.0f}s"
              + ("   <-- did not finish 20 epochs" if r["epochs_run"] < 20 else ""))

    fig_acc(runs, os.path.join(args.out_dir, "fig_batch_acc.png"))
    fig_time(runs, os.path.join(args.out_dir, "fig_batch_time_to_95.png"))
    fig_curves(runs, os.path.join(args.out_dir, "fig_batch_curves.png"))
    print(f"\nwrote batch_summary.csv and 3 figures to {args.out_dir}/")


if __name__ == "__main__":
    main()
