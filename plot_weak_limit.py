import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, BODY = "#1E232C", "#4A515C"
MOB, RES, GREY = "#2F6B4F", "#A84A18", "#8C949F"

gpus = np.array([1, 2, 4, 8, 16, 32, 64])
mob = np.array([656.2, 1316.0, 2660.7, 7491.0, 13131.2, 19570.9, 28152.3])
res = np.array([674.1, 1382.3, 2664.0, 8072.7, 16546.9, 24652.3, 32849.5])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.6))

# ---- left ----
# Perfect scaling is anchored at 8 GPUs, the first multi-node point. Below that
# every rank shares one node's CPUs and its path to the filesystem, so the
# 1-GPU number is input-starved and makes a flattering baseline.
anchor = np.array([8, 16, 32, 64])
for y, c, lab in ((mob, MOB, "MobileNetV2"), (res, RES, "ResNet-18")):
    ax.plot(gpus, y, "o-", color=c, lw=2.3, ms=7, label=lab, zorder=4)
    ax.plot(anchor, y[3] * anchor / 8, "--", color=c, lw=1.3, alpha=0.5, zorder=2)

ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xticks(gpus); ax.set_xticklabels(gpus)
ax.set_yticks([1000, 2000, 4000, 8000, 16000, 32000, 64000])
ax.set_yticklabels(["1k", "2k", "4k", "8k", "16k", "32k", "64k"])
ax.set_xlim(0.82, 150); ax.set_ylim(500, 110000)

ax.text(62, 72000, "perfect scaling\nfrom 8 GPUs", color=GREY, fontsize=9,
        style="italic", ha="center", linespacing=1.3)
for y, c, pct in ((mob, MOB, 47), (res, RES, 51)):
    ax.annotate("", xy=(64, y[-1] * 1.04), xytext=(64, y[3] * 8 * 0.96),
                arrowprops=dict(arrowstyle="<->", color=c, lw=1.5))
ax.text(72, 42000, "at 64 GPUs:\n47% of perfect (MobileNetV2)\n51% of perfect (ResNet-18)",
        fontsize=9, color=INK, va="center", linespacing=1.5)

ax.axvspan(0.82, 5.3, color="#E1E8F1", alpha=0.6, zorder=0)
ax.text(2.1, 620, "one node\n(input-starved)", fontsize=8.5, color=BODY,
        ha="center", linespacing=1.3)
ax.text(20, 620, "multiple nodes", fontsize=8.5, color=BODY, ha="center")

ax.set_xlabel("GPUs", color=BODY)
ax.set_ylabel("Training throughput (images / second)", color=BODY)
ax.set_title("Weak scaling: 256 images per GPU held fixed",
             color=INK, fontsize=12.5, weight="bold", loc="left")
ax.legend(frameon=False, loc="upper left", fontsize=10)
ax.grid(alpha=0.22)

# ---- right ----
pairs = ["1→2", "2→4", "4→8", "8→16", "16→32", "32→64"]
mm = mob[1:] / mob[:-1]
rr = res[1:] / res[:-1]
x = np.arange(len(pairs)); w = 0.38

bx.axvspan(3.5, 5.5, color="#F6E4D8", alpha=0.75, zorder=0)
bx.bar(x - w/2, mm, w, color=MOB, label="MobileNetV2", zorder=3)
bx.bar(x + w/2, rr, w, color=RES, label="ResNet-18", zorder=3)
bx.axhline(2.0, color=GREY, ls="--", lw=1.3, zorder=2)
bx.text(5.55, 1.84, "perfect doubling", color=GREY, fontsize=9,
        style="italic", ha="right")

for xi, (a, b) in enumerate(zip(mm, rr)):
    bx.text(xi - w/2, a + 0.05, f"{a:.2f}", ha="center", fontsize=9, color=MOB)
    bx.text(xi + w/2, b + 0.05, f"{b:.2f}", ha="center", fontsize=9, color=RES)

bx.text(4.5, 3.18, "never reaches 1.5× again", fontsize=10,
        color="#8A3C12", ha="center", weight="bold")

bx.set_xticks(x); bx.set_xticklabels(pairs)
bx.set_ylim(0, 3.5); bx.set_xlim(-0.6, 5.6)
bx.set_xlabel("Doubling the GPU count", color=BODY)
bx.set_ylabel("Throughput multiplier", color=BODY)
bx.set_title("What each doubling actually bought",
             color=INK, fontsize=12.5, weight="bold", loc="left")
bx.legend(frameon=False, fontsize=10, loc="upper right",
          bbox_to_anchor=(1.0, 0.93))
bx.grid(alpha=0.22, axis="y")

for a in (ax, bx):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(colors=BODY)

fig.tight_layout()
fig.savefig("fig_weak_limit.png", dpi=200, facecolor="white")
print("ok")
