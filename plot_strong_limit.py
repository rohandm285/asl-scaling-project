import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, BODY = "#1E232C", "#4A515C"
MOB, RES, GREY = "#2F6B4F", "#A84A18", "#8C949F"

g = np.array([1, 2, 4, 8, 16, 32, 64])
mob = np.array([667.6, 1356.5, 2729.1, 5198.1, 6876.4, 7627.9, 8025.4])
res = np.array([621.9, 1096.1, 2750.6, 7532.2, 16519.0, 21269.2, 22089.0])
GB_MOB, GB_RES = 256, 1024

fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.6))

# ---- left: speedup against the fixed global batch ----
for y, c, lab in ((mob, MOB, "MobileNetV2  (global batch 256)"),
                  (res, RES, "ResNet-18  (global batch 1024)")):
    ax.plot(g, y / y[0], "o-", color=c, lw=2.3, ms=7, label=lab, zorder=4)
ax.plot(g, g, "--", color=GREY, lw=1.3, zorder=2)
ax.text(70, 64, "perfect\nspeedup", color=GREY, fontsize=9,
        style="italic", va="center", linespacing=1.3)

ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xticks(g); ax.set_xticklabels(g)
ax.set_yticks([1, 2, 4, 8, 16, 32, 64]); ax.set_yticklabels([1, 2, 4, 8, 16, 32, 64])
ax.set_xlim(0.85, 125); ax.set_ylim(0.85, 100)

ax.annotate("35.5×", xy=(64, 35.52), xytext=(30, 60), fontsize=9.5, color=RES,
            weight="bold", arrowprops=dict(arrowstyle="->", color=RES, lw=1.2))
ax.annotate("12.0×", xy=(64, 12.02), xytext=(26, 5.4), fontsize=9.5, color=MOB,
            weight="bold", arrowprops=dict(arrowstyle="->", color=MOB, lw=1.2))

ax.set_xlabel("GPUs", color=BODY)
ax.set_ylabel("Speedup over one GPU", color=BODY)
ax.set_title("Strong scaling: the batch size stays fixed",
             color=INK, fontsize=12.5, weight="bold", loc="left")
ax.legend(frameon=False, loc="upper left", fontsize=9.5)
ax.grid(alpha=0.22)

# ---- right: time per step, derived as global_batch / throughput ----
for y, gb, c, lab in ((mob, GB_MOB, MOB, "MobileNetV2"),
                      (res, GB_RES, RES, "ResNet-18")):
    t = 1000.0 * gb / y
    bx.plot(g, t, "o-", color=c, lw=2.3, ms=7, label=lab, zorder=4)
    bx.plot(g, t[0] / g, "--", color=c, lw=1.2, alpha=0.45, zorder=2)

bx.set_xscale("log", base=2); bx.set_yscale("log", base=10)
bx.set_xticks(g); bx.set_xticklabels(g)
bx.set_xlim(0.85, 125); bx.set_ylim(0.3, 3000)

bx.axhspan(31, 49, color="#F6E4D8", alpha=0.75, zorder=0)
bx.text(1.1, 39, "both models stall here, near 30-50 ms a step",
        fontsize=9.5, color="#8A3C12", weight="bold", va="center")
bx.text(70, 2.0, "if the step\nkept halving", color=GREY, fontsize=9,
        style="italic", va="center", linespacing=1.3)

bx.set_xlabel("GPUs", color=BODY)
bx.set_ylabel("Time per training step (ms)", color=BODY)
bx.set_title("Past 16 GPUs the step stops getting shorter",
             color=INK, fontsize=12.5, weight="bold", loc="left")
bx.legend(frameon=False, loc="lower left", fontsize=10)
bx.grid(alpha=0.22)

for a in (ax, bx):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(colors=BODY)

fig.tight_layout()
fig.savefig("fig_strong_limit.png", dpi=200, facecolor="white")

for name, y, gb in (("MobileNetV2", mob, GB_MOB), ("ResNet-18", res, GB_RES)):
    print(f"--- {name} (global batch {gb}) ---")
    for i, n in enumerate(g):
        t = 1000 * gb / y[i]
        print(f"{n:>3} GPU  {y[i]:>9.1f} img/s  speedup {y[i]/y[0]:>6.2f}x  "
              f"eff {y[i]/y[0]/n*100:>5.1f}%  step {t:>7.1f} ms")
