# Rohan — scaling measurements

Which logs back which figure, and which are superseded.

## Current results

**Weak scaling, 1–64 GPUs** (`asl-weakBIG-*.log`, with the Slurm job output in
the matching `slurm-asl-weakBIG-*.out`) — 256 images per GPU held fixed.
Measured 1 Dec in a single session: 1–16 GPUs once, 32 and 64 GPUs three times
each, medians plotted. Backs `figures/fig_weak_limit.png`.

| GPUs | MobileNetV2 img/s | ResNet-18 img/s |
|---|---|---|
| 1 | 656 | 674 |
| 2 | 1,316 | 1,382 |
| 4 | 2,661 | 2,664 |
| 8 | 7,491 | 8,073 |
| 16 | 13,131 | 16,547 |
| 32 | 19,571 | 24,652 |
| 64 | 28,152 | 32,850 |

**Strong scaling, 1–16 GPUs** (`asl-strong-*.log`) — global batch fixed, three
repeats per point. MobileNetV2 at global batch 256; ResNet-18 at 1,024.
MobileNetV2 would not fit at 1,024 on one GPU (~40 GB needed, 39.49 GB
available), so its sweep was re-run at 256 rather than reported from a
partially failed set.

The 1- and 2-GPU points come from `out-strongX-*` runs on exclusive nodes. The
earlier shared-QOS runs at those sizes were discarded: a co-tenant on the node
made the baseline slow, which inflated every speedup computed against it.

**Interconnect** (`nccl_results.json`, `nccl_debug.log`) — measured 3.96 GB/s
all-reduce bandwidth. The debug log shows why it is not higher: NCCL reports
`NET/Plugin: Could not find: libnccl-net.so` and falls back to `Using network
Socket`, so traffic goes over TCP rather than native Slingshot. No
`aws-ofi-nccl` module exists on the system to fix this.

**Input pipeline** (`fig_pipeline_fix.png`, `fig_worker_sweep.png`) — run as
backup for Philip's section. Decoding the dataset once into a GPU-resident
uint8 tensor takes MobileNetV2 from 654 to 1,319 img/s (49% → 100% GPU
utilisation) and ResNet-18 from 666 to 2,458 (26% → 100%), with step time
essentially unchanged. The worker sweep (ResNet-18, 1 GPU, batch 1,024) gives
395 / 621 / 871 / 734 img/s at 4 / 8 / 16 / 32 workers — it peaks at 16 and
falls at 32, and the peak is still only 34% of the 2,576 img/s compute ceiling.
Tuning the CPU loader cannot close the gap; moving the work off the CPU can.

## Superseded — do not plot

`weak_*.log`, `weakexcl_*.log`, `weakrerun_*.log` are the 4 Nov weak sweep.
Kept for the record only. The same configuration measured 1,168 img/s that
night and 654 img/s on 30 Nov, so the filesystem was about 1.8× faster in
November and the two sessions cannot be put on one curve. Everything plotted
now comes from a single session for that reason.

`fig_efficiency.png`, `fig_speedup.png`, `fig_throughput.png`,
`fig_predicted_vs_measured.png` in this directory are the midterm versions.
The current ones are in `figures/`.

## Reproducing

```
bash slurm/week11_13.sh strong
python plot_results.py --runs_dir . --out_dir figures \
    --bandwidth_json results/rohan/nccl_results.json
python plot_weak_limit.py
```

Before plotting, move `out-pipe-*`, `out-workers-*` and any superseded sweep
directories out of the repo. `plot_results.py` globs for `history.json`
recursively, so anything left in an `out-*` directory becomes a point on the
curves. It skips `results/` by default, since that holds archived artifacts
rather than sweep output; `--include_results` reads it anyway.
