#!/bin/bash
# Large-batch study: plain AdamW vs linear-LR-scaled AdamW vs LARS,
# at global batch 256, 1024 and 4096. MobileNetV2, block split, 20 epochs.
#
#   bash slurm/batch_study.sh            # all 9 runs
#   bash slurm/batch_study.sh min        # runbook minimum: plain recipe only (3 runs)
#   bash slurm/batch_study.sh plain      # or: scaled | lars   (one recipe, 3 runs)
#   bash slurm/batch_study.sh demo       # ResNet-18 checkpoint for the side-by-side demo (1 GPU)
#   DRY=1 bash slurm/batch_study.sh      # print the sbatch commands, submit nothing
#   ONLY_GB=256 bash slurm/batch_study.sh lars   # one batch size only (e.g. to resubmit one run)
#   BIG_QOS=debug bash slurm/batch_study.sh lars   # 4- and 16-GPU jobs in the debug QOS
#                                                  # (starts fast, 30-min cap) if regular is slow
#
# WHY THIS REPLACES `bash slurm/week11_13.sh batch`
# -------------------------------------------------
# week11_13.sh runs every batch size on 4 GPUs. That has two problems:
#
#  1. Global batch 4096 on 4 GPUs is 1024 images per GPU. MobileNetV2 in fp32
#     peaks at 20.2 GB at 256 per GPU (logs/baseline_mobilenet_v2.log), so 1024
#     needs ~80 GB and all three 4096 jobs die with CUDA out-of-memory on a
#     40 GB A100.
#  2. train_asl.py's --scale_lr multiplies the LR by world_size, not by batch
#     size. With world_size fixed at 4, the "scaled" recipe gets the same 4x LR
#     at 256, 1024 and 4096, so it is not the linear scaling rule at all.
#
# The fix, without touching train_asl.py: hold the per-GPU batch at 256 (the
# same as the baselines and the weak sweep) and grow the GPU count instead:
#
#     global batch   256 -> 1 GPU  (shared QOS)
#                   1024 -> 4 GPUs (1 node)
#                   4096 -> 16 GPUs (4 nodes)
#
# Now world_size == global_batch / 256, so --scale_lr IS the linear rule
# (lr x1, x4, x16), every run fits in memory, and BatchNorm sees 256 images
# per GPU in every run, which removes a confound the 4-GPU design had.
#
# Peak learning rates this produces:
#     plain   AdamW  1e-3 at every batch size (1 warm-up epoch, the default)
#     scaled  AdamW  1e-3, 4e-3, 1.6e-2   (2 warm-up epochs)
#     lars    LARS   0.25, 1.0, 4.0        (2 warm-up epochs; 4.0 at 4096 is the
#                                           value the README gives for LARS)
set -euo pipefail

MODE=${1:-all}
DATA_ROOT=${DATA_ROOT:-$SCRATCH/asl/asl_alphabet_train/asl_alphabet_train}
SPLITS=${SPLITS:-splits_block}
ACCOUNT=${ACCOUNT:-m4431_g}
EPOCHS=${EPOCHS:-20}
PER_GPU=256
DRY=${DRY:-0}
BIG_QOS=${BIG_QOS:-regular}   # QOS for the 4- and 16-GPU jobs
# Python module loaded inside every job before the venv. NERSC retires module
# versions; if this one is gone, pick one from `module avail python`, or set
# PY_MODULE=none if the venv works on its own (preflight below tells you).
PY_MODULE=${PY_MODULE:-python/3.12-26.1.0}
VENV=${VENV:-$SCRATCH/perlmutter-class/dist_dl}

# ---- preflight: catch a purged dataset or the wrong directory in 2 seconds ----
[ -f "$SPLITS/train.txt" ] || { echo "run this from the repo root ($SPLITS/train.txt not found)"; exit 1; }
[ -x ./run_ddp.sh ] || chmod +x ./run_ddp.sh
missing=0
while IFS=$'\t' read -r rel _; do
    [ -e "$DATA_ROOT/$rel" ] || missing=$((missing + 1))
done < <(head -n 200 "$SPLITS/train.txt")
if [ "$missing" -gt 0 ]; then
    echo "PREFLIGHT FAILED: $missing of the first 200 training images are missing under"
    echo "  $DATA_ROOT"
    echo "Your \$SCRATCH was probably purged. Re-download the dataset (README step 2) first."
    exit 1
fi
echo "preflight ok: dataset found at $DATA_ROOT"

# The jobs run `module load $PY_MODULE && source venv`; if either fails there,
# every job dies in 5 seconds. Test both here, the same way, before submitting.
if [ "$PY_MODULE" != none ]; then
    if ! bash -lc "module load $PY_MODULE" >/dev/null 2>&1; then
        echo "PREFLIGHT FAILED: 'module load $PY_MODULE' does not work."
        echo "  See what exists:  module avail python"
        echo "  Then rerun with:  PY_MODULE=<one of those> bash slurm/batch_study.sh ..."
        echo "  or, if the venv runs without it:  PY_MODULE=none bash slurm/batch_study.sh ..."
        exit 1
    fi
    LOAD_PY="module load $PY_MODULE && "
else
    LOAD_PY=""
fi
if ! bash -lc "${LOAD_PY}source '$VENV/bin/activate' && python -c 'import torch, torchvision'" >/dev/null 2>&1; then
    echo "PREFLIGHT FAILED: the venv at $VENV cannot import torch/torchvision"
    echo "  (with PY_MODULE=$PY_MODULE). Rebuild it -- see the Part 0 setup runbook."
    exit 1
fi
echo "preflight ok: ${LOAD_PY:+$PY_MODULE + }venv imports torch"
mkdir -p logs

submit() {   # submit <recipe> <global_batch> <extra train_asl.py flags...>
    local recipe=$1 gb=$2; shift 2
    local ngpu=$(( gb / PER_GPU ))
    local gpn=$(( ngpu < 4 ? ngpu : 4 ))
    local nodes=$(( (ngpu + 3) / 4 ))
    local qos; qos=$([ "$ngpu" -le 2 ] && echo shared || echo "$BIG_QOS")
    # 1 GPU: the Week 10 baseline took 20 min, but plain-256 here took 39.6 min
    # (640 img/s vs 1266 on a busier shared node) and nearly hit a 40-min limit.
    # history.json is only written at the end, so a timeout loses the RESULT.
    # 4 and 16 GPUs: under 15 min even at half speed; 30 min also fits debug QOS.
    local tlim; tlim=$([ "$ngpu" -eq 1 ] && echo 01:30:00 || echo 00:30:00)
    local name="asl-batch-${recipe}-${gb}"
    local out="out-batch-${recipe}-${gb}"

    if [ -n "${ONLY_GB:-}" ] && [ "$gb" != "$ONLY_GB" ]; then return; fi
    if [ -e "$out/history.json" ]; then
        echo "skip:   $name ($out/history.json already exists; delete it to rerun)"
        return
    fi
    echo "submit: $name  ${ngpu} GPU(s) on ${nodes} node(s), ${qos} QOS, ${tlim}"

    local cmd=(sbatch --nodes="$nodes" --ntasks="$ngpu" --ntasks-per-node="$gpn"
        --qos="$qos" --constraint=gpu --account="$ACCOUNT"
        --gpus-per-node="$gpn" --cpus-per-task=32 --time="$tlim"
        --job-name="$name" --output="logs/slurm-${name}-%j.out"
        --wrap="${LOAD_PY}source $VENV/bin/activate && \
srun -n $ngpu --cpus-per-task 32 --gpus-per-node $gpn ./run_ddp.sh train_asl.py \
  --splits_dir $SPLITS --data_root '$DATA_ROOT' --model ${MODEL:-mobilenet_v2} \
  --batch_size $PER_GPU --epochs $EPOCHS --precision fp32 --workers 8 \
  --target_acc 0.95 ${TAG_FLAG:---tag batch${recipe}} --out_dir $out $* \
  2>&1 | tee logs/batch_${recipe}_${gb}.log")
    if [ "$DRY" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
}

plain()  { for gb in 256 1024 4096; do submit plain  "$gb" --optimizer adamw; done; }
scaled() { for gb in 256 1024 4096; do submit scaled "$gb" --optimizer adamw --scale_lr --warmup_epochs 2; done; }
lars()   { for gb in 256 1024 4096; do submit lars   "$gb" --optimizer lars --lr 0.25 --scale_lr --warmup_epochs 2; done; }

demo_r18() {
    # Not part of the study: a ResNet-18 checkpoint so demo.py --ckpt2 can show
    # both models side by side. Same recipe as the Week 10 baseline (98.0% val).
    # Writes out-batch-resnet18demo-256 with tag "demo", so plot_batch_study.py ignores it.
    MODEL=resnet18 TAG_FLAG="--tag demo" submit resnet18demo 256 --optimizer adamw
}

case "$MODE" in
    demo)        demo_r18 ;;
    all)         plain; scaled; lars ;;
    min|plain)   plain ;;
    scaled)      scaled ;;
    lars)        lars ;;
    *) echo "usage: $0 [all|min|plain|scaled|lars|demo]"; exit 1 ;;
esac

cat <<'EOF'

Watch:    squeue -u "$USER"
Results:  grep -h "^RESULT " logs/batch_*.log
Figures:  python plot_batch_study.py
EOF
