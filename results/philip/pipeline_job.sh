#!/bin/bash
set -eo pipefail

module load python/3.13-26.11.0
source "$SCRATCH/perlmutter-class/dist_dl/bin/activate"
cd "$SCRATCH/asl/repo"

MODE=$1
MODEL=$2
N=$SLURM_NTASKS
DATA_ROOT="$SCRATCH/asl/asl_alphabet_train/asl_alphabet_train"

EXTRA=()
if [ "$MODE" = gpures ]; then
    EXTRA=(--gpu_resident)
fi

srun --ntasks="$N" --cpus-per-task=32 \
    --gpus-per-node="$N" --gpu-bind=none \
    bash ./run_ddp.sh train_asl.py \
    --splits_dir splits_block \
    --data_root "$DATA_ROOT" \
    --model "$MODEL" \
    --batch_size 256 --precision fp32 --workers 8 \
    --warmup_steps 50 --timed_steps 300 \
    --gpu_util --tag pipeline \
    "${EXTRA[@]}" \
    --out_dir "out-pipe-${MODE}-${MODEL}-${N}gpu" \
    2>&1 | tee "logs/pipe_${MODE}_${MODEL}_${N}gpu_${SLURM_JOB_ID}.log"
