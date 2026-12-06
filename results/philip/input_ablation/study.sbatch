#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=regular
#SBATCH --account=m4431_g
#SBATCH --time=00:30:00
#SBATCH --job-name=asl-philip-input
#SBATCH --output=results/philip/input_ablation/logs/slurm-%A_%a.out

set -eo pipefail
module load python/3.13-26.11.0
source "$SCRATCH/perlmutter-class/dist_dl/bin/activate"
cd "$SCRATCH/asl/repo"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8

srun --ntasks=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
    python -c 'import os, torch; assert torch.cuda.is_available(), "CUDA unavailable"; torch.cuda.set_device(int(os.environ["SLURM_LOCALID"])); print("CUDA ready:", torch.cuda.get_device_name())'

python -u results/philip/input_ablation/run_study.py --case "$SLURM_ARRAY_TASK_ID"
