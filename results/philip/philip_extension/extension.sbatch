#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --account=m4431_g
#SBATCH --time=01:00:00
#SBATCH --job-name=asl-philip-ext
#SBATCH --output=logs/philip-ext-%A_%a.out

set -eo pipefail
module load python/3.13-26.11.0
source "$SCRATCH/perlmutter-class/dist_dl/bin/activate"
cd "$SCRATCH/asl/repo"
export PYTHONUNBUFFERED=1

# Check CUDA on each allocated rank before launching the experiment.
srun --ntasks=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
    python -c 'import os, torch; assert torch.cuda.is_available(), "CUDA unavailable"; torch.cuda.set_device(int(os.environ["SLURM_LOCALID"])); print("CUDA ready:", torch.cuda.get_device_name())'

python -u results/philip/philip_extension/run_extension.py \
    --case "$SLURM_ARRAY_TASK_ID" --target-seconds 420
