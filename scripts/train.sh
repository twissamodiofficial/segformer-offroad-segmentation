#!/bin/bash
#SBATCH --job-name=seg_train
#SBATCH --output=output_%x_%j.out
#SBATCH --error=error_%x_%j.err
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=30G
#SBATCH --time=06:00:00

# Usage (from the repo root on the cluster):
#   CONFIG=configs.train.timing_b0 sbatch scripts/train.sh
# CONFIG is a module in configs/train/. If the job hits the time limit, submit the same command again:
# training resumes from last.pt. Run one job at a time (one GPU).

: "${CONFIG:?set CONFIG, e.g. CONFIG=configs.train.timing_b0 sbatch scripts/train.sh}"

module load anaconda/25.5.1
eval "$(conda shell.bash hook)"
conda activate seg-cv   # name of the conda environment created for this project

cd "$SLURM_SUBMIT_DIR"

python -u -m scripts.train --config "$CONFIG"

echo "Job completed for config $CONFIG"
