#!/bin/bash
#SBATCH --job-name=seg_confusion
#SBATCH --output=output_%x_%j.out
#SBATCH --error=error_%x_%j.err
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=30G
#SBATCH --time=01:00:00

# Confusion matrices of a trained run on the VALIDATION split (from the repo root on the cluster):
#   RUN=b2_dice MODEL=b2 sbatch scripts/confusion_matrix.sh
# RUN is the checkpoint folder name in checkpoints/, MODEL the encoder size it was trained as (b0 or b2).
# Writes results/confusion_<RUN>_val.json, .npz and two .png heatmaps. Takes a few minutes on a GPU.

: "${RUN:?set RUN and MODEL, e.g. RUN=b2_dice MODEL=b2 sbatch scripts/confusion_matrix.sh}"
: "${MODEL:?set RUN and MODEL, e.g. RUN=b2_dice MODEL=b2 sbatch scripts/confusion_matrix.sh}"

module load anaconda/25.5.1
eval "$(conda shell.bash hook)"
conda activate seg-cv   # same environment as training

cd "$SLURM_SUBMIT_DIR"

python -u -m scripts.confusion_matrix --checkpoint "checkpoints/$RUN/best.pt" --model "$MODEL" --num-workers 6

echo "Confusion matrix finished for run $RUN"
