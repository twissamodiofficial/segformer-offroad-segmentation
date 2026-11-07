#!/bin/bash
#SBATCH --job-name=seg_eval_test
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

# Final test-split evaluation of one finished run (from the repo root on the cluster):
#   RUN=b2_dice sbatch scripts/eval_test.sh
# RUN is a config name in configs/train/. Writes results/test_<run_name>.json and refuses to overwrite
# an existing one, so each model is scored on test once. Takes about 8 minutes on a GPU.

: "${RUN:?set RUN, e.g. RUN=b2_dice sbatch scripts/eval_test.sh}"

module load anaconda/25.5.1
eval "$(conda shell.bash hook)"
conda activate seg-cv   # same environment as training

cd "$SLURM_SUBMIT_DIR"

python -u -m scripts.eval_test --run "$RUN" --final

echo "Test evaluation finished for run $RUN"
