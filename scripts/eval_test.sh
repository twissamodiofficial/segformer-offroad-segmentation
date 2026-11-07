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
# RUN is the config name in configs/train/. It scores checkpoints/<run_name>/best.pt on the TEST split
# and writes results/test_<run_name>.json. Takes about 8 minutes on a GPU.
# This is meant to run ONCE. scripts/eval_test.py refuses to overwrite an existing result file, so a
# second submission fails without changing the first result. Choose the run using validation scores only.

: "${RUN:?set RUN, e.g. RUN=b2_dice sbatch scripts/eval_test.sh}"

module load anaconda/25.5.1
eval "$(conda shell.bash hook)"
conda activate seg-cv   # same environment as training

cd "$SLURM_SUBMIT_DIR"

python -u -m scripts.eval_test --run "$RUN" --final

echo "Test evaluation finished for run $RUN"
