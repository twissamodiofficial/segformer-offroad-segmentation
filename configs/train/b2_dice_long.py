"""Experiment: b2_dice trained twice as long (28,000 steps instead of 14,000).

  CONFIG=configs.train.b2_dice_long sbatch scripts/train.sh

Compare against b2_dice (mIoU 0.7692): is B2 still improving with more training? Evaluating every
2,000 steps instead of 1,000 keeps the number of (slow) validation passes at 14, as in b2_dice.
The warmup defaults to 1% of the steps, so it is 280 steps here instead of 140, and the learning
rate decays over the longer run.
"""

from dataclasses import replace

from configs.train.b2_dice import CONFIG as B2_DICE

CONFIG = replace(B2_DICE, run_name="b2_dice_long", steps=28000, eval_every=2000)
