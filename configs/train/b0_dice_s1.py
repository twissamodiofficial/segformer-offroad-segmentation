"""Seed repeat of b0_dice (cross-entropy + Dice): identical except seed=1.

  CONFIG=configs.train.b0_dice_s1 sbatch scripts/train.sh
"""

from dataclasses import replace

from configs.train.b0_dice import CONFIG as DICE

CONFIG = replace(DICE, run_name="b0_dice_s1", seed=1)
