"""Experiment: b2_dice with plain cross-entropy. The only difference is dice_weight=0.

  CONFIG=configs.train.b2_ce sbatch scripts/train.sh

Compare against b2_dice (mIoU 0.7692): does the Dice term still help with the larger encoder?
"""

from dataclasses import replace

from configs.train.b2_dice import CONFIG as B2_DICE

CONFIG = replace(B2_DICE, run_name="b2_ce", dice_weight=0.0)
