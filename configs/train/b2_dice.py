"""Experiment: b0_dice with the larger MiT-B2 encoder. The only difference is the model.

  CONFIG=configs.train.b2_dice sbatch scripts/train.sh

Compare against b0_dice (seed 0: mIoU 0.7232). Run the model download once on a login node first
(see README/notes), since compute nodes may not reach the internet.
"""

from dataclasses import replace

from configs.train.b0_dice import CONFIG as B0_DICE

CONFIG = replace(B0_DICE, run_name="b2_dice", model="b2")
