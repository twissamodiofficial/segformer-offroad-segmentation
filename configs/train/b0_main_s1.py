"""Seed repeat of b0_main (plain cross-entropy): identical except seed=1.

  CONFIG=configs.train.b0_main_s1 sbatch scripts/train.sh

Compared with b0_main (seed 0) this measures how much the score moves from the seed alone.
"""

from dataclasses import replace

from configs.train.b0_main import CONFIG as MAIN

CONFIG = replace(MAIN, run_name="b0_main_s1", seed=1)
