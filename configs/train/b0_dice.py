"""Experiment: b0_main plus a Dice term in the loss. The only difference is dice_weight.

  CONFIG=configs.train.b0_dice sbatch scripts/train.sh

Compare against b0_main (val mIoU 0.7195), especially the per-class IoU of human and obstacle.
"""

from src.train.config import TrainConfig

CONFIG = TrainConfig(
    run_name="b0_dice",  # also the wandb run id: never reuse a name, and never delete the run if you may resume it
    model="b0",
    steps=14000,
    batch_size=8,
    eval_every=1000,
    log_every=50,
    num_workers=6,
    amp=True,
    wandb="online",
    dice_weight=1.0,  # loss = cross-entropy + 1.0 * Dice loss
)
