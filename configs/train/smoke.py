"""Tiny local run to check the pipeline end to end (CPU, a few minutes).

  .venv/bin/python -m scripts.train --config configs.train.smoke
"""

from src.train.config import TrainConfig

CONFIG = TrainConfig(
    run_name="smoke",
    model="b0",
    steps=6,
    batch_size=2,
    eval_every=3,
    log_every=1,
    train_limit=40,
    val_limit=8,
    wandb="off",
)
