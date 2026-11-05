"""Short run on the cluster to measure step time and val time. Results are not meaningful.

  CONFIG=configs.train.timing_b0 sbatch scripts/train.sh
"""

from src.train.config import TrainConfig

CONFIG = TrainConfig(
    run_name="timing_b0_v2",  # v1 was deleted on wandb, and wandb never lets a deleted run id be reused
    model="b0",
    steps=300,
    batch_size=8,
    eval_every=150,
    log_every=10,
    num_workers=6,
    amp=True,
    wandb="online",
)
