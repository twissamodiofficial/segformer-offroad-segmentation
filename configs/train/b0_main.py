"""Main SegFormer-B0 run: about 20 epochs of GOOSE train (5471 frames / batch 8 = 683 steps per epoch).

  CONFIG=configs.train.b0_main sbatch scripts/train.sh

Sized from the timing run (300 steps + 2 val passes took 6 min 8 s): this should take 3-5 hours,
inside the cluster's 6-hour limit per job. If a job is cut off, submit the same command again and
it resumes from checkpoints/b0_main/last.pt (written after every val pass).
"""

from src.train.config import TrainConfig

CONFIG = TrainConfig(
    run_name="b0_main",  # also the wandb run id: never reuse a name, and never delete the run if you may resume it
    model="b0",
    steps=14000,
    batch_size=8,
    eval_every=1000,
    log_every=50,
    num_workers=6,
    amp=True,
    wandb="online",
)
