"""Fine-tune SegFormer on GOOSE and record the best validation scores.

Run from the repo root, with all settings in a Python config module (see configs/train/):
  .venv/bin/python -m scripts.train --config configs.train.smoke
Re-running with the same run_name resumes from checkpoints/<run_name>/last.pt.
The test split is never used here.
"""

import argparse
import dataclasses
import datetime
import json
from pathlib import Path

import torch
from torch.utils.data import Subset

from src.data.dataset import GooseSegmentationDataset
from src.eval.report import to_plain
from src.labels import CLASS_NAMES
from src.models.segformer import SegformerLogits
from src.train.config import MODEL_CHECKPOINTS, load_config
from src.train.trainer import train


def make_log_fn(config):
    """Print everything (so the Slurm .out file has it) and send metrics to wandb if enabled."""
    run = None
    if config.wandb != "off":
        import wandb  # imported here so runs without wandb do not need it installed

        run = wandb.init(project="goose-segformer", name=config.run_name, config=dataclasses.asdict(config),
                         mode=config.wandb, resume="allow", id=config.run_name)
        # Plot against our own "step" value rather than wandb's internal counter. A resumed job logs
        # steps it already logged before the interruption; with wandb's counter those points would be
        # dropped as "going backwards", with our x-axis they are kept.
        run.define_metric("step")
        run.define_metric("*", step_metric="step")

    def log(entry):
        print(entry, flush=True)
        if run is not None and isinstance(entry, dict):
            entry = dict(entry)
            for name, iou in zip(CLASS_NAMES, entry.pop("val_iou", [])):
                entry[f"val_iou/{name}"] = iou
            run.log(entry)

    return log, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="config module, e.g. configs.train.smoke (a file in configs/train/)")
    config = load_config(parser.parse_args().config)

    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if config.amp and device == "cuda" else None
    warmup_steps = config.resolved_warmup_steps()
    print(f"device {device}, {config}", flush=True)

    train_dataset = GooseSegmentationDataset("train", augment=config.augment)
    val_dataset = GooseSegmentationDataset("val", return_full_mask=True)
    # `is not None`, not truthiness: 0 is a real (if useless) value and must not silently mean "no limit".
    if config.train_limit is not None:
        train_dataset = Subset(train_dataset, range(config.train_limit))
    if config.val_limit is not None:
        val_dataset = Subset(val_dataset, range(config.val_limit))

    model = SegformerLogits(MODEL_CHECKPOINTS[config.model])
    checkpoint_dir = Path(config.checkpoint_root) / config.run_name
    log_fn, run = make_log_fn(config)

    outcome = train(
        model, train_dataset, val_dataset, checkpoint_dir,
        total_steps=config.steps, warmup_steps=warmup_steps, batch_size=config.batch_size,
        lr=config.lr, head_lr_mult=config.head_lr_mult, weight_decay=config.weight_decay,
        dice_weight=config.dice_weight, eval_every=config.eval_every, log_every=config.log_every, device=device, amp_dtype=amp_dtype,
        num_workers=config.num_workers, num_classes=len(CLASS_NAMES),
        seed=config.seed, log_fn=log_fn,
    )
    print("train() returned", outcome, flush=True)

    # Scores of the best checkpoint on val (never test), recorded in results/. best.pt already holds
    # them from the eval that picked it, so the val set is not scored a second time.
    best = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    model.load_state_dict(best["model"])  # needed for the Hugging Face copy at the end
    result = best["scores"]
    record = {
        "model": f"SegFormer-{config.model.upper()} fine-tuned ({MODEL_CHECKPOINTS[config.model]})",
        "settings": dataclasses.asdict(config),
        "best_step": best["step"],
        "split": "val",
        "frames": len(val_dataset),
        "date": datetime.date.today().isoformat(),
        "class_names": CLASS_NAMES,
        "overall": to_plain(result["overall"]),
        "per_scene": {scene: to_plain(scores) for scene, scores in result["per_scene"].items()},
    }
    out = Path("results") / f"train_{config.run_name}_val.json"
    out.write_text(json.dumps(record, indent=2))
    print("saved", out, flush=True)
    # A Hugging Face copy of the best model (weights + config with our class names) for reuse.
    model.model.save_pretrained(checkpoint_dir / "best_hf")

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
