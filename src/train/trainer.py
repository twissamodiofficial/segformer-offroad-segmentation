"""Training loop with periodic validation, best/last checkpoints and resume."""

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.eval.evaluate import evaluate
from src.train.loss import segmentation_loss
from src.train.optim import build_optimizer, warmup_poly_schedule


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    images: torch.Tensor,
    masks: torch.Tensor,
    device: str = "cpu",
    amp_dtype: torch.dtype | None = None,
    dice_weight: float = 0.0,
) -> float:
    """One forward, backward and update on a batch. Returns the loss.

    amp_dtype turns on autocast for the forward pass; the loss and the weights stay in float32.
    bfloat16 needs no gradient scaling.
    """
    model.train()
    images, masks = images.to(device), masks.to(device)

    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model(images)
    loss = segmentation_loss(logits.float(), masks, dice_weight)

    loss.backward()
    optimizer.step()
    scheduler.step()
    return loss.item()


def _save_atomically(contents: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    # Rename is atomic, so a job killed mid-save leaves no half-written checkpoint.
    temporary.replace(path)


def save_checkpoint(path: Path, model, optimizer, scheduler, step: int, best_miou: float) -> None:
    """Everything needed to resume training (last.pt)."""
    _save_atomically(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "best_miou": best_miou,
        },
        path,
    )


def save_best(path: Path, model, step: int, best_miou: float, scores: dict) -> None:
    """Best model so far (best.pt): weights and the validation scores of that model, no optimizer state."""
    _save_atomically({"model": model.state_dict(), "step": step, "best_miou": best_miou, "scores": scores}, path)


def load_checkpoint(path: Path, model, optimizer, scheduler, device: str) -> tuple[int, float]:
    """Restore model, optimizer and scheduler in place. Returns (step, best_miou)."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint["step"], checkpoint["best_miou"]


def train(
    model: torch.nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    checkpoint_dir: str,
    total_steps: int,
    warmup_steps: int,
    batch_size: int = 8,
    lr: float = 6e-5,
    head_lr_mult: float = 10.0,
    weight_decay: float = 0.01,
    dice_weight: float = 0.0,
    eval_every: int = 1000,
    eval_batch_size: int = 4,
    log_every: int = 50,
    device: str = "cpu",
    amp_dtype: torch.dtype | None = None,
    num_workers: int = 0,
    num_classes: int = 8,
    seed: int = 0,
    log_fn=print,
) -> dict:
    """Train for total_steps optimizer steps, validating every eval_every steps.

    val_dataset must be built with return_full_mask=True. best.pt (highest validation mean IoU, with
    its scores) and last.pt (for resuming) are written after each validation pass; if last.pt exists
    in checkpoint_dir, training continues from it.
    Returns {"step": last step, "best_miou": best validation mean IoU}.
    """
    # With drop_last=True a dataset smaller than one batch yields no batches and the loop never ends.
    if len(train_dataset) < batch_size:
        raise ValueError(f"train set has {len(train_dataset)} images, fewer than batch_size={batch_size}")

    checkpoint_dir = Path(checkpoint_dir)
    model.to(device)
    optimizer = build_optimizer(model, lr=lr, head_lr_mult=head_lr_mult, weight_decay=weight_decay)
    scheduler = warmup_poly_schedule(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    step, best_miou = 0, -1.0
    if (checkpoint_dir / "last.pt").exists():
        step, best_miou = load_checkpoint(checkpoint_dir / "last.pt", model, optimizer, scheduler, device)
        # best.pt is written before last.pt, so after a kill in between last.pt can hold an older best
        # score. best.pt is authoritative; otherwise a worse model could overwrite the true best.
        if (checkpoint_dir / "best.pt").exists():
            best_miou = torch.load(checkpoint_dir / "best.pt", map_location="cpu")["best_miou"]
        log_fn(f"resumed from step {step} (best val mean IoU so far {best_miou:.4f})")

    # Seeded with seed + step so a resumed job does not replay the shuffle it started with.
    shuffle_generator = torch.Generator().manual_seed(seed + step)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True,
                        num_workers=num_workers, generator=shuffle_generator)
    recent_losses: list[float] = []

    while step < total_steps:
        for images, masks in loader:
            recent_losses.append(
                train_step(model, optimizer, scheduler, images, masks, device, amp_dtype, dice_weight))
            step += 1

            if step % log_every == 0:
                log_fn({"step": step, "train_loss": sum(recent_losses) / len(recent_losses),
                        "lr": optimizer.param_groups[0]["lr"]})
                recent_losses.clear()

            if step % eval_every == 0 or step == total_steps:
                result = evaluate(model, val_dataset, device, eval_batch_size, num_workers, num_classes)
                scores = result["overall"]
                log_fn({"step": step, "val_mean_iou": scores["mean_iou"], "val_mean_dice": scores["mean_dice"],
                        "val_pixel_accuracy": scores["pixel_accuracy"], "val_iou": scores["iou"].tolist()})
                # NaN never compares greater, so the first evaluation is what creates best.pt, and
                # NaN is not stored as the best score (nothing could beat it afterwards).
                miou = scores["mean_iou"]
                if not (checkpoint_dir / "best.pt").exists() or miou > best_miou:
                    if not math.isnan(miou):
                        best_miou = miou
                    save_best(checkpoint_dir / "best.pt", model, step, best_miou, result)
                save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, scheduler, step, best_miou)

            if step >= total_steps:
                break

    return {"step": step, "best_miou": best_miou}
