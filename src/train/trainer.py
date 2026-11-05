"""One training step and the full training loop with checkpointing and resume."""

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
    """Forward, loss, backward, update on one batch. Returns the loss as a plain number.

    amp_dtype=torch.bfloat16 turns on mixed precision: the forward pass runs in lower precision
    for speed and memory, while the loss and the weights stay in float32. bfloat16 needs no
    loss scaling, so there is no GradScaler.
    """
    model.train()  # dropout / batch-norm behave as in training
    images, masks = images.to(device), masks.to(device)

    optimizer.zero_grad(set_to_none=True)  # gradients add up across calls unless cleared
    with torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model(images)
    loss = segmentation_loss(logits.float(), masks, dice_weight)

    loss.backward()  # fills param.grad for every parameter
    optimizer.step()  # moves each parameter using its gradient and its group's learning rate
    scheduler.step()  # advance the learning-rate schedule by one step
    return loss.item()


def _save_atomically(contents: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    # Renaming is atomic, so a job killed mid-save cannot leave a half-written checkpoint.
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
    """The best model so far (best.pt). No optimizer or scheduler: it is only ever used for scoring
    and export, and AdamW's state alone is about twice the size of the weights.

    `scores` is the full val result (overall and per scene) of this model, so the final report can
    use it without scoring the val set a second time.
    """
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
    """Train for `total_steps` optimizer steps, scoring on val every `eval_every` steps.

    val_dataset must return (image, full_mask, scene), i.e. be built with return_full_mask=True.
    last.pt (to resume) and best.pt (best model plus its val scores) are written after val passes. If checkpoint_dir/last.pt exists, training resumes
    from it, so a cluster job killed at its time limit can be resubmitted to continue.
    Returns {"step": last step reached, "best_miou": best val mean IoU seen}.
    """
    # drop_last=True below yields len(dataset) // batch_size batches per pass. With fewer images than
    # one batch that is zero batches, `step` would never advance and the while-loop would spin forever.
    if len(train_dataset) < batch_size:
        raise ValueError(f"train set has {len(train_dataset)} images, fewer than batch_size={batch_size}")

    checkpoint_dir = Path(checkpoint_dir)
    model.to(device)
    optimizer = build_optimizer(model, lr=lr, head_lr_mult=head_lr_mult, weight_decay=weight_decay)
    scheduler = warmup_poly_schedule(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    step, best_miou = 0, -1.0
    if (checkpoint_dir / "last.pt").exists():
        step, best_miou = load_checkpoint(checkpoint_dir / "last.pt", model, optimizer, scheduler, device)
        # best.pt is written before last.pt, so a kill between the two writes leaves last.pt with an
        # out-of-date best score. best.pt stores its own score next to the weights it describes, so
        # it is the one to trust; otherwise a worse model could later overwrite the true best.
        if (checkpoint_dir / "best.pt").exists():
            best_miou = torch.load(checkpoint_dir / "best.pt", map_location="cpu")["best_miou"]
        log_fn(f"resumed from step {step} (best val mean IoU so far {best_miou:.4f})")

    # drop_last keeps every batch the same size; the order is reshuffled each pass over the data.
    # The shuffle has its own generator seeded with seed + step: a resumed job (step > 0) then gets a
    # different order than the one it started with, instead of replaying it from the first batch.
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
                # A NaN mean IoU (no labelled pixels in the scored frames) is never "greater", so the
                # first eval always writes best.pt: the run must end with a file to load. NaN is not
                # stored as the best score, otherwise no later score could ever beat it.
                miou = scores["mean_iou"]
                if not (checkpoint_dir / "best.pt").exists() or miou > best_miou:
                    if not math.isnan(miou):
                        best_miou = miou
                    save_best(checkpoint_dir / "best.pt", model, step, best_miou, result)
                save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, scheduler, step, best_miou)

            if step >= total_steps:
                break

    return {"step": step, "best_miou": best_miou}
