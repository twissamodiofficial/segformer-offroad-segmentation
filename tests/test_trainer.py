import math

import pytest
import torch
from torch.utils.data import Dataset

from src.train.optim import build_optimizer, warmup_poly_schedule
from src.train.trainer import save_best, save_checkpoint, train


class TinyNet(torch.nn.Module):
    """Parameter names follow SegformerLogits: model.segformer.* and model.decode_head.*."""

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.segformer = torch.nn.Conv2d(3, 8, 3, padding=1)
        self.model.decode_head = torch.nn.Conv2d(8, 3, 1)

    def forward(self, images):
        return self.model.decode_head(torch.relu(self.model.segformer(images)))


class TrainData(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        return torch.randn(3, 8, 8, generator=generator), torch.randint(0, 3, (8, 8), generator=generator)


class ValData(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(100 + index)
        return torch.randn(3, 4, 4, generator=generator), torch.randint(0, 3, (8, 8), generator=generator), f"s{index % 2}"


def run(tmp_path, total_steps, **kwargs):
    logs = []
    torch.manual_seed(0)
    result = train(TinyNet(), TrainData(), ValData(), tmp_path, total_steps=total_steps, warmup_steps=2,
                   batch_size=4, lr=1e-2, eval_every=3, log_every=1, num_classes=3, log_fn=logs.append, **kwargs)
    return result, logs


def test_training_saves_last_and_best_checkpoints(tmp_path):
    result, logs = run(tmp_path, total_steps=6)
    assert result["step"] == 6
    assert (tmp_path / "last.pt").exists() and (tmp_path / "best.pt").exists()
    assert sum("val_mean_iou" in entry for entry in logs if isinstance(entry, dict)) == 2  # steps 3 and 6


def test_best_checkpoint_is_written_even_when_val_mean_iou_is_nan(tmp_path):
    class AllIgnoredValData(ValData):
        def __getitem__(self, index):
            image, _, scene = super().__getitem__(index)
            return image, torch.full((8, 8), 255), scene  # no labelled pixel, so mean IoU is NaN

    result = train(TinyNet(), TrainData(), AllIgnoredValData(), tmp_path, total_steps=6, warmup_steps=2,
                   batch_size=4, lr=1e-2, eval_every=3, log_every=1, num_classes=3, log_fn=lambda entry: None)
    assert (tmp_path / "best.pt").exists()
    assert result["best_miou"] == -1.0  # NaN was not stored as the best score


def test_resumed_run_does_not_replay_the_shuffle_it_started_with(tmp_path):
    seen = []

    class RecordingTrainData(TrainData):
        def __getitem__(self, index):
            seen.append(index)
            return super().__getitem__(index)

    def run_recording(total_steps):
        seen.clear()
        train(TinyNet(), RecordingTrainData(), ValData(), tmp_path, total_steps=total_steps, warmup_steps=2,
              batch_size=4, lr=1e-2, eval_every=3, log_every=1, num_classes=3, log_fn=lambda entry: None)
        return list(seen)

    first_run = run_recording(total_steps=3)  # saves last.pt at step 3
    resumed_run = run_recording(total_steps=6)
    assert first_run[:8] != resumed_run[:8]  # 8 images = one pass over the data in each run


def test_resume_continues_from_the_saved_step(tmp_path):
    run(tmp_path, total_steps=6)
    result, logs = run(tmp_path, total_steps=9)
    assert result["step"] == 9
    train_steps = [e["step"] for e in logs if isinstance(e, dict) and "train_loss" in e]
    assert train_steps == [7, 8, 9]  # steps 1-6 were not repeated
    assert any(isinstance(e, str) and e.startswith("resumed from step 6") for e in logs)


def test_resume_takes_best_score_from_best_checkpoint_when_last_is_stale(tmp_path):
    # Simulate a kill between the two writes: best.pt (0.60) is newer than last.pt (0.50).
    net = TinyNet()
    optimizer = build_optimizer(net, lr=1e-2, head_lr_mult=10.0, weight_decay=0.01)
    scheduler = warmup_poly_schedule(optimizer, total_steps=6, warmup_steps=2)
    save_best(tmp_path / "best.pt", net, step=6, best_miou=0.60, scores={})
    save_checkpoint(tmp_path / "last.pt", net, optimizer, scheduler, step=6, best_miou=0.50)
    result, _ = run(tmp_path, total_steps=6)  # already at step 6, so nothing is trained
    assert result["best_miou"] == 0.60


def test_train_set_smaller_than_one_batch_is_rejected_instead_of_hanging(tmp_path):
    with pytest.raises(ValueError, match="fewer than batch_size"):
        train(TinyNet(), TrainData(), ValData(), tmp_path, total_steps=6, warmup_steps=2,
              batch_size=16, num_classes=3, log_fn=lambda entry: None)  # TrainData has 8 images


def test_best_checkpoint_holds_scores_and_no_optimizer_state(tmp_path):
    run(tmp_path, total_steps=6)
    best = torch.load(tmp_path / "best.pt")
    assert set(best) == {"model", "step", "best_miou", "scores"}  # no optimizer or scheduler
    assert set(best["scores"]) == {"overall", "per_scene"}
    assert best["scores"]["overall"]["mean_iou"] == best["best_miou"]  # the scores belong to the best step



def test_training_with_a_dice_term_runs_and_logs_finite_losses(tmp_path):
    result, logs = run(tmp_path, total_steps=6, dice_weight=1.0)
    losses = [e["train_loss"] for e in logs if isinstance(e, dict) and "train_loss" in e]
    assert result["step"] == 6 and len(losses) == 6
    assert all(math.isfinite(loss) for loss in losses)
