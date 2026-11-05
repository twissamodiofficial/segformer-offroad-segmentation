import math

import pytest
import torch

from src.train.loss import segmentation_loss
from src.train.optim import build_optimizer, warmup_poly_schedule


class TinyModel(torch.nn.Module):
    """Same parameter names as SegformerLogits: model.segformer.* and model.decode_head.*."""

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.segformer = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
        self.model.decode_head = torch.nn.Linear(4, 3)


def test_loss_of_uniform_logits_is_log_of_class_count():
    logits = torch.zeros(2, 8, 4, 4)
    masks = torch.randint(0, 8, (2, 16, 16))
    assert segmentation_loss(logits, masks).item() == pytest.approx(math.log(8), rel=1e-4)


def test_loss_averages_over_the_non_ignored_pixels_only():
    logits = torch.randn(1, 3, 2, 2)
    masks = torch.ones(1, 8, 8, dtype=torch.long)
    masks[0, :, 4:] = 255  # right half ignored
    # Reference: per-pixel losses of the left half, averaged by hand. Ignored pixels must not count,
    # neither in the sum nor in the number we divide by.
    upsampled = torch.nn.functional.interpolate(logits, size=(8, 8), mode="bilinear", align_corners=False)
    per_pixel = torch.nn.functional.cross_entropy(upsampled, masks.clamp(max=2), reduction="none")
    expected = per_pixel[:, :, :4].mean()
    assert segmentation_loss(logits, masks).item() == pytest.approx(expected.item(), rel=1e-5)


def test_batch_of_only_ignored_pixels_gives_zero_loss_and_finite_gradients():
    logits = torch.randn(1, 3, 2, 2, requires_grad=True)
    loss = segmentation_loss(logits, torch.full((1, 8, 8), 255))
    loss.backward()
    assert loss.item() == 0.0
    assert torch.isfinite(logits.grad).all()


def test_head_gets_ten_times_the_encoder_rate_and_all_params_are_covered_once():
    model = TinyModel()
    optimizer = build_optimizer(model, lr=1e-3, head_lr_mult=10.0, weight_decay=0.01)
    rates = {group["lr"] for group in optimizer.param_groups}
    assert rates == {1e-3, 1e-2}
    in_optimizer = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(in_optimizer) == len(list(model.parameters()))
    assert len({id(p) for p in in_optimizer}) == len(in_optimizer)


def test_biases_and_norm_weights_get_no_weight_decay():
    optimizer = build_optimizer(TinyModel(), weight_decay=0.01)
    for group in optimizer.param_groups:
        assert group["weight_decay"] == (0.0 if group["params"][0].ndim <= 1 else 0.01)


def test_schedule_warms_up_then_decays_to_zero():
    model = TinyModel()
    optimizer = build_optimizer(model, lr=1.0, head_lr_mult=10.0)
    scheduler = warmup_poly_schedule(optimizer, total_steps=100, warmup_steps=10)
    seen = []
    for _ in range(100):
        seen.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert seen[0] < seen[5] < seen[9]  # warming up
    assert seen[9] == pytest.approx(1.0)  # warmup reaches the base rate on its last step
    assert seen[10] == pytest.approx(1.0)  # decay starts at full rate
    assert seen[-1] < 0.02  # almost zero at the end
    assert all(a >= b for a, b in zip(seen[10:], seen[11:]))  # only goes down


def test_train_step_lowers_the_loss_on_a_fixed_batch():
    from src.train.trainer import train_step

    class TinyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.segformer = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.model.decode_head = torch.nn.Conv2d(8, 3, 1)

        def forward(self, images):
            return self.model.decode_head(torch.relu(self.model.segformer(images)))

    torch.manual_seed(0)
    model = TinyNet()
    optimizer = build_optimizer(model, lr=1e-2)
    scheduler = warmup_poly_schedule(optimizer, total_steps=50, warmup_steps=2)
    images, masks = torch.randn(2, 3, 8, 8), torch.randint(0, 3, (2, 8, 8))
    losses = [train_step(model, optimizer, scheduler, images, masks) for _ in range(30)]
    assert losses[-1] < losses[0]
