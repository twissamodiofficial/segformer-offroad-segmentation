"""Optimizer and learning-rate schedule for fine-tuning SegFormer."""

import torch


def build_optimizer(
    model: torch.nn.Module,
    lr: float = 6e-5,
    head_lr_mult: float = 10.0,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    """AdamW with a larger learning rate for the new decode head than for the pretrained encoder.

    Biases and norm-layer weights (1-D tensors) get no weight decay. Parameter names are expected
    to start with "model.segformer." (encoder) or "model.decode_head." (head), as in SegformerLogits.
    """
    groups: dict[tuple[bool, bool], list] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not name.startswith(("model.segformer.", "model.decode_head.")):
            raise ValueError(f"unexpected parameter name: {name}")
        is_head = name.startswith("model.decode_head.")
        no_decay = param.ndim <= 1
        groups.setdefault((is_head, no_decay), []).append(param)

    param_groups = [
        {
            "params": params,
            "lr": lr * (head_lr_mult if is_head else 1.0),
            "weight_decay": 0.0 if no_decay else weight_decay,
        }
        for (is_head, no_decay), params in groups.items()
    ]
    return torch.optim.AdamW(param_groups)


def warmup_poly_schedule(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int, power: float = 1.0
) -> torch.optim.lr_scheduler.LambdaLR:
    """Learning-rate factor: ramps up linearly over warmup_steps, then decays as (1 - t/T)^power.

    Call scheduler.step() once per optimizer step (not per epoch). Each group keeps its own base
    rate, so the head stays 10x the encoder throughout.
    """

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 1.0 - progress) ** power

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
