"""Training settings. One Python file per experiment in configs/train/, each defining CONFIG."""

import importlib
from dataclasses import dataclass

MODEL_CHECKPOINTS = {"b0": "nvidia/mit-b0", "b2": "nvidia/mit-b2"}


def _check_whole_number(name: str, value, minimum: int) -> None:
    # bool is a subclass of int in Python, so `True` would otherwise pass as 1. 1e3 is a float in
    # Python (1000.0), so it is rejected too: a step count must be a whole number.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{name}={value!r}' is not a whole number (write 1000, not 1e3)")
    if value < minimum:
        raise ValueError(f"'{name}={value}' must be at least {minimum}")


def _check_number(name: str, value, allow_zero: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}={value!r}' is not a number")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"'{name}={value}' must be {'zero or ' if allow_zero else ''}greater than zero")


@dataclass
class TrainConfig:
    run_name: str  # checkpoints go to <checkpoint_root>/<run_name>/; reuse the name to resume
    steps: int  # total optimizer steps
    model: str = "b0"
    warmup_steps: int | None = None  # None: 1% of steps, at least 10
    batch_size: int = 8
    lr: float = 6.0e-5  # encoder rate; the head gets lr * head_lr_mult
    head_lr_mult: float = 10.0
    weight_decay: float = 0.01
    dice_weight: float = 0.0  # loss = cross-entropy + dice_weight * Dice loss; 0 is plain cross-entropy
    eval_every: int = 1000
    log_every: int = 50
    num_workers: int = 0
    amp: bool = False  # bfloat16 mixed precision, GPU only
    augment: bool = True
    wandb: str = "off"  # off | offline | online
    seed: int = 0
    train_limit: int | None = None  # use only the first N train frames (smoke runs)
    val_limit: int | None = None  # use only the first N val frames (smoke runs)
    checkpoint_root: str = "checkpoints"

    def __post_init__(self):
        # Runs on every construction, so a bad value fails when the config file is imported, before
        # any data or model is loaded. (A misspelled setting name fails earlier still: a dataclass
        # raises TypeError for an unknown keyword.)
        for name, minimum in (("steps", 1), ("batch_size", 1), ("eval_every", 1), ("log_every", 1),
                              ("num_workers", 0), ("seed", 0)):
            _check_whole_number(name, getattr(self, name), minimum)
        for name, minimum in (("warmup_steps", 0), ("train_limit", 1), ("val_limit", 1)):
            if getattr(self, name) is not None:  # these three may be left unset
                _check_whole_number(name, getattr(self, name), minimum)
        _check_number("lr", self.lr, allow_zero=False)
        _check_number("head_lr_mult", self.head_lr_mult, allow_zero=False)
        _check_number("weight_decay", self.weight_decay, allow_zero=True)
        _check_number("dice_weight", self.dice_weight, allow_zero=True)
        if self.model not in MODEL_CHECKPOINTS:
            raise ValueError(f"model must be one of {list(MODEL_CHECKPOINTS)}, got {self.model!r}")
        if self.wandb not in ("off", "offline", "online"):
            raise ValueError(f"wandb must be off, offline or online, got {self.wandb!r}")

    def resolved_warmup_steps(self) -> int:
        return self.warmup_steps if self.warmup_steps is not None else max(10, self.steps // 100)


def load_config(module_name: str) -> TrainConfig:
    """Import a config module such as 'configs.train.smoke' and return its CONFIG."""
    module = importlib.import_module(module_name)
    config = getattr(module, "CONFIG", None)
    if not isinstance(config, TrainConfig):
        raise ValueError(f"{module_name} must define CONFIG = TrainConfig(...)")
    return config
