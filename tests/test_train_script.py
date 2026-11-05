import sys
import types

from scripts.train import make_log_fn
from src.train.config import TrainConfig


def test_wandb_uses_our_step_as_the_x_axis_and_never_a_manual_wandb_step(monkeypatch):
    calls = []

    class FakeRun:
        def define_metric(self, name, **kwargs):
            calls.append(("define_metric", name, kwargs))

        def log(self, data, **kwargs):
            calls.append(("log", data, kwargs))

    fake_wandb = types.SimpleNamespace(init=lambda **kwargs: FakeRun())
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    log_fn, _ = make_log_fn(TrainConfig(run_name="t", steps=10, wandb="offline"))
    log_fn({"step": 5, "train_loss": 0.5})

    assert ("define_metric", "*", {"step_metric": "step"}) in calls
    logged = [call for call in calls if call[0] == "log"]
    assert logged == [("log", {"step": 5, "train_loss": 0.5}, {})]  # no step= keyword
