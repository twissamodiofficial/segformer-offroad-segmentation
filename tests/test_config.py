import pytest

from src.train.config import TrainConfig, load_config


def write_module(tmp_path, monkeypatch, name, body):
    """Write a throwaway config module and make it importable. Names must be unique per test."""
    (tmp_path / f"{name}.py").write_text(body)
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


def test_defaults_are_filled_in():
    config = TrainConfig(run_name="demo", steps=500)
    assert config.model == "b0" and config.batch_size == 8 and config.augment is True
    assert config.resolved_warmup_steps() == 10  # 1% of 500 is 5, but at least 10


def test_warmup_defaults_to_one_percent_of_steps():
    assert TrainConfig(run_name="demo", steps=20000).resolved_warmup_steps() == 200


def test_misspelled_setting_is_rejected():
    with pytest.raises(TypeError):
        TrainConfig(run_name="demo", steps=5, batchsize=4)  # typo


def test_missing_required_setting_is_rejected():
    with pytest.raises(TypeError):
        TrainConfig(run_name="demo")


def test_bad_model_is_rejected():
    with pytest.raises(ValueError, match="model"):
        TrainConfig(run_name="demo", steps=5, model="b9")


def test_bad_wandb_mode_is_rejected():
    with pytest.raises(ValueError, match="wandb"):
        TrainConfig(run_name="demo", steps=5, wandb="maybe")


@pytest.mark.parametrize("settings", [
    {"eval_every": 0},  # would divide by zero in `step % eval_every`
    {"log_every": 0},
    {"batch_size": 0},
    {"steps": 1e3},  # a float in Python: step counts must be whole numbers
    {"train_limit": 0},  # must not silently mean "no limit"
    {"lr": 0.0},
    {"weight_decay": -0.1},
    {"dice_weight": -1.0},
])
def test_bad_numbers_are_rejected(settings):
    with pytest.raises(ValueError):
        TrainConfig(run_name="demo", **{"steps": 5, **settings})


def test_load_config_returns_the_module_level_config(tmp_path, monkeypatch):
    name = write_module(tmp_path, monkeypatch, "cfg_ok",
                        "from src.train.config import TrainConfig\nCONFIG = TrainConfig(run_name='x', steps=7)\n")
    assert load_config(name).steps == 7


def test_load_config_rejects_a_module_without_config(tmp_path, monkeypatch):
    name = write_module(tmp_path, monkeypatch, "cfg_missing", "x = 1\n")
    with pytest.raises(ValueError, match="CONFIG"):
        load_config(name)


@pytest.mark.parametrize("module_name", ["configs.train.smoke", "configs.train.timing_b0", "configs.train.b0_main",
                                         "configs.train.b0_dice", "configs.train.b0_main_s1",
                                         "configs.train.b0_dice_s1", "configs.train.b2_dice"])
def test_shipped_configs_are_valid(module_name):
    assert load_config(module_name).steps > 0


def test_dice_experiment_differs_from_the_main_run_only_in_dice_weight_and_name():
    main, dice = load_config("configs.train.b0_main"), load_config("configs.train.b0_dice")
    assert main.dice_weight == 0.0 and dice.dice_weight == 1.0
    differing = {k for k, v in vars(main).items() if vars(dice)[k] != v}
    assert differing == {"run_name", "dice_weight"}


def test_seed_repeats_differ_from_their_originals_only_in_name_and_seed():
    for original, repeat in (("b0_main", "b0_main_s1"), ("b0_dice", "b0_dice_s1")):
        a, b = load_config(f"configs.train.{original}"), load_config(f"configs.train.{repeat}")
        differing = {k for k, v in vars(a).items() if vars(b)[k] != v}
        assert differing == {"run_name", "seed"} and b.seed == 1


def test_b2_experiment_differs_from_b0_dice_only_in_model_and_name():
    a, b = load_config("configs.train.b0_dice"), load_config("configs.train.b2_dice")
    differing = {k for k, v in vars(a).items() if vars(b)[k] != v}
    assert differing == {"run_name", "model"} and b.model == "b2"
