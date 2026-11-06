import pytest

from scripts.eval_test import main


def test_refuses_to_run_without_the_final_flag(tmp_path):
    with pytest.raises(SystemExit, match="--final"):
        main(["--run", "b2_dice", "--out-dir", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []  # nothing was written


def test_refuses_to_overwrite_an_existing_test_result_before_doing_any_work(tmp_path):
    existing = tmp_path / "test_b2_dice.json"
    existing.write_text('{"first": "result"}')
    # No checkpoint is needed: the refusal must come before anything is loaded or scored.
    with pytest.raises(SystemExit, match="already exists"):
        main(["--run", "b2_dice", "--final", "--out-dir", str(tmp_path)])
    assert existing.read_text() == '{"first": "result"}'  # untouched
