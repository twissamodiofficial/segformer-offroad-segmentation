"""Helpers for writing scores to results/."""


def to_plain(scores: dict) -> dict:
    """Tensors -> lists/numbers so the scores can be written as JSON."""
    return {key: value.tolist() if hasattr(value, "tolist") else value for key, value in scores.items()}
