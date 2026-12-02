"""Rolling-origin (expanding window) cross-validation splits."""
from __future__ import annotations


def rolling_origin_splits(n: int, initial: int, horizon: int, step: int | None = None):
    """Return a list of (train_end, test_end) index pairs.

    Training uses positions [0, train_end); the test window is [train_end, test_end).
    The training window expands by `step` (default: `horizon`) each fold, and only
    complete test windows are kept.
    """
    step = horizon if step is None else step
    if initial < 1 or horizon < 1 or step < 1:
        raise ValueError("initial, horizon and step must be positive")
    splits = []
    train_end = initial
    while train_end + horizon <= n:
        splits.append((train_end, train_end + horizon))
        train_end += step
    return splits
