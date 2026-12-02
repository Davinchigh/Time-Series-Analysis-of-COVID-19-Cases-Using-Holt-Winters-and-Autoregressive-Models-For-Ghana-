from pathlib import Path

import numpy as np
import pytest

from src.cv import rolling_origin_splits
from src.data import load_ghana, to_weekly
from src.metrics import mae, mape, rmse

FIXTURE = Path(__file__).parent / "fixtures" / "mini_who.csv"


def test_load_filters_ghana_and_sorts():
    df = load_ghana(FIXTURE)
    assert set(df["Country_code"]) == {"GH"}
    assert len(df) == 8
    assert df["Date_reported"].is_monotonic_increasing


def test_weekly_aggregation_preserves_total_and_drops_partial_week():
    weekly = to_weekly(load_ghana(FIXTURE))
    # Week ending 2023-01-08 holds 5+3+2 = 10; the last day (2023-01-10) is a Tuesday,
    # so the trailing incomplete week (4+1) is dropped.
    assert list(weekly.index.strftime("%Y-%m-%d")) == ["2023-01-08"]
    assert weekly.iloc[0] == 10


def test_rolling_origin_splits_expand_and_never_leak():
    splits = rolling_origin_splits(n=20, initial=10, horizon=4)
    assert splits == [(10, 14), (14, 18)]
    for train_end, test_end in splits:
        assert test_end - train_end == 4 and test_end <= 20
    with pytest.raises(ValueError):
        rolling_origin_splits(20, 0, 4)


def test_metrics_values_and_mape_ignores_zero_actuals():
    y, p = [10, 0, 20], [12, 1, 15]
    assert mae(y, p) == pytest.approx((2 + 1 + 5) / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt((4 + 1 + 25) / 3))
    assert mape(y, p) == pytest.approx((20 + 25) / 2)  # the zero actual is skipped
    assert np.isnan(mape([0, 0], [1, 2]))
