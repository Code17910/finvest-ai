import pandas as pd
import numpy as np
import pytest

from finvest.models.predict import _clean, _direction_label
from finvest.models.trainer import _time_split, HORIZONS


def test_horizons():
    assert HORIZONS == ["1d", "7d", "30d"]


def test_direction_label():
    # Default base_rate=0.5, margin=0.05 → neutral band [0.45, 0.55]
    assert _direction_label(0.70) == "bullish"
    assert _direction_label(0.50) == "neutral"
    assert _direction_label(0.30) == "bearish"
    assert _direction_label(0.59) == "bullish"    # 0.59 >= 0.55
    assert _direction_label(0.54) == "neutral"    # 0.54 within band
    assert _direction_label(0.46) == "neutral"
    assert _direction_label(0.41) == "bearish"    # 0.41 <= 0.45


def test_direction_label_base_rate_aware():
    # For a stock with base_rate 0.534 (RELIANCE 7D), threshold is 0.584
    # A 0.56 prediction is "bullish-lite" not "bullish" — the base rate shifts the band
    assert _direction_label(0.56, base_rate=0.534) == "neutral"
    assert _direction_label(0.60, base_rate=0.534) == "bullish"
    assert _direction_label(0.47, base_rate=0.534) == "bearish"

def test_clean_handles_nan():
    assert _clean(1.5) == 1.5
    assert _clean(None) is None
    assert _clean(np.nan) is None
    assert _clean(np.inf) is None


def test_time_split_proportions():
    df = pd.DataFrame({"x": range(100)})
    train, val, test = _time_split(df)
    assert len(train) == 70
    assert len(val) == 15
    assert len(test) == 15
    assert train.index.max() < val.index.min() < test.index.max()


def test_feature_constant_drop():
    df = pd.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": [1, 1, 1, 1, 1],
        "c": [None, None, None, None, None],
    })
    X = df[["a", "b", "c"]].copy()
    drop = [col for col in X.columns if X[col].isna().all() or X[col].nunique(dropna=True) <= 1]
    assert set(drop) == {"b", "c"}