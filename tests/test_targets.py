import numpy as np
import pandas as pd
import pytest

from finvest.analytics.targets import _f, _i, HORIZONS


def test_horizons_defined():
    assert HORIZONS == [1, 7, 30]


def test_f_coercion():
    assert _f(1.5) == 1.5
    assert _f(None) is None
    assert _f(np.nan) is None
    assert _f(np.inf) is None


def test_i_coercion():
    assert _i(1) == 1
    assert _i(0) == 0
    assert _i(None) is None
    assert _i(pd.NA) is None


def test_forward_return_math():
    """Manual sanity: 100 → 110 over 1 day = +10%."""
    prices = pd.Series([100, 110, 121],
                       index=pd.date_range("2024-01-01", periods=3, freq="D"))
    fwd_1d = prices.shift(-1) / prices - 1
    assert abs(fwd_1d.iloc[0] - 0.10) < 1e-9
    assert abs(fwd_1d.iloc[1] - 0.10) < 1e-9
    assert pd.isna(fwd_1d.iloc[2])