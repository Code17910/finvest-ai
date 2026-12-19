import numpy as np
import pandas as pd
import pytest

from finvest.analytics import indicators as ind


@pytest.fixture
def series():
    """A clean up-then-down 100-bar series."""
    np.random.seed(42)
    x = np.cumsum(np.random.randn(100)) + 100
    return pd.Series(x, index=pd.date_range("2024-01-01", periods=100, freq="D"))


def test_sma():
    s = pd.Series([1, 2, 3, 4, 5])
    out = ind.sma(s, 3)
    assert out.iloc[2] == 2
    assert out.iloc[4] == 4
    assert pd.isna(out.iloc[0])


def test_ema():
    s = pd.Series([1, 2, 3, 4, 5])
    out = ind.ema(s, span=3)
    assert not pd.isna(out.iloc[-1])
    assert out.iloc[-1] > out.iloc[0]


def test_rsi_bounded(series):
    r = ind.rsi(series, 14)
    valid = r.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_macd_shapes(series):
    m, s, h = ind.macd(series)
    assert len(m) == len(series)
    assert (m - s - h).abs().max() < 1e-9


def test_bollinger_ordering(series):
    u, mid, low, w = ind.bollinger(series)
    valid = (u.dropna().index)
    assert (u.loc[valid] >= mid.loc[valid]).all()
    assert (mid.loc[valid] >= low.loc[valid]).all()
    assert (w.dropna() >= 0).all()


def test_atr_positive(series):
    high = series + 1
    low = series - 1
    a = ind.atr(high, low, series, 14).dropna()
    assert (a > 0).all()


def test_obv_length(series):
    v = pd.Series(1000, index=series.index)
    o = ind.obv(series, v)
    assert len(o) == len(series)


def test_beta_self_is_one(series):
    """Beta of a series against itself must be 1 (where defined)."""
    b = ind.beta(series.pct_change(), series.pct_change(), window=60).dropna()
    assert len(b) > 0
    assert (b.round(6) == 1.0).all()


def test_returns_shape(series):
    r = ind.returns(series, 5)
    assert len(r) == len(series)
    assert pd.isna(r.iloc[0])