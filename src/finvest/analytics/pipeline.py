"""Compute all indicators for a symbol and store in technical_indicators."""
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from finvest.database import get_connection
from finvest.analytics import indicators as ind
from finvest.ingestion.benchmark import read_benchmark

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_prices(symbol: str) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT date, open, high, low, close, adj_close, volume "
        "FROM stock_prices WHERE symbol = ? ORDER BY date",
        conn, params=(symbol,),
    )
    conn.close()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    return df


def _build_features(prices: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    """Given price DataFrame, return DataFrame of indicators indexed by date."""
    close = prices["close"]
    high = prices["high"]
    low = prices["low"]
    volume = prices["volume"].fillna(0)

    out = pd.DataFrame(index=prices.index)
    out["close"] = close

    # Trend
    out["sma_20"] = ind.sma(close, 20)
    out["sma_50"] = ind.sma(close, 50)
    out["sma_100"] = ind.sma(close, 100)
    out["sma_200"] = ind.sma(close, 200)
    out["ema_12"] = ind.ema(close, 12)
    out["ema_26"] = ind.ema(close, 26)

    # Momentum
    out["rsi_14"] = ind.rsi(close, 14)
    m, s, h = ind.macd(close)
    out["macd"] = m
    out["macd_signal"] = s
    out["macd_hist"] = h

    # Volatility
    bb_u, bb_m, bb_l, bb_w = ind.bollinger(close)
    out["bb_upper"] = bb_u
    out["bb_middle"] = bb_m
    out["bb_lower"] = bb_l
    out["bb_width"] = bb_w
    out["atr_14"] = ind.atr(high, low, close, 14)
    out["volatility_20d"] = ind.rolling_volatility(close, 20)

    # Volume
    out["obv"] = ind.obv(close, volume)

    # Returns
    out["returns_1d"] = ind.returns(close, 1)
    out["returns_5d"] = ind.returns(close, 5)
    out["returns_20d"] = ind.returns(close, 20)

    # Beta vs benchmark
    if not bench.empty:
        bench_close = bench["close"].reindex(prices.index, method="ffill")
        stock_ret = close.pct_change()
        bench_ret = bench_close.pct_change()
        out["beta_60d"] = ind.beta(stock_ret, bench_ret, window=60)
    else:
        logger.warning("No benchmark data — beta will be NULL")
        out["beta_60d"] = np.nan

    return out


def _store(symbol: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    conn = get_connection()
    now = _now()
    cols = [
        "symbol", "date", "close",
        "sma_20", "sma_50", "sma_100", "sma_200",
        "ema_12", "ema_26",
        "rsi_14",
        "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_middle", "bb_lower", "bb_width",
        "atr_14", "obv",
        "returns_1d", "returns_5d", "returns_20d",
        "volatility_20d", "beta_60d",
        "computed_at",
    ]
    placeholders = ",".join(["?"] * len(cols))
    sql = f"INSERT OR REPLACE INTO technical_indicators ({','.join(cols)}) VALUES ({placeholders})"
    rows = []
    for ts, r in df.iterrows():
        rows.append((
            symbol, ts.strftime("%Y-%m-%d"), _n(r["close"]),
            _n(r["sma_20"]), _n(r["sma_50"]), _n(r["sma_100"]), _n(r["sma_200"]),
            _n(r["ema_12"]), _n(r["ema_26"]),
            _n(r["rsi_14"]),
            _n(r["macd"]), _n(r["macd_signal"]), _n(r["macd_hist"]),
            _n(r["bb_upper"]), _n(r["bb_middle"]), _n(r["bb_lower"]), _n(r["bb_width"]),
            _n(r["atr_14"]), _n(r["obv"]),
            _n(r["returns_1d"]), _n(r["returns_5d"]), _n(r["returns_20d"]),
            _n(r["volatility_20d"]), _n(r["beta_60d"]),
            now,
        ))
    conn.executemany(sql, rows)
    conn.commit()
    conn.close()
    return len(rows)


def _n(v):
    """Coerce to float or None (for SQLite)."""
    if v is None:
        return None
    try:
        f = float(v)
        return f if not (np.isnan(f) or np.isinf(f)) else None
    except (TypeError, ValueError):
        return None


def compute_for_symbol(symbol: str) -> dict:
    """Compute and store all indicators for one symbol."""
    prices = _read_prices(symbol)
    if prices.empty:
        logger.warning("No prices for %s; run fetch-prices first", symbol)
        return {"symbol": symbol, "rows": 0, "error": "no price data"}
    bench = read_benchmark()
    try:
        features = _build_features(prices, bench)
        n = _store(symbol, features)
        logger.info("Computed %d indicator rows for %s", n, symbol)
        return {"symbol": symbol, "rows": n, "error": None}
    except Exception as e:
        logger.exception("Indicator compute failed for %s: %s", symbol, e)
        return {"symbol": symbol, "rows": 0, "error": str(e)}


def compute_for_all() -> list[dict]:
    from finvest.database import list_companies
    results = []
    for c in list_companies():
        results.append(compute_for_symbol(c["symbol"]))
    return results