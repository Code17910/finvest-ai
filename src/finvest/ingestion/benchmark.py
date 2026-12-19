"""Fetch Nifty 50 benchmark for beta computation."""
import logging
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from finvest.database import get_connection

logger = logging.getLogger(__name__)

BENCHMARK_SYMBOL = "^NSEI"
BENCHMARK_LABEL = "NIFTY50"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fetch_benchmark(period: str = "10y") -> int:
    """Download Nifty 50 history and store in benchmark_prices."""
    try:
        df = yf.Ticker(BENCHMARK_SYMBOL).history(period=period, auto_adjust=False, actions=False)
    except Exception as e:
        logger.exception("Benchmark fetch failed: %s", e)
        return 0
    if df is None or df.empty:
        logger.warning("Benchmark returned empty data")
        return 0

    conn = get_connection()
    rows = []
    for ts, row in df.iterrows():
        date_str = ts.strftime("%Y-%m-%d")
        rows.append((
            BENCHMARK_LABEL, date_str,
            _num(row.get("Open")), _num(row.get("High")),
            _num(row.get("Low")), _num(row.get("Close")),
            _num(row.get("Adj Close")) if "Adj Close" in df.columns else None,
            int(row["Volume"]) if pd.notna(row.get("Volume")) else None,
            "yfinance", _now(),
        ))
    conn.executemany(
        """INSERT OR REPLACE INTO benchmark_prices
           (symbol, date, open, high, low, close, adj_close, volume, source, fetched_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()
    conn.close()
    logger.info("Stored %d benchmark rows for %s", len(rows), BENCHMARK_LABEL)
    return len(rows)


def _num(v):
    return float(v) if v is not None and pd.notna(v) else None


def read_benchmark() -> pd.DataFrame:
    """Return benchmark close series indexed by date."""
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT date, close FROM benchmark_prices WHERE symbol = ? ORDER BY date",
        conn, params=(BENCHMARK_LABEL,),
    )
    conn.close()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    return df