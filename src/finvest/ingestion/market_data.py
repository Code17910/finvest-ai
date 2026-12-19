"""Fetch historical OHLCV + corporate actions from Yahoo Finance."""
import logging
import time
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from finvest.database import get_connection
from finvest.ingestion.symbols import yahoo_symbol

logger = logging.getLogger(__name__)

FETCH_DELAY_SECONDS = 0.5   # throttle between tickers
DEFAULT_PERIOD = "10y"      # ~10 years of daily bars


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _store_prices(symbol: str, df: pd.DataFrame, source: str = "yfinance") -> int:
    if df is None or df.empty:
        return 0
    conn = get_connection()
    rows = []
    has_adj = "Adj Close" in df.columns
    for ts, row in df.iterrows():
        date_str = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)[:10]
        rows.append((
            symbol,
            date_str,
            _num(row.get("Open")),
            _num(row.get("High")),
            _num(row.get("Low")),
            _num(row.get("Close")),
            _num(row.get("Adj Close")) if has_adj else None,
            _int(row.get("Volume")),
            source,
            _now(),
        ))
    conn.executemany(
        """
        INSERT OR REPLACE INTO stock_prices
        (symbol, date, open, high, low, close, adj_close, volume, source, fetched_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()
    return len(rows)


def _store_actions(symbol: str, ticker: yf.Ticker, source: str = "yfinance") -> int:
    try:
        actions = ticker.actions
    except Exception as e:
        logger.warning("actions fetch failed for %s: %s", symbol, e)
        return 0
    if actions is None or actions.empty:
        return 0
    conn = get_connection()
    rows = []
    for ts, row in actions.iterrows():
        date_str = ts.strftime("%Y-%m-%d")
        div = row.get("Dividends")
        split = row.get("Stock Splits")
        if pd.notna(div) and float(div) > 0:
            rows.append((symbol, date_str, "dividend", float(div), None, source, _now()))
        if pd.notna(split) and float(split) > 0:
            rows.append((symbol, date_str, "split", float(split), None, source, _now()))
    if rows:
        conn.executemany(
            """
            INSERT OR REPLACE INTO corporate_actions
            (symbol, ex_date, action_type, value, details, source, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    conn.close()
    return len(rows)


def _num(v):
    return float(v) if v is not None and pd.notna(v) else None


def _int(v):
    return int(v) if v is not None and pd.notna(v) else None


def fetch_company(symbol: str, exchange: str = "NSE", period: str = DEFAULT_PERIOD) -> dict:
    """Fetch prices + actions for one company. Returns a summary dict."""
    ysym = yahoo_symbol(symbol, exchange)
    result = {"symbol": symbol, "yahoo": ysym, "prices": 0, "actions": 0, "error": None}
    try:
        ticker = yf.Ticker(ysym)
        df = ticker.history(period=period, auto_adjust=False, actions=False)
        result["prices"] = _store_prices(symbol, df)
        result["actions"] = _store_actions(symbol, ticker)
        logger.info("Fetched %s (%s): %d prices, %d actions",
                    symbol, ysym, result["prices"], result["actions"])
    except Exception as e:
        logger.exception("Fetch failed for %s (%s): %s", symbol, ysym, e)
        result["error"] = str(e)
    return result


def fetch_many(companies: list[dict], period: str = DEFAULT_PERIOD) -> list[dict]:
    """Fetch several companies with throttling. `companies` is a list of dicts with `symbol` + `exchange`."""
    results = []
    for i, c in enumerate(companies, 1):
        logger.info("[%d/%d] Fetching %s", i, len(companies), c["symbol"])
        r = fetch_company(c["symbol"], c.get("exchange", "NSE"), period)
        results.append(r)
        if i < len(companies):
            time.sleep(FETCH_DELAY_SECONDS)
    return results


def check_quality(symbol: str) -> dict:
    """Run basic data-quality checks on stored prices for one symbol."""
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT date, open, high, low, close, adj_close, volume FROM stock_prices WHERE symbol = ? ORDER BY date",
        conn, params=(symbol,),
    )
    conn.close()
    if df.empty:
        return {"symbol": symbol, "status": "fail", "rows": 0, "issues": ["no data"]}

    issues = []
    if len(df) < 1000:
        issues.append(f"only {len(df)} rows (< ~4y of trading days)")
    if df["close"].isna().any():
        issues.append(f"{int(df['close'].isna().sum())} null closes")
    if (df["high"] < df["low"]).any():
        issues.append(f"{int((df['high'] < df['low']).sum())} rows with high<low")
    if (df["volume"].fillna(0) <= 0).mean() > 0.2:
        issues.append("over 20% of rows have zero volume")
    if df["date"].duplicated().any():
        issues.append("duplicate dates")

    status = "pass" if not issues else "warn"
    return {"symbol": symbol, "status": status, "rows": len(df), "issues": issues}