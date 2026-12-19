"""Compute forward returns (targets) for 1D/7D/30D horizons."""
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from finvest.database import get_connection

logger = logging.getLogger(__name__)

HORIZONS = [1, 7, 30]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_prices(symbol: str) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT date, close FROM stock_prices WHERE symbol = ? ORDER BY date",
        conn, params=(symbol,),
    )
    conn.close()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    return df


def compute_targets(symbol: str) -> int:
    """Compute fwd returns for all horizons; store in forward_returns."""
    prices = _read_prices(symbol)
    if prices.empty:
        logger.warning("No prices for %s; run fetch-prices first", symbol)
        return 0

    conn = get_connection()
    rows = []
    now = _now()
    for h in HORIZONS:
        fwd = prices["close"].shift(-h) / prices["close"] - 1
        direction = (fwd > 0).astype("Int64")
        direction[fwd.isna()] = pd.NA

        for ts, fwd_val in fwd.items():
            dir_val = direction.loc[ts]
            # Only write rows where at least one horizon has a value
            # We'll accumulate per-date and write once per date below
            pass  # handled in the merge step

    # Pivot approach — compute all horizons then write one row per date
    fwd_df = pd.DataFrame(index=prices.index)
    for h in HORIZONS:
        fwd_df[f"fwd_return_{h}d"] = prices["close"].shift(-h) / prices["close"] - 1
        fwd_df[f"direction_{h}d"] = (fwd_df[f"fwd_return_{h}d"] > 0).astype("Int64")
        fwd_df.loc[fwd_df[f"fwd_return_{h}d"].isna(), f"direction_{h}d"] = pd.NA

    for ts, r in fwd_df.iterrows():
        rows.append((
            symbol, ts.strftime("%Y-%m-%d"),
            _f(r["fwd_return_1d"]), _f(r["fwd_return_7d"]), _f(r["fwd_return_30d"]),
            _i(r["direction_1d"]), _i(r["direction_7d"]), _i(r["direction_30d"]),
            now,
        ))

    conn.executemany(
        """INSERT OR REPLACE INTO forward_returns
           (symbol, date, fwd_return_1d, fwd_return_7d, fwd_return_30d,
            direction_1d, direction_7d, direction_30d, computed_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()
    conn.close()
    logger.info("Computed %d target rows for %s", len(rows), symbol)
    return len(rows)


def _f(v):
    if v is None or pd.isna(v):
        return None
    f = float(v)
    return f if np.isfinite(f) else None


def _i(v):
    if v is None or pd.isna(v):
        return None
    return int(v)


def compute_for_all() -> list[dict]:
    from finvest.database import list_companies
    results = []
    for c in list_companies():
        try:
            n = compute_targets(c["symbol"])
            results.append({"symbol": c["symbol"], "rows": n, "error": None})
        except Exception as e:
            logger.exception("Target compute failed for %s: %s", c["symbol"], e)
            results.append({"symbol": c["symbol"], "rows": 0, "error": str(e)})
    return results