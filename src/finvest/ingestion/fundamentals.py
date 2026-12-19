"""Fetch income statement, balance sheet, cash flow from yfinance."""
import logging
import time
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from finvest.database import get_connection
from finvest.ingestion.symbols import yahoo_symbol

logger = logging.getLogger(__name__)

FETCH_DELAY_SECONDS = 0.5


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _flatten_and_store(symbol: str, period_type: str, statement: str,
                       df: pd.DataFrame) -> int:
    """Store a wide yfinance DataFrame (metrics x periods) as long rows."""
    if df is None or df.empty:
        return 0
    conn = get_connection()
    rows = []
    for period_end in df.columns:
        try:
            pe = pd.to_datetime(period_end).strftime("%Y-%m-%d")
        except Exception:
            pe = str(period_end)[:10]
        for metric, value in df[period_end].items():
            if pd.isna(value):
                continue
            rows.append((
                symbol, period_type, pe, statement,
                str(metric), float(value), "INR", "yfinance", _now(),
            ))
    if rows:
        conn.executemany(
            """INSERT OR REPLACE INTO financial_results
               (symbol, period_type, period_end, statement, metric, value, currency, source, fetched_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        conn.commit()
    conn.close()
    return len(rows)


def fetch_company(symbol: str, exchange: str = "NSE") -> dict:
    """Fetch quarterly + annual statements for one company."""
    ysym = yahoo_symbol(symbol, exchange)
    result = {
        "symbol": symbol, "yahoo": ysym,
        "income_q": 0, "balance_q": 0, "cashflow_q": 0,
        "income_a": 0, "balance_a": 0, "cashflow_a": 0,
        "error": None,
    }
    try:
        ticker = yf.Ticker(ysym)

        try:
            result["income_q"] = _flatten_and_store(
                symbol, "quarterly", "income", ticker.quarterly_financials)
        except Exception as e:
            logger.warning("quarterly_financials failed for %s: %s", symbol, e)
        try:
            result["balance_q"] = _flatten_and_store(
                symbol, "quarterly", "balance", ticker.quarterly_balance_sheet)
        except Exception as e:
            logger.warning("quarterly_balance_sheet failed for %s: %s", symbol, e)
        try:
            result["cashflow_q"] = _flatten_and_store(
                symbol, "quarterly", "cashflow", ticker.quarterly_cashflow)
        except Exception as e:
            logger.warning("quarterly_cashflow failed for %s: %s", symbol, e)

        try:
            result["income_a"] = _flatten_and_store(
                symbol, "annual", "income", ticker.financials)
        except Exception as e:
            logger.warning("financials failed for %s: %s", symbol, e)
        try:
            result["balance_a"] = _flatten_and_store(
                symbol, "annual", "balance", ticker.balance_sheet)
        except Exception as e:
            logger.warning("balance_sheet failed for %s: %s", symbol, e)
        try:
            result["cashflow_a"] = _flatten_and_store(
                symbol, "annual", "cashflow", ticker.cashflow)
        except Exception as e:
            logger.warning("cashflow failed for %s: %s", symbol, e)

        logger.info("Fetched fundamentals for %s: %d Q rows, %d A rows",
                    symbol,
                    result["income_q"] + result["balance_q"] + result["cashflow_q"],
                    result["income_a"] + result["balance_a"] + result["cashflow_a"])
    except Exception as e:
        logger.exception("Fundamentals fetch failed for %s: %s", symbol, e)
        result["error"] = str(e)
    return result


def fetch_many(companies: list[dict]) -> list[dict]:
    results = []
    for i, c in enumerate(companies, 1):
        logger.info("[%d/%d] Fundamentals: %s", i, len(companies), c["symbol"])
        results.append(fetch_company(c["symbol"], c.get("exchange", "NSE")))
        if i < len(companies):
            time.sleep(FETCH_DELAY_SECONDS)
    return results