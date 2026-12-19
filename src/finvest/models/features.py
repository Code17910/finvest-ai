"""Assemble the ML feature matrix: indicators + point-in-time financials."""
import logging

import numpy as np
import pandas as pd

from finvest.database import get_connection

logger = logging.getLogger(__name__)

# How long after a quarter ends before we consider its numbers "publicly known".
# Indian companies file within 45 days for quarterly, 60 for annual.
# We use 90 days as a conservative buffer to avoid leakage.
QUARTERLY_LAG_DAYS = 90
ANNUAL_LAG_DAYS = 120


def _read_indicators(symbol: str) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM technical_indicators WHERE symbol = ? ORDER BY date",
        conn, params=(symbol,),
    )
    conn.close()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def _read_ratios_point_in_time(symbol: str) -> pd.DataFrame:
    """Return ratios with an 'available_date' column = period_end + lag."""
    conn = get_connection()
    df = pd.read_sql_query(
        """SELECT period_end, ratio, value FROM financial_ratios
           WHERE symbol = ? AND period_type = 'quarterly'""",
        conn, params=(symbol,),
    )
    conn.close()
    if df.empty:
        return df

    # Pivot to wide: one row per period_end, one column per ratio
    wide = df.pivot_table(index="period_end", columns="ratio", values="value").reset_index()
    wide["period_end"] = pd.to_datetime(wide["period_end"])
    wide = wide.sort_values("period_end")
    wide["available_date"] = wide["period_end"] + pd.Timedelta(days=QUARTERLY_LAG_DAYS)
    return wide.set_index("available_date")


def build_features(symbol: str, include_financials: bool = True) -> pd.DataFrame:
    """
    Return a DataFrame indexed by date with all model features.
    Rows with NaN in any critical column are still returned — training
    code filters them. This lets you preview why a row would be dropped.
    """
    ind = _read_indicators(symbol)
    if ind.empty:
        logger.warning("No indicators for %s", symbol)
        return pd.DataFrame()

    # Drop columns we won't use as features
    drop_cols = ["symbol", "date", "computed_at"]
    for c in drop_cols:
        if c in ind.columns:
            ind = ind.drop(columns=[c])

    # ---- Derived features (dimensionless) ----
    with np.errstate(divide="ignore", invalid="ignore"):
        ind["close_to_sma20"] = ind["close"] / ind["sma_20"] - 1
        ind["close_to_sma50"] = ind["close"] / ind["sma_50"] - 1
        ind["close_to_sma200"] = ind["close"] / ind["sma_200"] - 1
        ind["atr_to_close"] = ind["atr_14"] / ind["close"]
        # SMA regime (binary: is short-term trend above long-term?)
        ind["sma20_over_sma50"] = (ind["sma_20"] > ind["sma_50"]).astype(float)
        ind["sma50_over_sma200"] = (ind["sma_50"] > ind["sma_200"]).astype(float)
        # Distance to Bollinger bands
        ind["close_vs_bb_upper"] = ind["close"] / ind["bb_upper"] - 1
        ind["close_vs_bb_lower"] = ind["close"] / ind["bb_lower"] - 1

    # ---- Fundamentals (point-in-time) ----
    if include_financials:
        try:
            ratios = _read_ratios_point_in_time(symbol)
            if not ratios.empty:
                # merge_asof: for each date in ind, take the most recent
                # available_date <= date
                ind_reset = ind.reset_index()
                ratios_reset = ratios.reset_index().sort_values("available_date")
                merged = pd.merge_asof(
                    ind_reset.sort_values("date"),
                    ratios_reset,
                    left_on="date",
                    right_on="available_date",
                    direction="backward",
                )
                merged = merged.set_index("date")
                # Drop helper cols we don't need
                merged = merged.drop(columns=["available_date", "period_end"], errors="ignore")
                ind = merged
                                # Flag: does this row have financial data populated?
                fin_check = ["roe", "roa", "net_margin", "debt_to_equity"]
                present = [c for c in fin_check if c in ind.columns]
                if present:
                    ind["financials_available"] = (
                        ind[present].notna().sum(axis=1) >= 2
                    ).astype(float)
                else:
                    ind["financials_available"] = 0.0
                logger.debug("Joined %d financial columns for %s",
                             merged.shape[1] - ind_reset.shape[1], symbol)
        except Exception as e:
            logger.exception("Financial join failed for %s: %s", symbol, e)

    return ind


def list_feature_columns() -> list[str]:
    """The columns the model will use. Single source of truth."""
    return [
        # Technical — trend
        "sma_20", "sma_50", "sma_100", "sma_200",
        "ema_12", "ema_26",
        "close_to_sma20", "close_to_sma50", "close_to_sma200",
        "sma20_over_sma50", "sma50_over_sma200",
        # Technical — momentum
        "rsi_14", "macd", "macd_signal", "macd_hist",
        # Technical — volatility
        "bb_width", "atr_to_close", "volatility_20d", "beta_60d",
        "close_vs_bb_upper", "close_vs_bb_lower",
        # Technical — returns
        "returns_1d", "returns_5d", "returns_20d",
        # Financial (may be NaN for some rows, XGBoost handles it)
        "roe", "roa", "roce",
        "net_margin", "operating_margin",
        "debt_to_equity", "current_ratio", "cash_to_debt","financials_available",
    ]