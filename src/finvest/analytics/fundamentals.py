"""Compute financial ratios from stored raw fundamentals."""
import logging
from datetime import datetime, timezone

from finvest.database import get_connection

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Alias map: yfinance field names vary. We try each alias in order.
ALIASES = {
    "revenue":           ["Total Revenue", "TotalRevenue", "Operating Revenue"],
    "net_income":        ["Net Income", "NetIncome", "Net Income Common Stockholders"],
    "operating_income":  ["Operating Income", "OperatingIncome", "EBIT"],
    "interest_expense":  ["Interest Expense", "InterestExpense"],
    "total_assets":      ["Total Assets", "TotalAssets"],
    "total_liab":        ["Total Liabilities Net Minority Interest", "Total Liabilities"],
    "total_equity":      ["Stockholders Equity", "Total Stockholder Equity",
                          "Total Equity Gross Minority Interest"],
    "current_assets":    ["Current Assets", "Total Current Assets"],
    "current_liab":      ["Current Liabilities", "Total Current Liabilities"],
    "total_debt":        ["Total Debt", "Long Term Debt", "LongTermDebt"],
    "cash":              ["Cash And Cash Equivalents", "Cash", "CashAndCashEquivalents"],
    "operating_cash":    ["Operating Cash Flow", "Total Cash From Operating Activities"],
    "investing_cash":    ["Investing Cash Flow", "Total Cashflows From Investing Activities"],
    "financing_cash":    ["Financing Cash Flow", "Total Cash From Financing Activities"],
    "eps":               ["Basic EPS", "Diluted EPS", "BasicEPS"],
}


def _lookup(rows_by_metric: dict, key: str):
    """Try each alias in order; return first non-None value."""
    for alias in ALIASES.get(key, []):
        v = rows_by_metric.get(alias)
        if v is not None:
            return v
    return None


def _safe_div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def _gather_periods(symbol: str, period_type: str) -> dict:
    """
    Return {period_end: {metric: value}} combining all statements for the period.
    A metric can come from income, balance, or cashflow — we merge by name.
    """
    conn = get_connection()
    rows = conn.execute(
        """SELECT period_end, statement, metric, value FROM financial_results
           WHERE symbol = ? AND period_type = ?""",
        (symbol, period_type),
    ).fetchall()
    conn.close()

    grouped = {}
    for r in rows:
        grouped.setdefault(r["period_end"], {})[r["metric"]] = r["value"]
    return grouped


def compute_ratios(symbol: str, period_type: str = "quarterly") -> int:
    """Compute and store ratios for one symbol. Returns rows written."""
    periods = _gather_periods(symbol, period_type)
    if not periods:
        logger.warning("No %s fundamentals for %s", period_type, symbol)
        return 0

    conn = get_connection()
    rows_written = 0
    for pe, metrics in periods.items():
        computed = {}

        rev = _lookup(metrics, "revenue")
        ni = _lookup(metrics, "net_income")
        oi = _lookup(metrics, "operating_income")
        ta = _lookup(metrics, "total_assets")
        tl = _lookup(metrics, "total_liab")
        te = _lookup(metrics, "total_equity")
        ca = _lookup(metrics, "current_assets")
        cl = _lookup(metrics, "current_liab")
        td = _lookup(metrics, "total_debt")
        cash = _lookup(metrics, "cash")
        ocf = _lookup(metrics, "operating_cash")
        eps = _lookup(metrics, "eps")

        # Profitability
        computed["net_margin"] = _safe_div(ni, rev)
        computed["operating_margin"] = _safe_div(oi, rev)
        computed["roe"] = _safe_div(ni, te)
        computed["roa"] = _safe_div(ni, ta)
        computed["roce"] = _safe_div(oi, (ta - cl) if (ta is not None and cl is not None) else None)

        # Leverage
        computed["debt_to_equity"] = _safe_div(td, te)
        computed["liabilities_to_assets"] = _safe_div(tl, ta)

        # Liquidity
        computed["current_ratio"] = _safe_div(ca, cl)
        computed["cash_to_debt"] = _safe_div(cash, td)

        # Cash flow
        computed["ocf_to_net_income"] = _safe_div(ocf, ni)

        # Raw pass-throughs (useful for display)
        computed["revenue"] = rev
        computed["net_income"] = ni
        computed["eps"] = eps

        for ratio, value in computed.items():
            if value is None:
                continue
            # Quarterly flow/stock ratios are per-quarter. Annualize to approximate TTM.
            if period_type == "quarterly" and ratio in ("roe", "roa", "roce"):
                value = value * 4
            conn.execute(
                """INSERT OR REPLACE INTO financial_ratios
                   (symbol, period_type, period_end, ratio, value, computed_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (symbol, period_type, pe, ratio, float(value), _now()),
            )
            rows_written += 1
    conn.commit()
    conn.close()
    logger.info("Computed %d ratios for %s (%s)", rows_written, symbol, period_type)
    return rows_written


def compute_for_all(period_type: str = "quarterly") -> dict:
    from finvest.database import list_companies
    summary = {}
    for c in list_companies():
        try:
            summary[c["symbol"]] = compute_ratios(c["symbol"], period_type)
        except Exception as e:
            logger.exception("Ratio compute failed for %s: %s", c["symbol"], e)
            summary[c["symbol"]] = f"error: {e}"
    return summary