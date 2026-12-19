import logging
import time
from datetime import datetime, timezone, timedelta

import schedule

from finvest.database import (
    init_db, sync_companies_from_csv, update_heartbeat, list_companies,
    get_connection,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_trading_day(dt: datetime = None) -> bool:
    """Mon–Fri. Doesn't know NSE holidays — acceptable, worst case is a
    redundant fetch that returns the same data."""
    dt = dt or datetime.now()
    return dt.weekday() < 5


def _hours_since_last_price_fetch() -> float:
    """How many hours since the newest stock_prices.fetched_at."""
    conn = get_connection()
    row = conn.execute("SELECT MAX(fetched_at) AS ts FROM stock_prices").fetchone()
    conn.close()
    if not row or not row["ts"]:
        return 9999.0
    try:
        last = datetime.fromisoformat(row["ts"].replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        return (now - last).total_seconds() / 3600
    except Exception:
        return 9999.0


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def heartbeat_job():
    ts = update_heartbeat()
    logger.debug("Heartbeat: %s", ts)


def registry_scan_job():
    logger.info("Running scheduled company registry scan...")
    n = sync_companies_from_csv()
    logger.info("Registry scan complete. %d companies synced.", n)


def daily_price_refresh_job():
    if not _is_trading_day():
        logger.info("Not a trading day — skipping price refresh.")
        return
    from finvest.ingestion.market_data import fetch_many
    companies = list_companies()
    if not companies:
        logger.warning("No companies to refresh.")
        return
    logger.info("Daily price refresh: %d companies", len(companies))
    fetch_many(companies, period="1mo")
    logger.info("Daily price refresh complete.")


def daily_indicator_recompute_job():
    if not _is_trading_day():
        logger.info("Not a trading day — skipping indicator recompute.")
        return
    from finvest.analytics.pipeline import compute_for_all
    logger.info("Daily indicator recompute starting.")
    results = compute_for_all()
    total = sum(r["rows"] for r in results)
    logger.info("Daily indicator recompute complete: %d rows across %d symbols.",
                total, len(results))


def daily_predict_job():
    if not _is_trading_day():
        logger.info("Not a trading day — skipping prediction.")
        return
    from finvest.models.predict import predict_all
    logger.info("Daily prediction starting.")
    results = predict_all()
    logger.info("Daily prediction complete: %d predictions stored.", len(results))


def daily_paper_trading_job():
    if not _is_trading_day():
        logger.info("Not a trading day — skipping paper trading.")
        return
    from finvest.trading.paper_broker import evaluate_open_positions, evaluate_signals
    logger.info("Daily paper-trading cycle starting.")
    exits = evaluate_open_positions()
    entries = evaluate_signals()
    closed = sum(1 for r in exits if r["action"] == "closed")
    opened = sum(1 for r in entries if r["action"] == "opened")
    logger.info("Paper trading: %d closed, %d opened.", closed, opened)


def weekly_fundamentals_job():
    from finvest.ingestion.fundamentals import fetch_many
    from finvest.analytics.fundamentals import compute_for_all
    companies = list_companies()
    if not companies:
        logger.warning("No companies for fundamentals refresh.")
        return
    logger.info("Weekly fundamentals refresh: %d companies", len(companies))
    fetch_many(companies)
    for pt in ("quarterly", "annual"):
        compute_for_all(pt)
    logger.info("Weekly fundamentals refresh complete.")


def weekly_retrain_job():
    """Retrain all models on the latest data. Runs Sunday night."""
    from finvest.models.trainer import train_all
    logger.info("Weekly retraining starting.")
    results = train_all()
    ok = sum(1 for r in results if not r.get("error"))
    logger.info("Weekly retraining complete: %d/%d models trained.", ok, len(results))


# ---------------------------------------------------------------------------
# Startup catch-up
# ---------------------------------------------------------------------------

def startup_catchup():
    """
    If the daily jobs were missed (laptop asleep, worker crashed), run them now.
    Safe to re-run — every job is idempotent (INSERT OR REPLACE) or produces
    fresh-but-identical output.
    """
    hours = _hours_since_last_price_fetch()
    if hours < 24:
        logger.info("Data is fresh (%.1f hours old) — no catch-up needed.", hours)
        return
    if not _is_trading_day():
        logger.info("Stale data but not a trading day — skipping catch-up.")
        return

    logger.info("Data is %.1f hours stale. Running catch-up jobs.", hours)
    try:
        daily_price_refresh_job()
        daily_indicator_recompute_job()
        daily_predict_job()
        daily_paper_trading_job()
        logger.info("Startup catch-up complete.")
    except Exception as e:
        logger.exception("Startup catch-up failed: %s", e)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_forever():
    init_db()
    sync_companies_from_csv()
    update_heartbeat()

    # Run once at startup in case we missed yesterday
    startup_catchup()

    # Heartbeat every 30s — proves the worker is alive
    schedule.every(30).seconds.do(heartbeat_job)
    # Registry scan every 10 min — cheap, keeps company list in sync with CSV
    schedule.every(10).minutes.do(registry_scan_job)

    # Daily cycle (skips non-trading days automatically)
    schedule.every().day.at("18:30").do(daily_price_refresh_job)
    schedule.every().day.at("18:45").do(daily_indicator_recompute_job)
    schedule.every().day.at("19:00").do(daily_predict_job)
    schedule.every().day.at("19:15").do(daily_paper_trading_job)

    # Weekly maintenance
    schedule.every().sunday.at("02:00").do(weekly_fundamentals_job)
    schedule.every().sunday.at("03:00").do(weekly_retrain_job)

    logger.info("FINVEST AI worker started.")
    while True:
        schedule.run_pending()
        time.sleep(1)