"""Paper trading engine — opens and closes simulated positions based on
7D bullish signals. Honest costs, strict limits, full audit trail."""
import logging
from datetime import datetime, timezone, date

from finvest.database import (
    get_connection, has_open_trade, get_latest_prediction,
    get_model_val_delta, portfolio_state, list_companies,
)

logger = logging.getLogger(__name__)

STARTING_CAPITAL = 500_000.0
MAX_POSITIONS = 3
POSITION_PCT = 0.05
MIN_CONFIDENCE = 0.20
MIN_VAL_DELTA = 0.01
HOLD_DAYS = 7
# FIX: renamed for clarity. 0.0025 per leg × 2 legs = 0.5% round trip.
# Previously 0.005 per leg (0.25%+0.25% → 1.0% round trip, double).
COST_PER_LEG = 0.0025
TRADE_HORIZON = "7d"
MAX_PRICE_AGE_DAYS = 5


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_portfolio():
    conn = get_connection()
    row = conn.execute("SELECT id FROM paper_portfolio WHERE id = 1").fetchone()
    if not row:
        conn.execute(
            "INSERT INTO paper_portfolio (id, starting_capital, cash, created_at) VALUES (1, ?, ?, ?)",
            (STARTING_CAPITAL, STARTING_CAPITAL, _now()),
        )
        conn.commit()
        logger.info("Initialized paper portfolio with ₹%.0f", STARTING_CAPITAL)
    conn.close()


def _latest_price(symbol: str):
    conn = get_connection()
    row = conn.execute(
        "SELECT date, close FROM stock_prices WHERE symbol = ? ORDER BY date DESC LIMIT 1",
        (symbol,),
    ).fetchone()
    conn.close()
    return (row["date"], float(row["close"])) if row else (None, None)


def _price_age_days(symbol: str) -> int:
    pdate, _ = _latest_price(symbol)
    if not pdate:
        return 9999
    d = datetime.strptime(pdate, "%Y-%m-%d").date()
    return (date.today() - d).days


# FIX: count actual trading sessions, not calendar days. Matches the
# model's 7-trading-day training horizon.
def _trading_days_held(symbol: str, opened_date: str) -> int:
    conn = get_connection()
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM stock_prices WHERE symbol = ? AND date > ?",
        (symbol, opened_date),
    ).fetchone()
    conn.close()
    return int(row["n"]) if row else 0


def evaluate_signals() -> list[dict]:
    """Scan latest 7D predictions; open qualifying paper trades."""
    _ensure_portfolio()
    results = []
    for c in list_companies():
        sym = c["symbol"]
        outcome = {"symbol": sym, "action": "skip", "reason": ""}
        try:
            pred = get_latest_prediction(sym, TRADE_HORIZON)
            if not pred:
                outcome["reason"] = "no 7d prediction"
                results.append(outcome); continue

            if pred["direction"] != "bullish":
                outcome["reason"] = f"7d direction={pred['direction']}"
                results.append(outcome); continue

            conf = pred["confidence"] or 0
            if conf < MIN_CONFIDENCE:
                outcome["reason"] = f"confidence {conf*100:.0f}% < {MIN_CONFIDENCE*100:.0f}%"
                results.append(outcome); continue

            val_delta = get_model_val_delta(sym, TRADE_HORIZON)
            if val_delta < MIN_VAL_DELTA:
                outcome["reason"] = f"7d val edge {val_delta*100:+.1f}pp < {MIN_VAL_DELTA*100:.1f}pp"
                results.append(outcome); continue

            if has_open_trade(sym):
                outcome["reason"] = "already have open position"
                results.append(outcome); continue

            if _price_age_days(sym) > MAX_PRICE_AGE_DAYS:
                outcome["reason"] = f"price data stale ({_price_age_days(sym)}d old)"
                results.append(outcome); continue

            conn = get_connection()
            open_count = conn.execute(
                "SELECT COUNT(*) FROM paper_trades WHERE status = 'open'"
            ).fetchone()[0]
            cash = conn.execute(
                "SELECT cash FROM paper_portfolio WHERE id = 1"
            ).fetchone()["cash"]
            conn.close()

            if open_count >= MAX_POSITIONS:
                outcome["reason"] = f"max {MAX_POSITIONS} positions open"
                results.append(outcome); continue

            pos_value = min(STARTING_CAPITAL * POSITION_PCT, cash)
            if pos_value < 1000:
                outcome["reason"] = f"position too small (₹{pos_value:.0f})"
                results.append(outcome); continue

            pdate, price = _latest_price(sym)
            if not price or price <= 0:
                outcome["reason"] = "no price data"
                results.append(outcome); continue

            shares = int(pos_value // price)
            if shares <= 0:
                outcome["reason"] = "position too small for share price"
                results.append(outcome); continue
            actual_value = shares * price
            cost = actual_value * COST_PER_LEG  # FIX: one leg, not round-trip

            conn = get_connection()
            conn.execute(
                """INSERT INTO paper_trades
                   (symbol, horizon, opened_date, opened_price, shares, position_value,
                    entry_confidence, entry_prob_up, model_version, status, opened_at,
                    cost_paid)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)""",
                (sym, TRADE_HORIZON, pdate, price, shares, actual_value,
                 conf, pred["probability_up"], pred["model_version"], _now(), cost),
            )
            conn.execute(
                "UPDATE paper_portfolio SET cash = cash - ? WHERE id = 1",
                (actual_value + cost,),
            )
            conn.commit()
            conn.close()

            outcome["action"] = "opened"
            outcome["reason"] = f"{shares} shares @ ₹{price:.2f} = ₹{actual_value:,.0f} (conf {conf*100:.0f}%)"
            results.append(outcome)

            try:
                from finvest.alerts.telegram import send_trade_opened
                send_trade_opened(sym, shares, price, actual_value, conf, val_delta)
            except Exception as e:
                logger.warning("Trade-open alert failed for %s: %s", sym, e)
        except Exception as e:
            logger.exception("evaluate_signals failed for %s: %s", sym, e)
            outcome["reason"] = f"error: {e}"
            results.append(outcome)
    return results  # FIX: was missing — this is why paper-auto crashed


def evaluate_open_positions() -> list[dict]:
    """Close positions past their 7-trading-day hold, or on bearish signal."""
    _ensure_portfolio()
    conn = get_connection()
    open_positions = conn.execute(
        "SELECT * FROM paper_trades WHERE status = 'open'"
    ).fetchall()
    conn.close()

    results = []
    for p in open_positions:
        sym = p["symbol"]
        outcome = {"symbol": sym, "action": "hold", "reason": ""}
        try:
            # FIX: count trading sessions, not calendar days
            trading_days = _trading_days_held(sym, p["opened_date"])

            conn = get_connection()
            today_price_row = conn.execute(
                "SELECT close FROM stock_prices WHERE symbol = ? ORDER BY date DESC LIMIT 1",
                (sym,),
            ).fetchone()
            conn.close()
            if not today_price_row:
                outcome["reason"] = "no price data"
                results.append(outcome); continue
            current_price = float(today_price_row["close"])

            close_reason = None
            if trading_days >= HOLD_DAYS:
                close_reason = f"{trading_days} trading days elapsed (>= {HOLD_DAYS})"
            else:
                latest_pred = get_latest_prediction(sym, TRADE_HORIZON)
                if latest_pred and latest_pred["direction"] == "bearish":
                    close_reason = "7d signal flipped to bearish"

            if close_reason:
                cost_close = p["shares"] * current_price * COST_PER_LEG  # FIX: one leg
                gross = (current_price - p["opened_price"]) * p["shares"]
                total_cost = (p["cost_paid"] or 0) + cost_close
                net = gross - total_cost

                conn = get_connection()
                conn.execute(
                    """UPDATE paper_trades SET
                       close_date = ?, close_price = ?, close_reason = ?,
                       gross_pnl = ?, net_pnl = ?, cost_paid = ?,
                       status = 'closed' WHERE id = ?""",
                    (date.today().isoformat(), current_price, close_reason,
                     gross, net, total_cost, p["id"]),
                )
                conn.execute(
                    "UPDATE paper_portfolio SET cash = cash + ? WHERE id = 1",
                    (p["shares"] * current_price - cost_close,),
                )
                conn.commit()
                conn.close()
                outcome["action"] = "closed"
                outcome["reason"] = f"@ ₹{current_price:.2f} net ₹{net:+,.0f} ({close_reason})"

                # FIX: this alert was missing entirely from the original
                try:
                    from finvest.alerts.telegram import send_trade_closed
                    send_trade_closed(
                        sym, p["opened_price"], current_price,
                        gross, net, close_reason,
                    )
                except Exception as e:
                    logger.warning("Trade-close alert failed for %s: %s", sym, e)
            else:
                outcome["reason"] = f"held {trading_days}d, price ₹{current_price:.2f}"
            results.append(outcome)
        except Exception as e:
            logger.exception("evaluate_open_positions failed for %s: %s", sym, e)
            outcome["reason"] = f"error: {e}"
            results.append(outcome)
    return results


def portfolio_summary() -> dict:
    _ensure_portfolio()
    state = portfolio_state()  # FIX: import directly, not __import__ hack
    if not state:
        return {}
    p = state["portfolio"]
    open_positions = state["open"]
    closed = state["closed"]

    open_value = 0.0
    open_pnl = 0.0
    for pos in open_positions:
        _, price = _latest_price(pos["symbol"])
        if price:
            open_value += pos["shares"] * price
            open_pnl += (price - pos["opened_price"]) * pos["shares"]

    closed_pnl = sum((t["net_pnl"] or 0) for t in closed)
    total_equity = p["cash"] + open_value
    total_pnl = total_equity - p["starting_capital"]
    return {
        "starting_capital": p["starting_capital"],
        "cash": p["cash"],
        "open_value": open_value,
        "open_pnl": open_pnl,
        "closed_pnl": closed_pnl,
        "total_equity": total_equity,
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl / p["starting_capital"] * 100,
        "open_count": len(open_positions),
        "closed_count": len(closed),
        "open_positions": open_positions,
        "closed_trades": closed,
    }