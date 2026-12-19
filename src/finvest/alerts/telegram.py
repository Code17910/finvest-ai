"""Send trade alerts to Telegram. Best-effort: never raises, never blocks trading."""
import logging

import requests

from finvest import config

logger = logging.getLogger(__name__)

API_BASE = "https://api.telegram.org"


def configured() -> bool:
    return bool(config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID)


def _send(text: str) -> bool:
    """POST to Telegram Bot API. Returns True on 200, False otherwise.
    Never raises — if Telegram is down or unconfigured, trading continues."""
    if not configured():
        logger.debug("Telegram not configured — skipping alert")
        return False
    try:
        url = f"{API_BASE}/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {
            "chat_id": config.TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code == 200:
            return True
        logger.warning("Telegram send failed: %s — %s", r.status_code, r.text[:200])
        return False
    except Exception as e:
        logger.warning("Telegram send exception: %s", e)
        return False


def _portfolio_line() -> str:
    """Best-effort snapshot of the paper portfolio for the alert footer."""
    try:
        from finvest.trading.paper_broker import portfolio_summary
        s = portfolio_summary()
        return (
            f"Portfolio: ₹{s['cash']:,.0f} cash · "
            f"{s['open_count']} open / {s['closed_count']} closed · "
            f"equity ₹{s['total_equity']:,.0f} ({s['total_pnl_pct']:+.2f}%)"
        )
    except Exception:
        return ""


def send_trade_opened(
    symbol: str,
    shares: int,
    price: float,
    value: float,
    confidence: float,
    val_delta: float,
) -> bool:
    """Fired immediately after paper_broker opens a new position."""
    text = (
        f"🟢 <b>TRADE OPENED</b>\n\n"
        f"Symbol: <b>{symbol}</b>\n"
        f"Shares: {shares} @ ₹{price:,.2f}\n"
        f"Position: ₹{value:,.0f}\n"
        f"Confidence: {confidence*100:.0f}%\n"
        f"Model edge (7d): {val_delta*100:+.1f}pp\n\n"
        f"<i>{_portfolio_line()}</i>"
    )
    return _send(text)


def send_trade_closed(
    symbol: str,
    entry_price: float,
    exit_price: float,
    gross_pnl: float,
    net_pnl: float,
    reason: str,
) -> bool:
    """Fired immediately after paper_broker closes a position."""
    pnl_pct = (exit_price / entry_price - 1) * 100 if entry_price else 0
    color = "🟢" if net_pnl >= 0 else "🔴"
    sign = "+" if net_pnl >= 0 else ""
    text = (
        f"{color} <b>TRADE CLOSED</b>\n\n"
        f"Symbol: <b>{symbol}</b>\n"
        f"Entry: ₹{entry_price:,.2f} → Exit: ₹{exit_price:,.2f}\n"
        f"Gross: {sign}₹{gross_pnl:,.0f} · Net: {sign}₹{net_pnl:,.0f} ({sign}{pnl_pct:.2f}%)\n"
        f"Reason: {reason}\n\n"
        f"<i>{_portfolio_line()}</i>"
    )
    return _send(text)


def send_test() -> tuple[bool, str]:
    """Used by `finvest telegram-test` to verify configuration."""
    if not configured():
        return False, "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set in .env"
    ok = _send(
        "⚠️ <b>FINVEST AI — Telegram test</b>\n\n"
        "Bot is working. You'll receive trade alerts here when paper positions "
        "open or close."
    )
    return ok, "sent" if ok else "send failed — check logs"