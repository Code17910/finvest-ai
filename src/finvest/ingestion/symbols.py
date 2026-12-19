"""NSE/BSE symbol ↔ Yahoo Finance ticker mapping."""
import logging

logger = logging.getLogger(__name__)

# Yahoo Finance special cases on NSE that don't follow the plain "<sym>.NS" rule.
# Add more as we encounter fetch failures.
_YAHOO_SPECIAL = {
    "M&M": "M%26M",
    "M&MFIN": "M%26MFIN",
    "BAJAJ-AUTO": "BAJAJ-AUTO",
    "BAJAJ_AUTO": "BAJAJ-AUTO",
    "L&TFH": "L%26TFH",
    "J&KBANK": "J%26KBANK",
}

def yahoo_symbol(symbol: str, exchange: str = "NSE") -> str:
    """Return the Yahoo Finance ticker for a given NSE/BSE symbol."""
    sym = symbol.strip().upper()
    base = _YAHOO_SPECIAL.get(sym, sym)
    suffix = ".NS" if exchange.upper() == "NSE" else ".BO"
    return f"{base}{suffix}"

def nse_symbol(yahoo: str) -> str:
    """Reverse: strip the suffix and unescape special chars."""
    sym = yahoo.upper()
    if sym.endswith(".NS") or sym.endswith(".BO"):
        sym = sym[:-3]
    for original, escaped in _YAHOO_SPECIAL.items():
        if escaped == sym:
            return original
    return sym