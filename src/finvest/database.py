import sqlite3
import logging
import datetime

from finvest.config import DB_PATH, COMPANIES_CSV

logger = logging.getLogger(__name__)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS companies (
            symbol TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            exchange TEXT NOT NULL,
            sector TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS heartbeat (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            last_seen TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS stock_prices (
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, adj_close REAL,
            volume INTEGER,
            source TEXT,
            fetched_at TEXT,
            PRIMARY KEY (symbol, date)
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_prices_symbol ON stock_prices(symbol)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_prices_date ON stock_prices(date)")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS corporate_actions (
            symbol TEXT NOT NULL,
            ex_date TEXT NOT NULL,
            action_type TEXT NOT NULL,
            value REAL,
            details TEXT,
            source TEXT,
            fetched_at TEXT,
            PRIMARY KEY (symbol, ex_date, action_type)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS data_quality_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT,
            check_type TEXT,
            status TEXT,
            details TEXT,
            checked_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS financial_results (
            symbol TEXT NOT NULL,
            period_type TEXT NOT NULL,       -- 'quarterly' or 'annual'
            period_end TEXT NOT NULL,        -- ISO date
            statement TEXT NOT NULL,         -- 'income', 'balance', 'cashflow'
            metric TEXT NOT NULL,            -- raw yfinance field name
            value REAL,
            currency TEXT,
            source TEXT,
            fetched_at TEXT,
            PRIMARY KEY (symbol, period_type, period_end, statement, metric)
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_fin_symbol ON financial_results(symbol)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_fin_period ON financial_results(period_end)")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS financial_ratios (
            symbol TEXT NOT NULL,
            period_type TEXT NOT NULL,
            period_end TEXT NOT NULL,
            ratio TEXT NOT NULL,             -- 'roe', 'debt_to_equity', ...
            value REAL,
            computed_at TEXT,
            PRIMARY KEY (symbol, period_type, period_end, ratio)
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_ratio_symbol ON financial_ratios(symbol)")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS benchmark_prices (
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, adj_close REAL,
            volume INTEGER, source TEXT, fetched_at TEXT,
            PRIMARY KEY (symbol, date)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS technical_indicators (
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            close REAL,
            sma_20 REAL, sma_50 REAL, sma_100 REAL, sma_200 REAL,
            ema_12 REAL, ema_26 REAL,
            rsi_14 REAL,
            macd REAL, macd_signal REAL, macd_hist REAL,
            bb_upper REAL, bb_middle REAL, bb_lower REAL, bb_width REAL,
            atr_14 REAL, obv REAL,
            returns_1d REAL, returns_5d REAL, returns_20d REAL,
            volatility_20d REAL, beta_60d REAL,
            computed_at TEXT,
            PRIMARY KEY (symbol, date)
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_ti_symbol ON technical_indicators(symbol)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_ti_date ON technical_indicators(date)")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS forward_returns (
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            fwd_return_1d REAL, fwd_return_7d REAL, fwd_return_30d REAL,
            direction_1d INTEGER, direction_7d INTEGER, direction_30d INTEGER,
            computed_at TEXT,
            PRIMARY KEY (symbol, date)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            prediction_date TEXT NOT NULL,
            horizon TEXT NOT NULL,
            direction TEXT NOT NULL,
            probability_up REAL, probability_down REAL, confidence REAL,
            model_version TEXT,
            feature_snapshot TEXT,
            predicted_at TEXT
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_pred_symbol ON predictions(symbol)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_pred_date ON predictions(prediction_date)")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS model_versions (
            version TEXT PRIMARY KEY,
            horizon TEXT NOT NULL,
            trained_at TEXT,
            train_start TEXT, train_end TEXT,
            val_start TEXT, val_end TEXT,
            train_samples INTEGER, val_samples INTEGER,
            val_accuracy REAL, val_brier REAL, val_baseline REAL,
            features_used TEXT, hyperparams TEXT, artifact_path TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS prediction_outcomes (
            prediction_id INTEGER PRIMARY KEY,
            actual_return REAL,
            actual_direction TEXT,
            was_correct INTEGER,
            evaluated_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS paper_portfolio (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            starting_capital REAL,
            cash REAL,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS paper_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            horizon TEXT NOT NULL,
            opened_date TEXT NOT NULL,
            opened_price REAL NOT NULL,
            shares INTEGER NOT NULL,
            position_value REAL NOT NULL,
            entry_confidence REAL,
            entry_prob_up REAL,
            model_version TEXT,
            close_date TEXT,
            close_price REAL,
            close_reason TEXT,
            gross_pnl REAL,
            net_pnl REAL,
            cost_paid REAL,
            status TEXT NOT NULL DEFAULT 'open',
            opened_at TEXT
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_trades_status ON paper_trades(status)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_trades_symbol ON paper_trades(symbol)")



    conn.commit()
    conn.close()
    logger.info("Database initialised at %s", DB_PATH)


def sync_companies_from_csv():
    import pandas as pd
    from pathlib import Path
    if not COMPANIES_CSV.exists():
        logger.warning("Companies CSV not found: %s", COMPANIES_CSV)
        return 0
    df = pd.read_csv(COMPANIES_CSV)
    conn = get_connection()
    cur = conn.cursor()
    inserted = 0
    for _, row in df.iterrows():
        cur.execute(
            "INSERT OR REPLACE INTO companies (symbol, name, exchange, sector) VALUES (?, ?, ?, ?)",
            (row["symbol"], row["name"], row["exchange"], row["sector"]),
        )
        inserted += 1
    conn.commit()
    conn.close()
    logger.info("Synced %d companies from CSV", inserted)
    return inserted


def list_companies():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM companies ORDER BY symbol").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_heartbeat():
    conn = get_connection()
    now = datetime.datetime.now().isoformat()
    conn.execute("INSERT OR REPLACE INTO heartbeat (id, last_seen) VALUES (1, ?)", (now,))
    conn.commit()
    conn.close()
    return now


def prices_summary():
    """Return per-company row counts + latest date for the data-status command."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT c.symbol,
               c.exchange,
               COUNT(p.date) AS rows,
               MIN(p.date) AS first_date,
               MAX(p.date) AS last_date
        FROM companies c
        LEFT JOIN stock_prices p ON p.symbol = c.symbol
        GROUP BY c.symbol, c.exchange
        ORDER BY c.symbol
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_recent_prices(symbol: str, limit: int = 10):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM stock_prices WHERE symbol = ? ORDER BY date DESC LIMIT ?",
        (symbol, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def financial_summary():
    """Per-company count of financial rows + latest period for data-status style view."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT c.symbol, c.name,
               COUNT(f.value) AS rows,
               MAX(CASE WHEN f.period_type='quarterly' THEN f.period_end END) AS latest_q,
               MAX(CASE WHEN f.period_type='annual' THEN f.period_end END) AS latest_a
        FROM companies c
        LEFT JOIN financial_results f ON f.symbol = c.symbol
        GROUP BY c.symbol, c.name
        ORDER BY c.symbol
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_financials(symbol: str, period_type: str = "quarterly", statement: str = None):
    """Return financial_results rows for one company, optionally filtered."""
    conn = get_connection()
    if statement:
        rows = conn.execute(
            """SELECT * FROM financial_results
               WHERE symbol = ? AND period_type = ? AND statement = ?
               ORDER BY period_end DESC, metric""",
            (symbol, period_type, statement),
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT * FROM financial_results
               WHERE symbol = ? AND period_type = ?
               ORDER BY period_end DESC, statement, metric""",
            (symbol, period_type),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_ratios(symbol: str, period_type: str = "quarterly"):
    conn = get_connection()
    rows = conn.execute(
        """SELECT * FROM financial_ratios
           WHERE symbol = ? AND period_type = ?
           ORDER BY period_end DESC, ratio""",
        (symbol, period_type),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_indicator_rows(symbol: str, limit: int = 10):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM technical_indicators WHERE symbol = ? ORDER BY date DESC LIMIT ?",
        (symbol, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def indicator_summary():
    conn = get_connection()
    rows = conn.execute("""
        SELECT c.symbol,
               COUNT(ti.date) AS rows,
               MIN(ti.date) AS first_date,
               MAX(ti.date) AS last_date
        FROM companies c
        LEFT JOIN technical_indicators ti ON ti.symbol = c.symbol
        GROUP BY c.symbol
        ORDER BY c.symbol
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_forward_returns(symbol: str, limit: int = 5):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM forward_returns WHERE symbol = ? ORDER BY date DESC LIMIT ?",
        (symbol, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_latest_predictions(limit: int = 50):
    conn = get_connection()
    rows = conn.execute(
        """SELECT * FROM predictions
           ORDER BY prediction_date DESC, symbol, horizon LIMIT ?""",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def target_summary():
    conn = get_connection()
    rows = conn.execute("""
        SELECT c.symbol,
               COUNT(fr.date) AS rows,
               SUM(CASE WHEN fr.direction_1d = 1 THEN 1 ELSE 0 END) AS up_1d,
               SUM(CASE WHEN fr.direction_1d = 0 THEN 1 ELSE 0 END) AS down_1d,
               MIN(fr.date) AS first_date, MAX(fr.date) AS last_date
        FROM companies c
        LEFT JOIN forward_returns fr ON fr.symbol = c.symbol
        GROUP BY c.symbol
        ORDER BY c.symbol
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def portfolio_state():
    conn = get_connection()
    p = conn.execute("SELECT * FROM paper_portfolio WHERE id = 1").fetchone()
    if not p:
        conn.close()
        return None
    positions = conn.execute(
        "SELECT * FROM paper_trades WHERE status = 'open' ORDER BY opened_date DESC"
    ).fetchall()
    closed = conn.execute(
        "SELECT * FROM paper_trades WHERE status = 'closed' ORDER BY close_date DESC LIMIT 20"
    ).fetchall()
    conn.close()
    return {"portfolio": dict(p), "open": [dict(r) for r in positions],
            "closed": [dict(r) for r in closed]}


def get_latest_prediction(symbol: str, horizon: str = "7d"):
    conn = get_connection()
    row = conn.execute(
        """SELECT * FROM predictions WHERE symbol = ? AND horizon = ?
           ORDER BY predicted_at DESC LIMIT 1""",
        (symbol, horizon),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def has_open_trade(symbol: str) -> bool:
    conn = get_connection()
    row = conn.execute(
        "SELECT 1 FROM paper_trades WHERE symbol = ? AND status = 'open' LIMIT 1",
        (symbol,),
    ).fetchone()
    conn.close()
    return row is not None


def get_model_base_rate(symbol: str, horizon: str) -> float:
    """Read base_rate from hyperparams JSON of latest model."""
    import json
    conn = get_connection()
    row = conn.execute(
        """SELECT hyperparams FROM model_versions
           WHERE version LIKE ? AND horizon = ?
           ORDER BY trained_at DESC LIMIT 1""",
        (f"{symbol}_%", horizon),
    ).fetchone()
    conn.close()
    if not row or not row["hyperparams"]:
        return 0.5
    try:
        return float(json.loads(row["hyperparams"]).get("base_rate", 0.5))
    except Exception:
        return 0.5


def get_model_val_delta(symbol: str, horizon: str) -> float:
    """Return val_accuracy - val_baseline for the latest model."""
    conn = get_connection()
    row = conn.execute(
        """SELECT val_accuracy, val_baseline FROM model_versions
           WHERE version LIKE ? AND horizon = ?
           ORDER BY trained_at DESC LIMIT 1""",
        (f"{symbol}_%", horizon),
    ).fetchone()
    conn.close()
    if not row or row["val_accuracy"] is None or row["val_baseline"] is None:
        return -999.0
    return float(row["val_accuracy"]) - float(row["val_baseline"])