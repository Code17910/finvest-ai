import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from finvest import __version__
from finvest.config import LOG_PATH, LOG_LEVEL
from finvest.database import init_db, sync_companies_from_csv, list_companies

app = typer.Typer(help="FINVEST AI - CLI-first autonomous financial intelligence system")
console = Console()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def setup_logging():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


# ---------------------------------------------------------------------------
# Phase 1 commands
# ---------------------------------------------------------------------------

@app.command()
def version():
    """Show FINVEST AI version."""
    console.print(f"[bold green]FINVEST AI[/] v{__version__}")


@app.command()
def init():
    """Initialise database and import companies from CSV."""
    setup_logging()
    init_db()
    n = sync_companies_from_csv()
    console.print(f"[green]✔[/] Database ready. {n} companies synced.")
    console.print("[dim]Run `finvest companies` to see the registry.[/dim]")


@app.command()
def companies():
    """List registered companies."""
    setup_logging()
    rows = list_companies()
    if not rows:
        console.print("[yellow]No companies found. Run `finvest init` first.[/]")
        return
    table = Table(title="FINVEST AI – Company Registry")
    table.add_column("Symbol", style="cyan")
    table.add_column("Name")
    table.add_column("Exchange")
    table.add_column("Sector")
    for r in rows:
        table.add_row(r["symbol"], r["name"], r["exchange"], r["sector"] or "")
    console.print(table)


@app.command()
def status():
    """Show system health and heartbeat."""
    setup_logging()
    from finvest.database import get_connection
    init_db()
    conn = get_connection()
    row = conn.execute("SELECT last_seen FROM heartbeat WHERE id = 1").fetchone()
    conn.close()
    console.print("[bold]FINVEST AI Status[/]")
    console.print(f"Version: {__version__}")
    console.print(f"DB path: {Path('data/finvest.db').resolve()}")
    console.print(f"Log path: {LOG_PATH.resolve()}")
    if row and row["last_seen"]:
        console.print(f"Last heartbeat: [green]{row['last_seen']}[/]")
    else:
        console.print("Last heartbeat: [yellow]Never[/]")


@app.command()
def start():
    """Run the autonomous agent in the foreground (heartbeat + scheduled scans)."""
    setup_logging()
    from finvest.worker import run_forever
    console.print("[bold green]Starting FINVEST AI agent...[/] Press Ctrl+C to stop.")
    try:
        run_forever()
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped by user.[/]")


# ---------------------------------------------------------------------------
# Phase 2 commands — market data ingestion
# ---------------------------------------------------------------------------

@app.command("fetch-prices")
def fetch_prices(
    symbol: Optional[str] = typer.Argument(None, help="NSE symbol e.g. RELIANCE. Omit with --all."),
    all_companies: bool = typer.Option(False, "--all", help="Fetch every company in the registry."),
    period: str = typer.Option("10y", help="yfinance period, e.g. 5y, 10y, max."),
):
    """Download historical OHLCV + corporate actions from Yahoo Finance."""
    setup_logging()
    from finvest.database import init_db as _init_db, list_companies as _list
    from finvest.ingestion.market_data import fetch_company, fetch_many

    _init_db()

    if all_companies:
        companies_list = _list()
        if not companies_list:
            console.print("[yellow]No companies. Run `finvest init` first.[/]")
            return
        console.print(f"[bold]Fetching {len(companies_list)} companies (period={period})...[/]")
        results = fetch_many(companies_list, period)
    elif symbol:
        results = [fetch_company(symbol.upper(), "NSE", period)]
    else:
        console.print("[red]Provide a symbol or use --all.[/]")
        raise typer.Exit(code=1)

    table = Table(title="Fetch Summary")
    table.add_column("Symbol", style="cyan")
    table.add_column("Yahoo")
    table.add_column("Prices", justify="right")
    table.add_column("Actions", justify="right")
    table.add_column("Status")
    for r in results:
        status_txt = "[red]error[/]" if r["error"] else "[green]ok[/]"
        table.add_row(r["symbol"], r["yahoo"], str(r["prices"]), str(r["actions"]), status_txt)
    console.print(table)

    if any(r["error"] for r in results):
        console.print("[yellow]One or more fetches failed. See logs for details.[/]")


@app.command()
def prices(
    symbol: str = typer.Argument(..., help="NSE symbol e.g. RELIANCE"),
    limit: int = typer.Option(10, help="How many recent rows to show."),
):
    """Show most recent stored prices for a company."""
    setup_logging()
    from finvest.database import get_recent_prices
    rows = get_recent_prices(symbol.upper(), limit)
    if not rows:
        console.print(f"[yellow]No prices stored for {symbol}. Run `finvest fetch-prices {symbol}` first.[/]")
        return
    table = Table(title=f"{symbol.upper()} — last {len(rows)} rows")
    for col in ("date", "open", "high", "low", "close", "adj_close", "volume"):
        table.add_column(col)
    for r in rows:
        table.add_row(
            r["date"],
            f"{r['open']:.2f}" if r["open"] is not None else "-",
            f"{r['high']:.2f}" if r["high"] is not None else "-",
            f"{r['low']:.2f}" if r["low"] is not None else "-",
            f"{r['close']:.2f}" if r["close"] is not None else "-",
            f"{r['adj_close']:.2f}" if r["adj_close"] is not None else "-",
            f"{int(r['volume']):,}" if r["volume"] is not None else "-",
        )
    console.print(table)


@app.command("data-status")
def data_status():
    """Data quality overview across all companies."""
    setup_logging()
    from finvest.database import prices_summary
    from finvest.ingestion.market_data import check_quality

    summary = prices_summary()
    if not summary:
        console.print("[yellow]No companies. Run `finvest init` first.[/]")
        return

    table = Table(title="Data Status")
    table.add_column("Symbol", style="cyan")
    table.add_column("Rows", justify="right")
    table.add_column("First date")
    table.add_column("Last date")
    table.add_column("Quality")
    for s in summary:
        if not s["rows"]:
            table.add_row(s["symbol"], "0", "-", "-", "[red]missing[/]")
            continue
        q = check_quality(s["symbol"])
        if q["status"] == "pass":
            q_display = "[green]pass[/]"
        else:
            issues_txt = "; ".join(q["issues"])
            q_display = f"[yellow]{q['status']}: {issues_txt}[/]"
        table.add_row(s["symbol"], str(s["rows"]), s["first_date"] or "-", s["last_date"] or "-", q_display)
    console.print(table)
# ---------------------------------------------------------------------------
# Phase 3 commands — financial fundamentals
# ---------------------------------------------------------------------------

@app.command("fetch-fundamentals")
def fetch_fundamentals(
    symbol: Optional[str] = typer.Argument(None, help="NSE symbol e.g. RELIANCE. Omit with --all."),
    all_companies: bool = typer.Option(False, "--all", help="Fetch every company."),
):
    """Download income statement, balance sheet, cash flow from Yahoo Finance."""
    setup_logging()
    from finvest.database import init_db as _init_db, list_companies as _list
    from finvest.ingestion.fundamentals import fetch_company, fetch_many
    from finvest.analytics.fundamentals import compute_ratios

    _init_db()
    if all_companies:
        companies_list = _list()
        if not companies_list:
            console.print("[yellow]No companies. Run `finvest init` first.[/]")
            return
        console.print(f"[bold]Fetching fundamentals for {len(companies_list)} companies...[/]")
        results = fetch_many(companies_list)
    elif symbol:
        results = [fetch_company(symbol.upper(), "NSE")]
    else:
        console.print("[red]Provide a symbol or use --all.[/]")
        raise typer.Exit(code=1)

    table = Table(title="Fundamentals Fetch Summary")
    table.add_column("Symbol", style="cyan")
    table.add_column("Q rows", justify="right")
    table.add_column("A rows", justify="right")
    table.add_column("Status")
    for r in results:
        q = r["income_q"] + r["balance_q"] + r["cashflow_q"]
        a = r["income_a"] + r["balance_a"] + r["cashflow_a"]
        status_txt = "[red]error[/]" if r["error"] else "[green]ok[/]"
        table.add_row(r["symbol"], str(q), str(a), status_txt)
    console.print(table)

    # Compute ratios after fetching
    console.print("[dim]Computing ratios...[/dim]")
    for r in results:
        if r["error"]:
            continue
        for pt in ("quarterly", "annual"):
            try:
                n = compute_ratios(r["symbol"], pt)
                console.print(f"  [dim]{r['symbol']} {pt}: {n} ratios[/dim]")
            except Exception as e:
                console.print(f"  [red]{r['symbol']} {pt} ratio error: {e}[/]")


@app.command()
def fundamentals(
    symbol: str = typer.Argument(..., help="NSE symbol e.g. RELIANCE"),
    period_type: str = typer.Option("quarterly", help="quarterly or annual"),
):
    """Show latest financial snapshot for a company."""
    setup_logging()
    from finvest.database import get_financials
    rows = get_financials(symbol.upper(), period_type)
    if not rows:
        console.print(f"[yellow]No fundamentals for {symbol}. Run `finvest fetch-fundamentals {symbol}` first.[/]")
        return
    latest_period = rows[0]["period_end"]
    latest = [r for r in rows if r["period_end"] == latest_period]
    table = Table(title=f"{symbol.upper()} — {period_type} income ({latest_period})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value (INR)", justify="right")
    income = [r for r in latest if r["statement"] == "income"]
    for r in income[:25]:   # cap rows for readability
        table.add_row(r["metric"], f"{r['value']:,.0f}")
    console.print(table)


@app.command()
def ratios(
    symbol: Optional[str] = typer.Argument(None, help="Omit to compare all companies."),
    period_type: str = typer.Option("quarterly", help="quarterly or annual"),
):
    """Show computed financial ratios for one company or peer comparison."""
    setup_logging()
    from finvest.database import get_ratios, list_companies

    if symbol:
        rows = get_ratios(symbol.upper(), period_type)
        if not rows:
            console.print(f"[yellow]No ratios for {symbol}. Run `finvest fetch-fundamentals {symbol}` first.[/]")
            return
        latest_period = rows[0]["period_end"]
        latest = [r for r in rows if r["period_end"] == latest_period]
        table = Table(title=f"{symbol.upper()} — ratios ({period_type}, {latest_period})")
        table.add_column("Ratio", style="cyan")
        table.add_column("Value", justify="right")
        for r in latest:
            v = r["value"]
            # percentage-style ratios
            if r["ratio"] in ("net_margin", "operating_margin", "roe", "roa", "roce"):
                table.add_row(r["ratio"], f"{v*100:.2f}%")
            else:
                table.add_row(r["ratio"], f"{v:.3f}")
        console.print(table)
    else:
        # Peer comparison: latest roe, net_margin, debt_to_equity per company
        table = Table(title=f"Peer Ratios — latest {period_type}")
        table.add_column("Symbol", style="cyan")
        table.add_column("ROE", justify="right")
        table.add_column("Net margin", justify="right")
        table.add_column("D/E", justify="right")
        table.add_column("Period")
        for c in list_companies():
            rs = get_ratios(c["symbol"], period_type)
            if not rs:
                table.add_row(c["symbol"], "-", "-", "-", "-")
                continue
            latest_period = rs[0]["period_end"]
            latest = {r["ratio"]: r["value"] for r in rs if r["period_end"] == latest_period}
            def fmt_pct(v):
                return f"{v*100:.1f}%" if v is not None else "-"
            def fmt_num(v):
                return f"{v:.2f}" if v is not None else "-"
            table.add_row(
                c["symbol"],
                fmt_pct(latest.get("roe")),
                fmt_pct(latest.get("net_margin")),
                fmt_num(latest.get("debt_to_equity")),
                latest_period,
            )
        console.print(table)



# ---------------------------------------------------------------------------
# Phase 4 commands — technical indicators
# ---------------------------------------------------------------------------

@app.command("fetch-benchmark")
def fetch_benchmark_cmd(period: str = typer.Option("10y", help="yfinance period.")):
    """Download Nifty 50 benchmark for beta computation."""
    setup_logging()
    from finvest.database import init_db
    from finvest.ingestion.benchmark import fetch_benchmark, BENCHMARK_LABEL
    init_db()
    n = fetch_benchmark(period)
    if n:
        console.print(f"[green]✔[/] Stored {n} rows for {BENCHMARK_LABEL}.")
    else:
        console.print("[red]Benchmark fetch returned no data. Check logs.[/]")


@app.command("compute-indicators")
def compute_indicators(
    symbol: Optional[str] = typer.Argument(None, help="NSE symbol. Omit with --all."),
    all_companies: bool = typer.Option(False, "--all", help="Compute for every company."),
):
    """Compute RSI, MACD, Bollinger, ATR, OBV, SMAs, returns, volatility, beta."""
    setup_logging()
    from finvest.database import init_db
    from finvest.analytics.pipeline import compute_for_symbol, compute_for_all
    init_db()
    if all_companies:
        results = compute_for_all()
    elif symbol:
        results = [compute_for_symbol(symbol.upper())]
    else:
        console.print("[red]Provide a symbol or use --all.[/]")
        raise typer.Exit(code=1)

    table = Table(title="Indicator Compute Summary")
    table.add_column("Symbol", style="cyan")
    table.add_column("Rows", justify="right")
    table.add_column("Status")
    for r in results:
        st = "[red]error[/]" if r["error"] else "[green]ok[/]"
        table.add_row(r["symbol"], str(r["rows"]), st)
    console.print(table)


@app.command()
def indicators(
    symbol: str = typer.Argument(..., help="NSE symbol"),
    limit: int = typer.Option(5, help="Number of recent rows."),
):
    """Show latest stored technical indicators for a company."""
    setup_logging()
    from finvest.database import get_indicator_rows
    rows = get_indicator_rows(symbol.upper(), limit)
    if not rows:
        console.print(f"[yellow]No indicators for {symbol}. Run `finvest compute-indicators {symbol}` first.[/]")
        return
    table = Table(title=f"{symbol.upper()} — last {len(rows)} indicator rows")
    for col in ("date", "close", "rsi_14", "macd_hist", "bb_width",
                "atr_14", "returns_1d", "volatility_20d", "beta_60d"):
        table.add_column(col)
    for r in rows:
        def f(v, dec=2):
            return f"{v:.{dec}f}" if v is not None else "-"
        table.add_row(
            r["date"], f(r["close"], 2),
            f(r["rsi_14"], 1), f(r["macd_hist"], 3),
            f(r["bb_width"], 4), f(r["atr_14"], 2),
            f((r["returns_1d"] or 0) * 100, 2) + "%",
            f((r["volatility_20d"] or 0) * 100, 1) + "%",
            f(r["beta_60d"], 2),
        )
    console.print(table)


@app.command("indicator-status")
def indicator_status():
    """Coverage summary: how many indicator rows per company."""
    setup_logging()
    from finvest.database import indicator_summary
    rows = indicator_summary()
    table = Table(title="Indicator Coverage")
    table.add_column("Symbol", style="cyan")
    table.add_column("Rows", justify="right")
    table.add_column("First date")
    table.add_column("Last date")
    for r in rows:
        table.add_row(r["symbol"], str(r["rows"]), r["first_date"] or "-", r["last_date"] or "-")
    console.print(table)

# ---------------------------------------------------------------------------
# Phase 5a commands — targets + feature preview
# ---------------------------------------------------------------------------

@app.command("compute-targets")
def compute_targets_cmd(
    symbol: Optional[str] = typer.Argument(None, help="NSE symbol. Omit with --all."),
    all_companies: bool = typer.Option(False, "--all", help="Compute for every company."),
):
    """Compute forward returns (targets) for 1D/7D/30D horizons."""
    setup_logging()
    from finvest.database import init_db
    from finvest.analytics.targets import compute_targets, compute_for_all
    init_db()
    if all_companies:
        results = compute_for_all()
    elif symbol:
        try:
            results = [{"symbol": symbol.upper(), "rows": compute_targets(symbol.upper()), "error": None}]
        except Exception as e:
            results = [{"symbol": symbol.upper(), "rows": 0, "error": str(e)}]
    else:
        console.print("[red]Provide a symbol or use --all.[/]")
        raise typer.Exit(code=1)

    table = Table(title="Target Compute Summary")
    table.add_column("Symbol", style="cyan")
    table.add_column("Rows", justify="right")
    table.add_column("Status")
    for r in results:
        st = "[red]error[/]" if r["error"] else "[green]ok[/]"
        table.add_row(r["symbol"], str(r["rows"]), st)
    console.print(table)


@app.command("targets")
def show_targets(
    symbol: str = typer.Argument(..., help="NSE symbol"),
    limit: int = typer.Option(5, help="Number of recent rows."),
):
    """Show computed forward returns for a company."""
    setup_logging()
    from finvest.database import get_forward_returns
    rows = get_forward_returns(symbol.upper(), limit)
    if not rows:
        console.print(f"[yellow]No targets for {symbol}. Run `finvest compute-targets {symbol}` first.[/]")
        return
    table = Table(title=f"{symbol.upper()} — forward returns (last {len(rows)})")
    for col in ("date", "fwd_1d", "fwd_7d", "fwd_30d", "dir_1d", "dir_7d", "dir_30d"):
        table.add_column(col)
    for r in rows:
        def pct(v):
            return f"{v*100:+.2f}%" if v is not None else "-"
        def dir_sym(v):
            if v is None:
                return "-"
            return "[green]up[/]" if v == 1 else "[red]down[/]"
        table.add_row(
            r["date"],
            pct(r["fwd_return_1d"]), pct(r["fwd_return_7d"]), pct(r["fwd_return_30d"]),
            dir_sym(r["direction_1d"]), dir_sym(r["direction_7d"]), dir_sym(r["direction_30d"]),
        )
    console.print(table)


@app.command("target-status")
def target_status():
    """Coverage summary of forward returns."""
    setup_logging()
    from finvest.database import target_summary
    rows = target_summary()
    table = Table(title="Target Coverage")
    table.add_column("Symbol", style="cyan")
    table.add_column("Rows", justify="right")
    table.add_column("Up days (1d)", justify="right")
    table.add_column("Down days (1d)", justify="right")
    table.add_column("Last date")
    for r in rows:
        up = r["up_1d"] if r["up_1d"] is not None else 0
        down = r["down_1d"] if r["down_1d"] is not None else 0
        table.add_row(r["symbol"], str(r["rows"]), str(up), str(down), r["last_date"] or "-")
    console.print(table)


@app.command("features-preview")
def features_preview(
    symbol: str = typer.Argument(..., help="NSE symbol"),
    limit: int = typer.Option(3, help="Rows to show."),
):
    """Preview the ML feature matrix for a company (last N usable rows)."""
    setup_logging()
    from finvest.models.features import build_features, list_feature_columns
    feats = build_features(symbol.upper())
    if feats.empty:
        console.print(f"[yellow]No features for {symbol}. Run compute-indicators first.[/]")
        return

    cols = list_feature_columns()
    available_cols = [c for c in cols if c in feats.columns]
    missing_cols = [c for c in cols if c not in feats.columns]

    # Show rows where at least the core technical features are present
    core = [c for c in ("sma_200", "beta_60d", "rsi_14") if c in feats.columns]
    usable = feats.dropna(subset=core).tail(limit)

    table = Table(title=f"{symbol.upper()} — feature preview (last {len(usable)} usable rows)")
    table.add_column("date", style="cyan")
    # Show only the most useful columns for readability
    show_cols = ["close", "rsi_14", "macd_hist", "atr_to_close",
                 "close_to_sma200", "volatility_20d", "beta_60d",
                 "roe", "net_margin", "debt_to_equity"]
    show_cols = [c for c in show_cols if c in usable.columns]
    for c in show_cols:
        table.add_column(c)
    for ts, row in usable.iterrows():
        def f(v, dec=3):
            return f"{v:.{dec}f}" if v is not None and pd.notna(v) else "-"
        table.add_row(ts.strftime("%Y-%m-%d"), *[f(row[c]) for c in show_cols])
    console.print(table)

    console.print(f"\n[dim]Total features available: {len(available_cols)}/{len(cols)}[/dim]")
    if missing_cols:
        console.print(f"[yellow]Missing features:[/] {', '.join(missing_cols)}")
    console.print(f"[dim]Total rows: {len(feats)}, usable (no NaN in core): {len(feats.dropna(subset=core))}[/dim]")

# ---------------------------------------------------------------------------
# Phase 5b commands — training + predictions
# ---------------------------------------------------------------------------

@app.command()
def train(
    symbol: Optional[str] = typer.Argument(None, help="NSE symbol. Omit with --all."),
    all_companies: bool = typer.Option(False, "--all", help="Train for every company."),
):
    """Train XGBoost direction models for 1D/7D/30D horizons."""
    setup_logging()
    from finvest.database import init_db
    from finvest.models.trainer import train_symbol, train_all
    init_db()
    if all_companies:
        results = train_all()
    elif symbol:
        results = train_symbol(symbol.upper())
    else:
        console.print("[red]Provide a symbol or use --all.[/]")
        raise typer.Exit(code=1)

    table = Table(title="Training Summary")
    table.add_column("Symbol", style="cyan")
    table.add_column("Horizon")
    table.add_column("Train", justify="right")
    table.add_column("Val", justify="right")
    table.add_column("Val acc", justify="right")
    table.add_column("Baseline", justify="right")
    table.add_column("Brier", justify="right")
    table.add_column("Status")
    for r in results:
        if r.get("error"):
            table.add_row(r["symbol"], r["horizon"], "-", "-", "-", "-", "-", f"[red]{r['error']}[/]")
        else:
            delta = r["val_accuracy"] - r["val_baseline"]
            marker = "[green]↑[/]" if delta > 0.01 else ("[red]↓[/]" if delta < -0.01 else "[yellow]=[/]")
            table.add_row(
                r["symbol"], r["horizon"],
                str(r["train_rows"]), str(r["val_rows"]),
                f"{r['val_accuracy']:.3f}",
                f"{r['val_baseline']:.3f}",
                f"{r['val_brier']:.3f}",
                f"{marker} ok",
            )
    console.print(table)


@app.command()
def predict(
    symbol: Optional[str] = typer.Argument(None, help="NSE symbol. Omit with --all."),
    all_companies: bool = typer.Option(False, "--all", help="Predict for every company."),
):
    """Generate fresh predictions using the latest trained models."""
    setup_logging()
    from finvest.database import init_db
    from finvest.models.predict import predict_symbol, predict_all
    init_db()

    if all_companies:
        results = predict_all()
    elif symbol:
        results = predict_symbol(symbol.upper())
    else:
        console.print("[red]Provide a symbol or use --all.[/]")
        raise typer.Exit(code=1)

    if not results:
        console.print("[yellow]No predictions generated. Run `finvest train SYMBOL` first.[/]")
        return

    table = Table(title="Fresh Predictions")
    table.add_column("Date", style="cyan")
    table.add_column("Symbol")
    table.add_column("Horizon")
    table.add_column("Direction")
    table.add_column("P(up)", justify="right")
    table.add_column("Confidence", justify="right")
    for r in results:
        dcolor = {"bullish": "green", "bearish": "red", "neutral": "yellow"}[r["direction"]]
        table.add_row(
            r["date"], r["symbol"], r["horizon"],
            f"[{dcolor}]{r['direction']}[/]",
            f"{r['prob_up']*100:.1f}%",
            f"{r['confidence']*100:.0f}%",
        )
    console.print(table)

@app.command()
def predictions(limit: int = typer.Option(20, help="Max rows to show.")):
    """Show all stored predictions, latest first."""
    setup_logging()
    from finvest.database import get_latest_predictions
    rows = get_latest_predictions(limit)
    if not rows:
        console.print("[yellow]No predictions stored. Run `finvest predict SYMBOL` first.[/]")
        return
    table = Table(title="Latest Predictions")
    table.add_column("Date", style="cyan")
    table.add_column("Symbol")
    table.add_column("Horizon")
    table.add_column("Direction")
    table.add_column("P(up)", justify="right")
    table.add_column("Confidence", justify="right")
    for r in rows:
        dcolor = {"bullish": "green", "bearish": "red", "neutral": "yellow"}.get(r["direction"], "white")
        table.add_row(
            r["prediction_date"], r["symbol"], r["horizon"],
            f"[{dcolor}]{r['direction']}[/]",
            f"{(r['probability_up'] or 0)*100:.1f}%",
            f"{(r['confidence'] or 0)*100:.0f}%",
        )
    console.print(table)


@app.command("model-status")
def model_status():
    """Show trained model versions and validation metrics."""
    setup_logging()
    from finvest.database import get_connection
    conn = get_connection()
    rows = conn.execute(
        """SELECT symbol, horizon, version, trained_at,
                  train_samples, val_samples, val_accuracy, val_baseline, val_brier
           FROM (SELECT mv.*, substr(mv.version, 1, instr(mv.version||'_', '_') - 1) AS symbol
                 FROM model_versions mv)
           ORDER BY symbol, horizon, trained_at DESC"""
    ).fetchall()
    conn.close()
    if not rows:
        console.print("[yellow]No models trained yet. Run `finvest train SYMBOL` first.[/]")
        return
    seen = set()
    table = Table(title="Model Status (latest per symbol/horizon)")
    table.add_column("Symbol", style="cyan")
    table.add_column("Horizon")
    table.add_column("Train", justify="right")
    table.add_column("Val", justify="right")
    table.add_column("Val acc", justify="right")
    table.add_column("Baseline", justify="right")
    table.add_column("Trained")
    for r in rows:
        key = (r["symbol"], r["horizon"])
        if key in seen:
            continue
        seen.add(key)
        table.add_row(
            r["symbol"], r["horizon"],
            str(r["train_samples"]), str(r["val_samples"]),
            f"{(r['val_accuracy'] or 0):.3f}",
            f"{(r['val_baseline'] or 0):.3f}",
            (r["trained_at"] or "")[:19],
        )
    console.print(table)

# ---------------------------------------------------------------------------
# Phase 6a commands — paper trading
# ---------------------------------------------------------------------------

@app.command("paper-auto")
def paper_auto():
    """Run paper trader: evaluate open positions, then open new trades on qualifying 7D signals."""
    setup_logging()
    from finvest.database import init_db
    from finvest.trading.paper_broker import evaluate_signals, evaluate_open_positions
    init_db()

    console.print("[bold]Evaluating open positions...[/]")
    exits = evaluate_open_positions()
    exit_table = Table(title="Position Exits")
    exit_table.add_column("Symbol", style="cyan")
    exit_table.add_column("Action")
    exit_table.add_column("Detail")
    for r in exits:
        color = {"closed": "green", "hold": "yellow"}.get(r["action"], "white")
        exit_table.add_row(r["symbol"], f"[{color}]{r['action']}[/]", r["reason"])
    console.print(exit_table)

    console.print("\n[bold]Evaluating new signals...[/]")
    entries = evaluate_signals()
    entry_table = Table(title="Signal Evaluation (7d bullish, conf >= 20%, val edge >= 1pp)")
    entry_table.add_column("Symbol", style="cyan")
    entry_table.add_column("Action")
    entry_table.add_column("Detail")
    for r in entries:
        color = {"opened": "green", "skip": "dim"}.get(r["action"], "white")
        entry_table.add_row(r["symbol"], f"[{color}]{r['action']}[/]", r["reason"])
    console.print(entry_table)


@app.command()
def portfolio():
    """Show paper trading portfolio — cash, positions, P&L."""
    setup_logging()
    from finvest.trading.paper_broker import portfolio_summary
    s = portfolio_summary()
    if not s:
        console.print("[yellow]No portfolio. Run `finvest paper-auto` first.[/]")
        return

    console.print(f"\n[bold]Paper Portfolio[/]")
    console.print(f"Starting capital: ₹{s['starting_capital']:,.0f}")
    console.print(f"Cash:             ₹{s['cash']:,.0f}")
    console.print(f"Open value:       ₹{s['open_value']:,.0f}  (unrealized ₹{s['open_pnl']:+,.0f})")
    console.print(f"Closed P&L:       ₹{s['closed_pnl']:+,.0f}")
    total_color = "green" if s["total_pnl"] >= 0 else "red"
    console.print(f"Total equity:     ₹{s['total_equity']:,.0f}  "
                  f"([{total_color}]₹{s['total_pnl']:+,.0f} / {s['total_pnl_pct']:+.2f}%[/])")
    console.print(f"Positions:        {s['open_count']} open / {s['closed_count']} closed\n")

    if s["open_positions"]:
        t = Table(title="Open Positions")
        for c in ("Symbol", "Opened", "Price", "Shares", "Value", "Confidence"):
            t.add_column(c)
        for p in s["open_positions"]:
            t.add_row(p["symbol"], p["opened_date"],
                      f"₹{p['opened_price']:.2f}", str(p["shares"]),
                      f"₹{p['position_value']:,.0f}",
                      f"{(p['entry_confidence'] or 0)*100:.0f}%")
        console.print(t)


@app.command("paper-history")
def paper_history(limit: int = typer.Option(20, help="Max closed trades to show.")):
    """Show closed paper trades with P&L."""
    setup_logging()
    from finvest.database import get_connection
    conn = get_connection()
    rows = conn.execute(
        """SELECT * FROM paper_trades WHERE status = 'closed'
           ORDER BY close_date DESC LIMIT ?""", (limit,),
    ).fetchall()
    conn.close()
    if not rows:
        console.print("[yellow]No closed trades yet.[/]")
        return
    t = Table(title="Closed Trades")
    for c in ("Symbol", "Opened", "Closed", "Entry", "Exit", "Shares", "Net P&L", "Reason"):
        t.add_column(c)
    for r in rows:
        color = "green" if (r["net_pnl"] or 0) >= 0 else "red"
        t.add_row(r["symbol"], r["opened_date"], r["close_date"] or "-",
                  f"₹{r['opened_price']:.2f}", f"₹{(r['close_price'] or 0):.2f}",
                  str(r["shares"]),
                  f"[{color}]₹{(r['net_pnl'] or 0):+,.0f}[/]",
                  (r["close_reason"] or "")[:30])
    console.print(t)

# ---------------------------------------------------------------------------
# Phase 6b commands — Telegram alerts
# ---------------------------------------------------------------------------

@app.command("telegram-test")
def telegram_test():
    """Send a test message to verify Telegram configuration."""
    setup_logging()
    from finvest.alerts.telegram import send_test, configured
    if not configured():
        console.print("[red]Telegram not configured.[/]")
        console.print("Add to .env:")
        console.print("  TELEGRAM_BOT_TOKEN=<your bot token>")
        console.print("  TELEGRAM_CHAT_ID=<your chat id>")
        console.print("\nThen re-run this command.")
        return
    ok, msg = send_test()
    if ok:
        console.print(f"[green]✔[/] Telegram message sent. Check your bot's chat.")
    else:
        console.print(f"[red]✗[/] {msg}")


@app.command("telegram-status")
def telegram_status():
    """Show Telegram alert configuration (token masked)."""
    setup_logging()
    from finvest.alerts.telegram import configured
    console.print("[bold]Telegram Alert Status[/]")
    if not configured():
        console.print("[yellow]Not configured.[/] Add to .env:")
        console.print("  TELEGRAM_BOT_TOKEN=...")
        console.print("  TELEGRAM_CHAT_ID=...")
        return
    from finvest import config
    token = config.TELEGRAM_BOT_TOKEN
    bot_id = token.split(":")[0] if ":" in token else token[:8]
    chat = config.TELEGRAM_CHAT_ID
    masked_chat = f"…{chat[-4:]}" if len(chat) > 4 else chat
    console.print(f"Status:  [green]configured[/]")
    console.print(f"Bot ID:  {bot_id}:•••••••• (secret masked)")
    console.print(f"Chat ID: {masked_chat}")
    console.print("\n[dim]Run `finvest telegram-test` to send a test message.[/]")

if __name__ == "__main__":
    app()