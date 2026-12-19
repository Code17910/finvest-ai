import pytest
from finvest.database import init_db, sync_companies_from_csv
from finvest.analytics.fundamentals import _safe_div, _lookup, ALIASES


@pytest.fixture(autouse=True)
def clean_db(tmp_path, monkeypatch):
    test_db = tmp_path / "test_finvest.db"
    monkeypatch.setattr("finvest.config.DB_PATH", test_db)
    monkeypatch.setattr("finvest.database.DB_PATH", test_db)
    yield
    if test_db.exists():
        test_db.unlink()


def test_safe_div():
    assert _safe_div(10, 2) == 5
    assert _safe_div(10, 0) is None
    assert _safe_div(None, 2) is None
    assert _safe_div(10, None) is None


def test_lookup_aliases():
    rows = {"Total Revenue": 1000, "Net Income": 200}
    assert _lookup(rows, "revenue") == 1000
    assert _lookup(rows, "net_income") == 200
    assert _lookup(rows, "total_assets") is None


def test_alias_map_complete():
    required = ["revenue", "net_income", "total_assets", "total_equity",
                "operating_cash", "eps", "total_debt"]
    for key in required:
        assert key in ALIASES
        assert isinstance(ALIASES[key], list)
        assert len(ALIASES[key]) >= 1


def test_schema_initialises():
    init_db()
    sync_companies_from_csv()
    from finvest.database import get_connection
    conn = get_connection()
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert "financial_results" in tables
    assert "financial_ratios" in tables