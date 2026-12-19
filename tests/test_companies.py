import os
from pathlib import Path
import pytest

from finvest.database import init_db, sync_companies_from_csv, list_companies
from finvest.config import DB_PATH

@pytest.fixture(autouse=True)
def clean_db(tmp_path, monkeypatch):
    test_db = tmp_path / "test_finvest.db"
    monkeypatch.setattr("finvest.config.DB_PATH", test_db)
    monkeypatch.setattr("finvest.database.DB_PATH", test_db)
    yield
    if test_db.exists():
        test_db.unlink()

def test_company_registry_imports():
    init_db()
    n = sync_companies_from_csv()
    assert n >= 5
    rows = list_companies()
    symbols = {r["symbol"] for r in rows}
    assert "RELIANCE" in symbols
    assert "TCS" in symbols