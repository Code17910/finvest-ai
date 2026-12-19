# FINVEST AI – Phase 1

CLI-first autonomous financial intelligence system.

## Quick start

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
finvest init
finvest status
finvest companies
pytest -v