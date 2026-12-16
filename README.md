# FinSight AI — Financial Intelligence Platform

Local-first starter MVP. No API key required. Includes synthetic sample data, lexical evidence retrieval, chronological forecasting baseline comparison, statistical testing, FastAPI and Streamlit. Not investment advice.

## Windows PowerShell
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Optional API: `python -m uvicorn api:app --reload` (docs at http://127.0.0.1:8000/docs).
Tests: `python -m pytest`.

## Research roadmap (not implemented)
Real SEC filings and market data ingestion, FinBERT sentiment, dense/hybrid retrieval, LLM answer generation and groundedness evaluation, MLflow tracking, drift monitoring. Replace synthetic data before making empirical claims. Current retrieval returns excerpts, not generated answers. Forecasting is a simple educational baseline; the return t-test assumes independent observations and is exploratory.
