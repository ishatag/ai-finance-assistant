# AI Finance Assistant

A multi-agent assistant that teaches financial concepts, using retrieval over a
curated knowledge base and live market data. It provides education, not financial advice.

## Setup (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your OPENAI_API_KEY in .env
```

## Check that it works

```powershell
python -m src.core.hello_llm
pytest
```

## Layout

```
src/
  agents/    the six specialist agents
  core/      config loading and the LLM client
  data/      market data tools (yfinance, Alpha Vantage)
  rag/       knowledge base: chunking, embeddings, retrieval
  web_app/   Streamlit interface
  utils/     logging, guardrails, helpers
  workflow/  LangGraph router and state
tests/
config.yaml  non-secret settings
.env         secrets (git-ignored)
```
