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
python -m src.data.demo_quotes AAPL MSFT ZZZZZ
pytest
```

## Knowledge base (RAG)

See `knowledge_base/README.md` for how to collect articles.

```powershell
python -m src.rag.validate_articles     # check your articles (free)
python -m src.rag.build_index           # build the search index
python -m src.rag.demo_search "what is an ETF"
```

## Layout

```
src/
  agents/    the six specialist agents
  core/      config loading and the LLM client
  data/      market data service (yfinance, Alpha Vantage, cache, retry)
  rag/       knowledge base: chunking, embeddings, retrieval
  web_app/   Streamlit interface
  utils/     logging, guardrails, helpers
  workflow/  LangGraph router and state
tests/
knowledge_base/  articles (Markdown + front matter) that feed the RAG index
config.yaml  non-secret settings
.env         secrets (git-ignored)
```
