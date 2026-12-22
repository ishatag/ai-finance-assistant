# AI Finance Assistant

A multi-agent assistant that teaches personal-finance concepts. It answers from a curated,
source-attributed knowledge base, pulls live market data, analyses a portfolio, plans savings goals
and summarises recent news. **It provides education, not financial, tax or legal advice.**

**Demo video (about 6 minutes):** [Watch it on YouTube](https://youtu.be/nTdja4NxWkU)

![Architecture](docs/architecture.png)

## What it does

| Agent | What it is for | Where the facts come from |
|---|---|---|
| Finance Q&A | Explains investing concepts | RAG over 75 original, source-linked articles (Chroma) |
| Tax Education | Explains tax basics and retirement accounts | Same knowledge base, tax categories only |
| Market Analysis | Explains a quote, or company facts (CEO and listed leaders, sector, market cap, P/E) | yfinance (Alpha Vantage as backup) |
| Portfolio Analysis | Value, allocation, concentration warnings | Your holdings plus live prices |
| Goal Planning | "How much per month to reach $X?", with an optional risk appetite (conservative, moderate, aggressive) | Python calculators (no LLM maths) |
| News Synthesizer | Summarises recent headlines with links | Tavily search |

A **router** (LangGraph) reads each question and the recent chat, picks one to three agents, runs
them in parallel and stacks their answers into one response with sources and a disclaimer.

Three ideas run through the whole project:

1. **Grounding.** Answers come only from retrieved articles or tool output. With no good source the
   assistant says so instead of guessing.
2. **Python facts, LLM explains.** Prices, totals and projections are computed in code. The model
   only explains them, and a check rejects any number it adds.
3. **Education, not advice.** Disclaimers and advice filters are enforced in code, not just in prompts.

## Screenshots

| Chat | Portfolio | Market overview |
|---|---|---|
| ![Chat](docs/screenshots/chat.png) | ![Portfolio](docs/screenshots/portfolio.png) | ![Market](docs/screenshots/market.png) |

## Quick start

Requires Python 3.12 (Chroma does not yet support newer versions).

```powershell
# Windows PowerShell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then edit .env and add your keys
```

```bash
# macOS / Linux
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

| Key in `.env` | Needed for | Required? |
|---|---|---|
| `OPENAI_API_KEY` | Chat, router, embeddings | Yes |
| `TAVILY_API_KEY` | News agent | Optional (news is off without it) |
| `ALPHA_VANTAGE_API_KEY` | Backup price source | Optional |

Never commit `.env`. It is git-ignored.

Build the search index once, then start the app:

```powershell
python -m src.rag.validate_articles      # check the articles (free)
python -m src.rag.build_index            # embed and index them (a few cents)
python -m streamlit run src/web_app/app.py
```

Open http://localhost:8501. The sidebar has example questions and a Setup panel that shows which keys
are present (never their values).

## Using it

- **Chat tab:** ask anything. The answer shows which agents responded, the text, the sources and the
  disclaimer. Follow-up questions work ("and how is that different from a mutual fund?").
- **Portfolio tab:** type holdings, upload a CSV/JSON (`portfolio.sample.json` shows the format) or
  click *Load sample portfolio*, then *Analyze*. You get totals, allocation and gain/loss charts and
  teaching flags such as "one holding is over 25% of the portfolio". Then ask in Chat: "Explain my
  portfolio". A *Company profile* panel below shows sector, size, P/E and the leaders Yahoo Finance lists
  for any holding (with a reminder to confirm on the company's investor-relations page or SEC filings).
- **Market overview tab:** index tiles, an editable watchlist, a change chart, a price history and the same company profile panel.
  In Chat you can also ask "Who is the CEO of Apple?".
- **Glossary tab:** 42 short plain-English definitions (basics, markets, risk, retirement and taxes, planning, and a
  marked-as-informal slang section such as FOMO). Searchable, no AI calls; a button on each term asks the Chat tab
  for the longer, sourced answer.
- **Terminal:** `python -m src.workflow.chat --portfolio portfolio.sample.json` shows which agents the
  router picked for each question.

### MCP server (optional)

The same tools are also offered over **MCP (Model Context Protocol)**, so other AI apps such as Claude
Desktop can call them without touching this code. The app itself does not need it.

| Tool | What it does |
|---|---|
| `get_quote`, `get_price_history` | live price and daily closes (cached, retried, with a backup source) |
| `analyze_portfolio` | value, weights, gains and concentration flags for holdings you pass in |
| `plan_goal` | compound-growth projections (monthly amount needed, future value, years to goal), optional risk appetite |
| `search_knowledge`, `list_categories` | search the 75 articles; every passage carries its source link |
| `get_company_profile` | sector, size, headline numbers and listed leaders (flagged as possibly out of date) |
| `get_news` | recent headlines with links (needs `TAVILY_API_KEY`) |

It also offers a `finance://disclaimer` resource and an `explain_to_beginner` prompt. Every tool reuses the
app's own code, passes free text through the same input guardrails, never raises, and returns the
education-not-advice disclaimer.

To connect Claude Desktop, add this to its MCP config (Settings > Developer > Edit config), using your own
folder path, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "ai-finance-assistant": {
      "command": "C:\\path\\to\\ai_finance_assistant\\.venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp_server.server"],
      "env": { "PYTHONPATH": "C:\\path\\to\\ai_finance_assistant" }
    }
  }
}
```

API keys are read from the project's `.env`; never put them in this config file.

### Adding knowledge

Articles are Markdown files with front matter (see `knowledge_base/ARTICLE_TEMPLATE.md`) in
`knowledge_base/articles/<category>/`. Validate, then rebuild the index:

```powershell
python -m src.rag.validate_articles
python -m src.rag.build_index
python -m src.rag.demo_search "what is an ETF"     # see scores and sources
```

## Guardrails

All enforced in code (`src/core/guardrails.py`), because a prompt is a request and code is a check.

| When | Check | Result |
|---|---|---|
| Input | Prompt injection ("ignore your instructions") | Refused before any model sees it |
| Input | SSN, card number, API-key-looking text | Refused, never echoed, removed from chat history |
| Input | "Should I buy X?" | Answered with a "can't give advice" notice, then education |
| Input | Very long messages | Refused |
| Retrieval | Similarity below `min_score` | "I don't have a source", no model call |
| Output | Advice or promise sentences ("you should buy", "guaranteed returns") | Sentence removed |
| Output | A number not present in the gathered facts | Plain facts shown instead of the model's text |
| Always | Disclaimer | Added by code to every answer |

These are pattern-based first layers. A cleverly reworded attack can get through.

## Reliability

Market data is cached (5 min), retried with backoff, falls back to a second provider, and never
raises into the UI: a failure becomes a plain message. Error messages never include keys or raw
exception text. If one agent fails, the others still answer.

## Testing

```powershell
pytest                                     # all tests, no network or API cost
pytest --cov=src --cov-report=term-missing # with coverage
```

At the last run: 376 tests passed with 93% line coverage (target was 80%+). Tests use fake models,
fake markets and an in-memory vector store, so they are fast and free. The least-covered areas are the
Portfolio tab's upload and chart wiring and the production wiring in `assistant.py` and `factory.py`,
which need real services.
`tests/test_web_app.py` drives the real Streamlit app headlessly.

## Project layout

```
src/
  agents/     six agents + shared helpers
  core/       config, LLM client, calculators, portfolio, guardrails
  data/       market data (cache, retry, fallback), price history, news
  rag/        chunking, embeddings, Chroma store, retriever, article tools
  workflow/   LangGraph router, parallel fan-out, synthesizer, assistant
  web_app/    Streamlit app: view-models (testable), charts, tabs, theme (style.py, .streamlit/config.toml)
  mcp_server/ optional MCP server: the tools above, offered to other AI apps
  utils/      cache, retry, logging
tests/        pytest suite
knowledge_base/  articles (each with its source link and licence note in the front matter)
docs/         architecture diagram, design document, demo script
config.yaml   non-secret settings
```

## Limitations and future work

- Not financial advice, and not a regulated product.
- The knowledge base has 75 articles. Topics outside it (for example detailed tax-filing steps) get a
  polite "no source" answer.
- Follow-up questions rely on the router rewriting them using recent chat history.
- Guardrails are pattern-based, and there is no automated answer-quality evaluation set yet.
- The MCP server has no authentication and is meant for local use over stdio, not for hosting on the internet.
- Market data from free sources can be delayed or unavailable.

## Sources and licensing

All 75 articles are original educational text written for this project. Each one links to the official
public source it was checked against (SEC Investor.gov, IRS, CFPB, BLS, and others) and carries a
licence note. See `knowledge_base/sources.csv`. Rules and limits change, so confirm current figures at
the linked source.
