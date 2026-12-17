# Design Document: AI Finance Assistant

## 1. Goal and scope
Build an assistant that teaches personal finance to beginners. It must be useful, honest about what
it does not know, and safe: education only, never personalised advice.

**In scope:** six specialist agents, a LangGraph router, RAG with source attribution, live market data
with failure handling, a Streamlit UI, guardrails, tests, and an optional MCP server.
**Out of scope:** trading, user accounts, persistent storage of portfolios, regulated advice.

## 2. Architecture

![Architecture](architecture.png)

Layers, top to bottom:

1. **UI (Streamlit).** Three tabs. Thin: it draws, and delegates all logic to view-model functions.
2. **Orchestration (LangGraph).** Input check, router, parallel agent calls, synthesizer, output check.
3. **Agents.** One job each. Shared helper `explain_facts` implements "Python facts, LLM explains".
4. **Tools and retrieval.** Calculators, portfolio maths, market-data service, news client, Chroma search.
5. **External services.** OpenAI (`gpt-4o-mini`, `text-embedding-3-small`), yfinance, Alpha Vantage, Tavily.

### Request flow
1. The UI sends the question and the last turns of chat to `FinanceAssistant.ask`.
2. `check_input` blocks injections, sensitive data and over-long text, and flags advice requests.
3. The router (LLM with structured output, validated against a fixed list of agent names) returns one
   to three tasks, each with a self-contained query.
4. LangGraph `Send` runs the tasks in parallel. A failing agent becomes an error section; the rest continue.
5. The synthesizer stacks sections in router order, de-duplicates sources and adds the disclaimer once.
6. Output checks remove advice-like sentences. The UI renders sections, sources and disclaimer.

## 3. Requirement mapping

| Requirement | Where it lives |
|---|---|
| Six agents | `src/agents/` (Tax Education reuses the Q&A agent with tax categories) |
| LangGraph workflow and routing | `src/workflow/` |
| RAG, 50-100 articles, Chroma, categories, attribution | `src/rag/`, `knowledge_base/` (75 articles, 7 categories; includes how to read a 10-K, the three statements, P/E, market cap, who runs a company, EDGAR) |
| Real-time data, cache, rate limits, failures | `src/data/`, `src/utils/` |
| Streamlit multi-tab UI with charts | `src/web_app/` |
| Guardrails and disclaimers | `src/core/guardrails.py` |
| Tests, 80%+ coverage | `tests/`, `.coveragerc` (376 tests, 93% at last run) |
| MCP server (optional) | `src/mcp_server/` (8 tools, 1 resource, 1 prompt; stdio) |

## 4. Key design decisions

| Decision | Why | Trade-off |
|---|---|---|
| **Heading-aware chunks** (about 800 chars, 100 overlap, each starts "Title > Section") | A passage keeps its context, so searches match better | Slightly more chunks to embed |
| **Similarity gate** (`min_score` 0.25) | On-topic queries scored about 0.46-0.76 and off-topic about 0.16, so the gate refuses without calling the LLM | The threshold needs retuning if the corpus changes |
| **Answer only from retrieved text; refuse otherwise** | Prevents confident invention; saves cost | Some valid questions get "no source" until articles are added |
| **Original articles with source links** | Clear licensing; consistent beginner tone | Must be re-checked when rules change (limits, rates) |
| **Python computes, LLM explains** | Models are unreliable at arithmetic | More code than a single prompt |
| **Number-integrity check** | Catches invented numbers in code | May fall back to plain facts when the model rounds oddly |
| **Router picks agents with structured output, validated** | Cannot invent an agent; capped at three; falls back to Q&A | Router mistakes are possible; history helps follow-ups |
| **Stateless graph, UI keeps history** | Simple to test; sessions cannot leak into each other | History is resent each turn |
| **Synthesizer stacks sections, no LLM merge** | Each agent's [n] citations stay correct | Answer reads as labelled sections, not one voice |
| **Cache + retry + fallback provider; never raise into the UI** | Free data sources fail often | More moving parts to test |
| **View-model layer without Streamlit** | UI logic is unit-testable | One extra layer |
| **Guardrails in code, not only prompts** | A prompt is a request; code is a check | Pattern matching can be evaded |
| **MCP server as a thin layer over `tools.py`** | The tools reuse the app's code, so both doors give the same answers; tool logic is testable without the MCP library | Another entry point to keep safe: it applies the same input guardrails and never raises |

## 5. Component notes

**RAG.** Articles are Markdown with front matter (title, category, source name and URL, licence note,
date). Validation rejects missing fields, short articles and duplicate sources. The index rebuild is
idempotent. Retrieval can be filtered by category, which is how Tax Education limits itself to tax and
retirement material. Each answer lists the articles it actually cited.

**MCP server.** `src/mcp_server/tools.py` holds eight plain functions (quote, history, company profile,
portfolio, goal plan, knowledge search, categories, news); `server.py` registers them for any MCP client over stdio. It
runs on the 1.x and 2.x releases of the `mcp` package. Wrappers hide the test-only parameters from clients.
Free-text tools use `check_input`, so a blocked question never reaches the knowledge base. Keys come from
`.env`, never from the client config. It has no authentication, so it is for local use.

**Market data.** `safe_get_quote` never raises. Order: cache (5 min) then yfinance with retries (0.5 s,
1 s, 2 s backoff) then Alpha Vantage if a key exists. Error messages carry the exception type only, never
text that could contain a key or URL.

**Goal planning.** Closed-form compound growth with monthly compounding and end-of-month contributions.
**Risk appetite:** the user can state it in plain words (conservative, moderate, aggressive). Each profile
maps to an illustrative yearly return (3, 5 or 7 percent) and the plan also shows a lower case (2 points lower)
so the user sees what happens if markets disappoint, with a note that higher assumed returns usually mean
bigger ups and downs. A return the user gives always wins. With neither a rate nor a risk appetite, three
scenarios (3, 5, 7 percent) are shown with a tip to state a risk level. All rates are labelled as assumptions,
never predictions, and the assistant never tells the user which risk level to choose.

**Portfolio.** Weights, gain/loss and concentration (effective holdings = 1 / sum of squared weights).
Teaching thresholds: one holding over 25 percent, top three over 60 percent, fewer than five holdings.

**News.** Tavily results are treated as untrusted data: the model is told to ignore instructions inside
them, and the answer links the articles.

## 6. Threat model (guardrails)

| Risk | Mitigation | Residual risk |
|---|---|---|
| Prompt injection in the question | Pattern block before any model call | Novel phrasings |
| Injection inside news text | "Data, not instructions" rule; output checks | A model may still be influenced |
| Personal data pasted into chat | Block, never echo, redact from history | Unusual formats |
| Invented numbers | Compare every number with the gathered facts | Rounded or derived numbers fall back to facts |
| Advice or promises | Sentence removal; advice-request notice | Subtle advice that avoids the patterns |
| Key leakage | `.env` git-ignored; sidebar shows set/not set only; generic error messages | Misconfiguration by the user |
| Unauthenticated MCP tools | Local stdio only; same input guardrails; no tool takes actions or moves money | Not safe to expose over a network without auth |
| Cost abuse on a public deployment | Not deployed; recommend a spending cap and restricted access | Applies if hosted |

## 7. Testing strategy
- Unit tests for pure logic (chunking, calculators, portfolio, parsing, view-models, guardrails).
- Fakes for the LLM, market providers, embedder and vector store, so tests run offline and free.
- Integration tests for the graph (with LangGraph) and the real Streamlit app (`AppTest`).
- Real-service behaviour (OpenAI, Chroma, yfinance, Tavily) was checked by hand through the command-line
  checkpoints and the UI, not by automated tests.
- Coverage is measured with `pytest --cov=src`. Last run: 376 tests, 93% line coverage. One-off command-line
  scripts are excluded in `.coveragerc`. Lowest areas: production wiring in
  `assistant.py` (57%) and `factory.py` / `llm.py` (0%, they need real services).

## 8. Known limitations
- Knowledge base of 75 articles; coverage of tax filing and many niche topics is thin.
- No automated evaluation set for answer quality or routing accuracy.
- Guardrails are heuristic. Free market data can be delayed.
- Portfolio data lives only in the browser session.

## 9. Future work
1. Evaluation set: 50 questions with expected agent and source, tracked over time.
2. MCP server: add authentication and a remote (HTTP) transport before exposing it beyond a local machine.
3. More articles, especially tax filing; scheduled freshness review.
4. A moderation model as a second guardrail layer.
5. Streaming answers; deployment with authentication and a spending cap.

## 10. Rubric self-assessment (honest)

| Area (weight) | Evidence | Gap |
|---|---|---|
| Technical (40) | Six agents, LangGraph fan-out, RAG with attribution, resilient data layer | MCP server is local-only, with no authentication |
| UX (25) | Three tabs, charts, example questions, setup panel, clear errors | Layout checked on one machine and browser |
| Domain (20) | Education framing, disclaimers, grounded answers, concentration and goal tools | Thin tax coverage |
| Code quality and docs (15) | Layered modules, tests, README, this document | Lower coverage in the Portfolio tab and production wiring; real-service paths checked by hand only |
