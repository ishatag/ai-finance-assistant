# Knowledge base: collection guide

Your assistant can only be as trustworthy as the articles behind it. Target: **50-100 articles**,
each from an official public source, each with a source URL so every answer can be cited.

## The workflow (about 5 minutes per article)

1. Pick a topic from the checklist below and find the official page for it.
2. Check the site is OK to reuse (see "Reuse rules").
3. Copy `knowledge_base/ARTICLE_TEMPLATE.md` to
   `knowledge_base/articles/<category>/<short-name>.md`
   (example: `articles/taxes/capital-gains.md`).
4. Fill in the front matter (title, category, source_name, source_url, license_note, retrieved date).
5. Paste ONLY the main article text under it. Keep the headings. Delete the template's last note.
6. Run the checker:  `python -m src.rag.validate_articles`

Save files as **UTF-8** (VS Code and Notepad do this by default).

## Where to collect (official sources)

| Source | Good for | Typical categories |
|---|---|---|
| investor.gov (SEC Office of Investor Education) | Investing basics, fees, risks, account types | investing_basics, risk_and_diversification, markets_and_trading |
| irs.gov (Publications and Tax Topics) | Capital gains, dividends, IRAs, tax basics | taxes, retirement_accounts |
| consumerfinance.gov (CFPB) | Saving, goals, retirement planning guides | planning_and_goals, retirement_accounts |
| dol.gov/ebsa (Employee Benefits Security Administration) | 401(k) and workplace plans | retirement_accounts |
| ssa.gov (Social Security) | Social Security retirement basics | retirement_accounts, planning_and_goals |
| treasurydirect.gov | Treasury bills, notes, bonds, I bonds, TIPS | investing_basics |
| federalreserve.gov (education pages) | Interest rates, how the Fed works | economy_and_inflation |
| bls.gov | Inflation and the Consumer Price Index | economy_and_inflation |
| fdic.gov (consumer education) | Saving, deposit insurance | planning_and_goals |

## Reuse rules (please read)

- In general, material created by U.S. federal government agencies is in the public domain
  (17 U.S.C. 105), and agencies usually ask you to credit the source. The FTC and Department of Labor
  say this on their own policy pages.
- **But not every item on a government site is government-created.** Images, logos and some third-party
  content can be copyrighted. We only use the article TEXT, never images.
- I have not checked every site's current policy for you. Each site has a copyright or website policy
  link in its footer. Look at it once per site, then write what it says in `license_note`.
- Organisations that are **not** government agencies (for example FINRA, Investopedia, banks, brokers,
  news sites) usually hold copyright. Do not paste their text. If one is useful, link to it in your
  README instead.
- Always keep `source_url` accurate. It is shown to users as the citation.

## Quality checklist

- One topic per article, roughly 300-1,500 words. Remove menus, ads, "related links" and footers.
- **Numbers that change every year** (contribution limits, tax brackets): keep the tax year in the
  title or text, for example "Traditional IRA (2026 rules)". The assistant must not present stale
  numbers as current.
- Prefer plain explanations aimed at beginners over legal or regulatory text.
- No personal recommendations ("you should buy X"). The assistant gives education, not advice.
- Each file must pass `python -m src.rag.validate_articles`.

## Suggested distribution (about 70 articles)

| Category | Target | Topic ideas (search the official site for each) |
|---|---|---|
| investing_basics | 15 | stocks; bonds; mutual funds; ETFs; index funds; stocks vs bonds; opening a brokerage account; market vs limit orders; dividends; stock splits; fees and expenses; reading a fund prospectus; Treasury bills, notes and bonds; I bonds and TIPS; robo-advisers |
| risk_and_diversification | 10 | what investment risk is; diversification; asset allocation; rebalancing; risk tolerance; time horizon; volatility; inflation risk; concentration risk (company stock); interest rate risk for bonds |
| retirement_accounts | 10 | 401(k); traditional IRA; Roth IRA; employer match; 403(b); required minimum distributions; rollovers; target-date funds; Social Security retirement basics; annuities basics |
| taxes | 12 | capital gains and losses; dividend taxes; tax-advantaged accounts; 529 plans; HSAs; tax-loss harvesting; wash sale rule; cost basis; Form 1099-B; marginal vs effective tax rate; standard vs itemized deduction; taxes on interest income |
| markets_and_trading | 10 | how the stock market works; exchanges; market indexes (S&P 500, Dow); market capitalization; bull and bear markets; short selling; margin; day-trading risks; IPOs; bid-ask spread |
| planning_and_goals | 8 | emergency fund; setting financial goals; budgeting; saving vs investing; paying off debt vs investing; paying for college; retirement savings targets; the time value of money |
| economy_and_inflation | 5 | inflation; interest rates and the Federal Reserve; recession; Consumer Price Index; economic growth |

## Sample articles

`articles/samples/` holds three short original articles so the search pipeline can be tested before
you have collected anything. **Delete that folder** once your real articles are in place.

## Checking progress

```
python -m src.rag.validate_articles     # counts per category, lists any problems (free, no API key)
python -m src.rag.build_index           # builds the search index (uses your OpenAI key, tiny cost)
python -m src.rag.demo_search "what is an ETF"
```
