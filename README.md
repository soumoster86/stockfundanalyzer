# Fundamental Stock Analyzer (ML)

A self-learning fundamental analysis tool: Quality Score Engine + global ML
outperformance model + multi-factor ranking + forensic red-flag detection.

## Branding

The app logo lives in `assets/` (`logo.svg` vector + `logo.png` raster). It's
wired into the Streamlit page icon (browser tab), the login header, and the main
app header. To restyle, edit `assets/logo.svg` and re-export the PNG.

## Quick start

```bash
pip install -r requirements.txt
# Option A — real login (recommended):
python -m src.auth yourpassword   # paste salt$hash into .streamlit/secrets.toml
streamlit run app.py
# Option B — local demo only (fail-open demo/demo):
#   PowerShell:  $env:STOCKFUN_DEMO="1"; streamlit run app.py
```

## Expected CSV schema (one row per ticker per period)

Required keys: `ticker`, `date`

Metric columns (all optional but more = better scoring):

| Group | Columns |
|---|---|
| Financial Performance | revenue_growth, eps_growth, operating_profit_growth, fcf_growth, ebitda_growth |
| Profitability | roe, roce, net_margin, operating_margin, gross_margin |
| Financial Strength | debt_to_equity, interest_coverage, current_ratio, cash_position |
| Shareholder | dividend_yield, dividend_growth, buyback_yield, promoter_holding_change |
| Valuation | pe, pb, ev_ebitda, peg, price_sales |

For red flags (raw levels, so YoY can be computed): net_profit,
operating_cash_flow, receivables, revenue, shares_outstanding, total_debt,
auditor, promoter_pledge_pct, insider_net_buy, related_party_txn_flag.

For training the ML model: `fwd_return` (the stock's forward 3-5yr return)
and `bench_fwd_return` (benchmark forward return over the same window),
both measured as-of `date`.

## Sector-relative scoring & explainability

**Sector grouping:** if a `sector` column is present (the fetcher fills it
automatically from Yahoo), the app can rank each stock against its *sector
peers* rather than the whole universe — so a bank's ROE and debt levels are
judged against other banks, not against software firms. Toggle it in the
sidebar. Sectors with fewer than 5 stocks fall back to whole-universe ranking
automatically (ranking 2 stocks against each other is meaningless).

**Explainability:** the Single Stock Report shows *why* a stock got its score —
its top strengths and weakest areas versus peers (as percentiles), a plain-
English summary, and the category breakdown. This makes the score auditable
instead of a black box.

## Data-quality layer (completeness & sanity guards)

Two checks surface where the underlying data can't be trusted, so a score built
on thin or distorted inputs isn't read with false confidence (`src/data_quality.py`):

**Completeness** — each stock shows how many of the ~20 core metrics actually
populated (e.g. "13/20"). Stocks under 50% are flagged low-confidence. The app
also picks each stock's latest *substantially-populated* fiscal row, so a stock
whose newest year hasn't fully reported falls back to its last complete year
rather than ranking on a stub.

**Sanity / corporate-action guards** — flags rows whose figures are distorted:
revenue or share count jumping >150% year-over-year (likely merger/demerger/
split), negative equity (D/E and ROE meaningless), P/E above 200, margins above
100%, ROE above 100% (tiny equity base), or dividend yield above 25%. These get
a "verify manually" warning and can be filtered out in the ranking via the
**Data** filter.

**Missing values are skipped, not punished:** a metric with no data is left out
and the remaining weights are renormalized for that stock. A stock with fewer
than half of the usable metrics is left unrated (N/A) instead of scoring near
zero. One exception: a blank dividend or buyback yield counts as 0 when the row
has market data, because Yahoo omits those fields for companies that pay nothing.

**Broken values rank worst, not best:** for lower-is-better metrics a naive
inverted rank would make a negative P/E, P/B, EV/EBITDA or D/E look like the
cheapest / least-levered stock. The scorer instead ranks negative values at the
bottom, and treats a loss-maker's blank P/E (Yahoo omits it when EPS < 0) as the
worst P/E rather than dropping it from the Valuation score.

*Honest limitation:* a clean demerger where the data provider restates the prior
year (so no year-over-year jump appears) is invisible to these checks — only the
resulting weak fundamentals show. Always sanity-check restructured companies
against their actual filings.

## Configurable scoring weights

The Quality Score is a weighted blend of five categories (Financial Performance,
Profitability, Financial Strength, Shareholder Metrics, Valuation). The sidebar
lets you change that blend live and re-score the whole universe:

- **Presets** — Balanced (default), Value tilt, Quality tilt, Growth tilt,
  Safety tilt — express common emphases in one click.
- **Custom** — set each category weight by slider. Weights need not sum to 1;
  the engine renormalizes. The sidebar shows the effective percentage mix.

Changing weights instantly reshapes the ranking and the per-stock
strengths/weaknesses, so the tool reflects *your* view of what matters rather
than one fixed opinion. (Per-metric weights within a category stay at their
defaults; `build_config()` in `src/quality_score.py` is the seam if you want to
expose those too.)

## Interface

- **Single Stock Report** — a semicircular **quality gauge** (color-coded by
  band), red-flag and data-quality panels, the "Why this score?" explainability
  breakdown, category scores, and a **quality trend** showing whether the
  stock's score is improving or declining across its available fiscal years
  (each year scored against that year's peers; flags when peer-group sizes
  differ enough to make the comparison less reliable).
- **Universe Ranking** — searchable, **sector-filterable** leaderboard with
  visual score/quality bars, flag (🚩) and data-warning (⚠️) badges, a Top
  25/50/100/All limiter (so a 2,000+ stock universe stays responsive), and CSV
  export of the current view.
- **Compare** — put 2–5 stocks side by side: a category **radar chart** each,
  quality scores, a metrics comparison table, and per-stock red flags.
- **Sector Overview** — average/median/best quality per sector, stock counts,
  the top stock in each sector, and a bar chart of average quality by sector, so
  you can see where quality clusters before drilling in.

A summary banner (universe size, sectors, average quality, data warnings) shows
the moment data loads. The Single Stock Report uses a **category radar chart**;
the Universe Ranking includes an expandable **score-distribution histogram**.

## Access control (login gate)

The app is protected by a lightweight login (`src/auth.py`). It keeps casual
visitors out — a *soft* gate, not strong security (fine for public-fundamentals
data, not for anything sensitive).

**Set it up:**
1. Generate a password hash locally (PBKDF2 + salt):
   ```bash
   python -m src.auth YOURPASSWORD
   ```
2. Add credentials to **Streamlit Cloud → app → Settings → Secrets** (or a local
   `.streamlit/secrets.toml`, which is gitignored):
   ```toml
   [auth.users]
   soumo = "salt$pbkdf2_hex_digest_from_step_1"
   ```
   Add as many `username = "salt$hash"` lines as you want.
3. **Fail-closed:** if no users are configured, the app shows setup instructions
   and will not load. For local exploration without secrets:
   ```bash
   # PowerShell
   $env:STOCKFUN_DEMO="1"; streamlit run app.py
   ```
   That enables **demo / demo** with a visible warning — never use demo mode on
   a public deploy.

Passwords are never stored or committed in plaintext (only salted PBKDF2 hashes
in secrets). A "Log out" control appears in the sidebar once signed in.

## Deploying to Streamlit Community Cloud

The app is deploy-ready (fetch fundamentals locally, then upload/analyze on the cloud).

1. **Push to GitHub** — this folder, including `src/`, `requirements.txt`,
   `.streamlit/config.toml`, and (optionally) `demo_data.csv`. `.gitignore`
   excludes caches.
2. **Sign in** at https://share.streamlit.io with GitHub.
3. **New app** → pick the repo, branch `main`, main file `app.py` → Deploy.
4. First build takes a few minutes; every later `git push` redeploys.

Notes:
- `requirements.txt` is intentionally slim (streamlit, pandas, numpy,
  scikit-learn, pillow, joblib). LightGBM/XGBoost live in optional
  `requirements-ml.txt` for local training; yfinance is installed only when
  running the fetcher. On Cloud the model falls back to RandomForest.
- **Workflow:** run `python -m src.fetch_fundamentals` on your machine to produce
  a CSV, then upload that CSV to the live app. The fetcher is not part of the
  deployed app.
- Bundling `demo_data.csv` gives visitors a **Load demo data** button so they
  can explore without uploading.
- Model training on the cloud is **ephemeral** — scores are kept in session state
  for the browser session and are not persisted across redeploys (and aren't
  meaningful until forward-return labels exist anyway).
- **Watchlists** can stay session-only, or use Supabase (add `supabase` to
  Cloud packages / `requirements.txt` and set `[supabase]` secrets — see
  *Durable watchlists* above).
- Public Community Cloud apps are visible to anyone with the link; don't commit
  anything sensitive.

## Schema validation & units

On upload the app validates `ticker` / `date`, warns about sparse YoY history,
and auto-converts growth columns that look like percent points (e.g. `12`) into
decimals (`0.12`). Conventions:

| Kind | Examples | Storage | UI display |
|------|----------|---------|------------|
| Growth / returns | `revenue_growth`, `fwd_return` | decimal (0.12) | percent points (12%) |
| Profitability | `roe`, margins, `dividend_yield` | percent points (12) | as-is |
| Multiples | `pe`, `pb`, `debt_to_equity` | ratio | as-is |

## ML labels (forward returns)

```bash
pip install yfinance
python -m src.build_labels --in fundamentals.csv --out labeled.csv \
  --horizon-years 3 --benchmark ^NSEI
```

Re-upload `labeled.csv`, open **Train Model**, train, then download the
`.joblib` bundle to reuse later (upload works on Cloud too for that session).

## India governance overlay

Yahoo leaves promoter pledge / insider / auditor / related-party blank. Upload a
governance CSV from the sidebar (template download provided). Columns:
`ticker`, optional `date`, `auditor`, `promoter_pledge_pct`,
`promoter_holding_change`, `insider_net_buy`, `related_party_txn_flag`.

## Institutional scores

- **Piotroski F** (0–9) — financial health checklist  
- **Altman Z** — bankruptcy risk (🟢 / 🟡 / 🔴)  
- **Beneish M** — earnings-manipulation risk (🟢 unlikely · 🔴 likely if M > −1.78)

## Watchlist, screens & peers

- **Watchlist** page — quality snapshot, **alerts** (low quality, red flags,
  Z/M risk, weak F-score, data warnings), sector concentration, market-cap mix,
  open/remove, CSV import/export. Storage is **session-only by default**; enable
  Supabase for a durable per-user list (see below).
- **Screens** on Universe Ranking — built-in presets (Clean quality, Value
  quality, Low leverage, Watchlist only) plus save-your-own filter bundles.
  **Market-cap buckets** (Large / Mid / Small / Micro) when `market_cap` is
  present (fetcher provides it).
- **Peers** on the Single Stock Report — top quality names in the same
  **industry** when available, else **sector**, with one-click open.
- **Research note** download on the Report tab (Markdown one-pager you can
  share or convert to PDF offline).

### Durable watchlists (optional Supabase)

Without extra config the list lives in Streamlit `session_state` (lost on
refresh). To persist per logged-in user:

1. Create a free project at [supabase.com](https://supabase.com).
2. In the SQL editor, run `sql/watchlist_supabase.sql` (creates
   `public.watchlist_items`).
3. Add secrets (local `.streamlit/secrets.toml` or Streamlit Cloud → Secrets):
   ```toml
   [supabase]
   url = "https://YOUR_PROJECT.supabase.co"
   key = "YOUR_SERVICE_ROLE_KEY"
   ```
   Prefer the **service_role** key only on a trusted Streamlit server (it
   bypasses RLS). Never commit real keys.
4. Install the client (Cloud: add to `requirements.txt` or install optional
   extras locally):
   ```bash
   pip install -r requirements-supabase.txt
   # or: pip install supabase
   ```
5. Restart and sign in — the Watchlist page caption shows **Storage: Supabase**.
   Add/remove from Report, Ranking, or Watchlist write through to Postgres.
   On login the list is re-hydrated for that username.

Env fallbacks: `SUPABASE_URL`, `SUPABASE_KEY` (or `SUPABASE_SERVICE_KEY`).
If Supabase is misconfigured or unreachable, the app falls back to the session
cache and shows a warning on the Watchlist page.

## CI, daily fundamentals & re-score

GitHub Actions:

- `.github/workflows/ci.yml` — pytest + ruff on push/PR; offline rescore smoke.
- `.github/workflows/daily-fundamentals.yml` — **daily** (02:00 UTC) Yahoo fetch
  of `stocks.csv` → `fundamentals.csv` → offline rank → upload artifacts →
  **commit** `fundamentals.csv` so Streamlit Cloud can redeploy with fresher data.
- `.github/workflows/monthly-rescore.yml` — 1st of each month (or manual) scores
  whatever panel is in the repo (no Yahoo fetch).

### Daily pipeline (latest rankings)

1. Keep a ticker list in the repo as **`stocks.csv`** (`ticker` or `symbol` column).
2. Enable Actions on the repo (Settings → Actions → Allow).
3. Wait for the schedule, or run manually:
   - **Actions → Daily fundamentals + rankings → Run workflow**
   - Optional inputs: `max_tickers` (e.g. `50` for a smoke test), `commit_csv`,
     `use_sector`, `sleep_s`.
4. On success:
   - Artifact `daily-fundamentals-<run_id>` contains `fundamentals.csv` +
     `artifacts/rankings_latest.csv`
   - If `commit_csv=true` (default), `fundamentals.csv` **and**
     `fundamentals_meta.json` are pushed → Streamlit Cloud rebuilds
   - The app shows a green banner: **GitHub daily pipeline** with fetch time,
     ticker count, and a link to the Actions run

**Caveats**

| Topic | Detail |
|-------|--------|
| Runtime | ~2k NSE names can take **1–4+ hours** (Yahoo + sleep). Timeout is 6h. |
| Reliability | Yahoo rate-limits / blanks are normal; some tickers stay sparse. |
| Git size | Daily commits of a multi‑MB CSV grow history; prune or LFS later if needed. |
| Cloud | Streamlit still **re-scores in the app** on load; the commit supplies fresher **inputs**, not pre-baked scores in the UI. |
| Secrets | Yahoo needs no key. **Supabase log:** set GitHub Actions secrets `SUPABASE_URL` + `SUPABASE_KEY` (service_role) and run `sql/pipeline_runs_supabase.sql`. |

Local full refresh (same as CI):

```bash
pip install yfinance
python -m src.fetch_fundamentals --in stocks.csv --out fundamentals.csv --sleep 0.4
python scripts/rescore.py --in fundamentals.csv --out-dir artifacts --use-sector
```

Partial / smoke:

```bash
python -m src.fetch_fundamentals --in stocks.csv --out fundamentals.csv --max-tickers 50
```

### Mobile data file

`scripts/rescore.py` also writes `artifacts/mobile/`:

- `universe.json.gz` — every stock's scores, flags, metrics and percentiles, plus
  the labels and weight presets needed to show and re-weight them
- `universe_manifest.json` — timestamp, size and SHA-256, for a cheap update check

Full daily runs on the default branch publish both to a rolling GitHub release
named `mobile-data`, so the URLs never change:

```
https://github.com/<owner>/<repo>/releases/download/mobile-data/universe_manifest.json
https://github.com/<owner>/<repo>/releases/download/mobile-data/universe.json.gz
```

Clients should fetch the manifest first, download the data only when `sha256`
changed, and check the hash afterwards. If it doesn't match, the two files were
being replaced at that moment: keep the old copy and retry later. Publishing is
skipped when fewer than 80% of stocks could be rated. The format and the
re-weighting formula are documented in `src/mobile_export.py`.

### Log pipeline runs to Supabase

1. In Supabase SQL editor, run `sql/pipeline_runs_supabase.sql`.
2. GitHub → **Settings → Secrets and variables → Actions** → add:
   - `SUPABASE_URL` = `https://xxxx.supabase.co`
   - `SUPABASE_KEY` = service_role key (same as Streamlit `[supabase].key`)
3. Each daily (or manual) workflow run inserts/upserts a row in `pipeline_runs`.
4. In the app, open **Data provenance details** to see recent runs.

```bash
# Manual log (local)
$env:SUPABASE_URL="https://xxxx.supabase.co"
$env:SUPABASE_KEY="eyJ..."
python scripts/log_pipeline_supabase.py --meta fundamentals_meta.json --summary artifacts/score_summary.json --status success
```

Local batch score only (no fetch):

```bash
python scripts/rescore.py --in demo_data.csv --out-dir artifacts
```

## Project layout

```
app.py                 # Streamlit shell
ui/tabs/               # report, ranking, watchlist, compare, sector, train
src/
  enrich.py, schema.py, governance.py, build_labels.py
  watchlist.py, watchlist_supabase.py, screens.py, peers.py
  institutional_scores.py, flag_lists.py, ...
sql/watchlist_supabase.sql   # Supabase table DDL
scripts/rescore.py     # Offline / CI batch score
.github/workflows/     # CI + daily fundamentals + monthly re-score
tests/
demo_data.csv
requirements.txt       # Pinned Cloud runtime
requirements-dev.txt   # + pytest, ruff
requirements-ml.txt    # Optional LightGBM / XGBoost
requirements-supabase.txt  # Optional durable watchlists
_archive/              # Old price-predictor stack (unused)
```

Dev tests:

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check app.py src ui scripts tests
```

Optional stronger models (local only — keep Cloud installs slim):

```bash
pip install -r requirements-ml.txt
```

## Institutional scores (Piotroski F, Altman Z, Beneish M)

Three established, *absolute* measures (unlike the relative Quality Score),
in `src/institutional_scores.py`:

**Piotroski F-Score (0–9)** — nine binary financial-health tests: positive net
income, positive operating cash flow, ROA improvement, clean accruals, lower
leverage, better current ratio, no dilution, better gross margin, better asset
turnover. 7–9 strong, 4–6 moderate, 0–3 weak. Tests with missing inputs are "not
evaluable" rather than failed: the band is based on the share of evaluable tests
passed, and needs at least five of them. Shown on the Single Stock Report
(with a test-by-test breakdown) and as an "F" column in the ranking. A light
15% blend feeds a `quality_plus` column without overwriting the base score.

**Altman Z-Score** — bankruptcy-risk formula, especially useful for small caps
and cyclicals. Traffic light: 🟢 > 3 safe · 🟡 1.8–3 grey zone · 🔴 < 1.8
distress. Shown on the Report and as a "Z" column in the ranking. Not calculated
for the financial sector (banks, lenders, insurers), where the formula doesn't
apply.

**Beneish M-Score** — earnings-manipulation model (up to 8 indices: DSRI, GMI,
AQI, SGI, DEPI, SGAI, TATA, LVGI). 🟢 M ≤ −2.22 unlikely · 🟡 grey ·
🔴 M > −1.78 likely manipulator. Needs multi-year receivables/revenue/margins;
total assets improves the accruals term. A missing index is set to its neutral
value (1, or 0 for accruals), and at least four are required. Shown on the Report and as an "M"
column in the ranking.

**Data note:** the F-Score computes ~7/9 tests from the original fetch; the
ROA/asset-turnover tests and the *entire* Z-Score need extra balance-sheet
fields (total assets/liabilities, current assets/liabilities, retained earnings,
EBIT, market cap). Re-run the fetcher to enable full F/Z scores.

## How the pieces fit

1. **Quality Score Engine** (`src/quality_score.py`) — cross-sectional
   percentile-normalizes each metric within a date (optionally sector),
   inverts valuation multiples, weights into category scores, then a 0-100
   composite.
2. **Global ML model** (`src/model.py`) — one model over the whole universe
   predicting P(outperform). Uses **time-based splits** to avoid look-ahead
   leakage. LightGBM / XGBoost / RandomForest selectable.
3. **Multi-Factor Ranking** (`src/ranking.py`) — blends Quality Score and ML
   probability, penalizes red flags, ranks the universe.
4. **Red-Flag Detection** (`src/red_flags.py`) — transparent rule layer for
   earnings-quality, financial, and governance risks.

## Auto-fetch fundamentals (yfinance)

Instead of filling the full template by hand, you can upload a CSV with just
`ticker,date` and fetch the financials automatically:

```bash
pip install yfinance
python -m src.fetch_fundamentals --in stocks.csv --out fundamentals.csv
```

Then upload `fundamentals.csv` into the app. The fetcher must run **locally**
(it needs internet to reach Yahoo Finance). For Indian stocks use the `.NS`
suffix (e.g. `RELIANCE.NS`).

**What yfinance provides:** revenue/operating-profit/EBITDA/FCF growth, margins,
ROE, ROCE, D/E, current ratio, interest coverage, cash, PE/PB/EV-EBITDA/PEG/PS,
dividend yield, and the earnings/financial red-flag raw inputs.

**What it does NOT provide (left blank):** promoter holding/pledging, insider
trades, related-party flags, auditor changes (India governance data — needs a
paid provider like Tijori/Trendlyne or manual entry), and `fwd_return` /
`bench_fwd_return` (the ML labels — these require historical data where the
3-5yr forward window has already elapsed; you cannot label current-dated rows).

## Other data sources
- India governance/forensic: screener.in exports, NSE/BSE filings, Tijori.
- Global/Denmark: Financial Modeling Prep, EOD Historical Data, SimFin, Refinitiv.

## Important modelling caveats
- **No look-ahead bias**: features must reflect only data publicly available
  at `date` (account for reporting lags).
- **Survivorship bias**: include delisted/bankrupt names in training history.
- **3-5yr labels** mean recent rows can't be labelled yet — they're for
  inference only.
- Retrain periodically as new history accrues — that's the "learns on its own"
  loop (schedule the Train step).
