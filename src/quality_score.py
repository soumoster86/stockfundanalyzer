"""
Quality Score Engine
---------------------
Normalizes each fundamental metric cross-sectionally (within a date/sector group),
applies weights, and aggregates into category sub-scores and a composite 0-100 score.

Expected input: a pandas DataFrame where each row is (ticker, date) and columns are
the raw metrics listed in METRIC_CONFIG.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Metric configuration
#   direction = +1  -> higher is better
#   direction = -1  -> lower is better (valuation multiples)
#   weight    = within-category weight (each category sums to 1.0)
#   negative_is_worst = a negative value means losses / negative equity, not
#                       "cheap" or "low leverage" -> rank it at the bottom
#   missing_if_loss   = blank for loss-makers (Yahoo omits P/E when EPS < 0)
#                       -> rank at the bottom instead of skipping the metric
#   blank_means_zero  = the source omits the field when the company pays nothing
#                       -> rank as 0. Any other blank is unknown and is skipped.
# ---------------------------------------------------------------------------
METRIC_CONFIG = {
    "Financial Performance": {
        "weight": 0.25,
        "metrics": {
            "revenue_growth":       {"direction": +1, "weight": 0.25},
            "eps_growth":           {"direction": +1, "weight": 0.25},
            "operating_profit_growth": {"direction": +1, "weight": 0.20},
            "fcf_growth":           {"direction": +1, "weight": 0.15},
            "ebitda_growth":        {"direction": +1, "weight": 0.15},
        },
    },
    "Profitability": {
        "weight": 0.25,
        "metrics": {
            "roe":              {"direction": +1, "weight": 0.25},
            "roce":             {"direction": +1, "weight": 0.25},
            "net_margin":       {"direction": +1, "weight": 0.20},
            "operating_margin": {"direction": +1, "weight": 0.15},
            "gross_margin":     {"direction": +1, "weight": 0.15},
        },
    },
    "Financial Strength": {
        "weight": 0.20,
        "metrics": {
            "debt_to_equity":          {"direction": -1, "weight": 0.30, "negative_is_worst": True},
            "interest_coverage":       {"direction": +1, "weight": 0.30},
            "current_ratio":           {"direction": +1, "weight": 0.20},
            "cash_position":           {"direction": +1, "weight": 0.20},
        },
    },
    "Shareholder Metrics": {
        "weight": 0.10,
        "metrics": {
            "dividend_yield":          {"direction": +1, "weight": 0.30, "blank_means_zero": True},
            "dividend_growth":         {"direction": +1, "weight": 0.30},
            "buyback_yield":           {"direction": +1, "weight": 0.20, "blank_means_zero": True},
            "promoter_holding_change": {"direction": +1, "weight": 0.20},  # India-specific
        },
    },
    "Valuation": {
        "weight": 0.20,
        "metrics": {
            "pe":          {"direction": -1, "weight": 0.25,
                            "negative_is_worst": True, "missing_if_loss": True},
            "pb":          {"direction": -1, "weight": 0.20, "negative_is_worst": True},
            "ev_ebitda":   {"direction": -1, "weight": 0.25, "negative_is_worst": True},
            "peg":         {"direction": -1, "weight": 0.15, "negative_is_worst": True},
            "price_sales": {"direction": -1, "weight": 0.15},
        },
    },
}


def _percentile_rank(s: pd.Series) -> pd.Series:
    """Cross-sectional percentile rank in [0,1]; NaNs stay NaN."""
    return s.rank(pct=True)


def _rank_input(out: pd.DataFrame, metric: str, m_cfg: dict, group_keys: list) -> pd.Series:
    """
    Metric values to rank, with economically broken values pushed to the worst end.

    A negative P/E or D/E would otherwise invert into the *best* percentile, and a
    loss-maker's blank P/E would silently drop out of its Valuation score.
    """
    s = pd.to_numeric(out[metric], errors="coerce")
    invalid = pd.Series(False, index=out.index)
    if m_cfg.get("negative_is_worst"):
        invalid |= s < 0
    if m_cfg.get("missing_if_loss"):
        loss = pd.Series(False, index=out.index)
        for col in ("net_profit", "net_margin"):
            if col in out.columns:
                loss |= pd.to_numeric(out[col], errors="coerce") < 0
        # Only where peers have real values — otherwise (e.g. a historical year
        # with no valuation data) loss-makers would be the only rows ranked.
        peers_have_values = s.groupby(group_keys).transform("count") > 0
        invalid |= s.isna() & loss & peers_have_values
    worst = np.inf if m_cfg["direction"] < 0 else -np.inf
    if m_cfg.get("blank_means_zero") and "market_cap" in out.columns:
        # market_cap marks rows that carry market data at all; prior fiscal years
        # don't, and their blanks really are unknown.
        peers_have_values = s.groupby(group_keys).transform("count") > 0
        zero = s.isna() & out["market_cap"].notna() & peers_have_values
        if metric == "dividend_yield" and "dividend_growth" in out.columns:
            # Dividends were paid this year, so the yield is unknown rather than 0
            growth = pd.to_numeric(out["dividend_growth"], errors="coerce")
            zero &= ~(growth > -1)
        s = s.mask(zero, 0.0)
    return s.mask(invalid, worst)


# Default category weights, exposed for UI defaults
DEFAULT_CATEGORY_WEIGHTS = {cat: cfg["weight"] for cat, cfg in METRIC_CONFIG.items()}

# Style presets offered by the app and shipped in the mobile JSON
CATEGORY_PRESETS = {
    "Balanced (default)": dict(DEFAULT_CATEGORY_WEIGHTS),
    "Value tilt": {
        "Valuation": 0.40,
        "Profitability": 0.20,
        "Financial Performance": 0.15,
        "Financial Strength": 0.15,
        "Shareholder Metrics": 0.10,
    },
    "Quality tilt": {
        "Profitability": 0.40,
        "Financial Strength": 0.25,
        "Valuation": 0.15,
        "Financial Performance": 0.15,
        "Shareholder Metrics": 0.05,
    },
    "Growth tilt": {
        "Financial Performance": 0.45,
        "Profitability": 0.25,
        "Valuation": 0.15,
        "Financial Strength": 0.10,
        "Shareholder Metrics": 0.05,
    },
    "Safety tilt": {
        "Financial Strength": 0.40,
        "Profitability": 0.25,
        "Valuation": 0.15,
        "Shareholder Metrics": 0.10,
        "Financial Performance": 0.10,
    },
}

# A score needs at least this share of the metrics the universe has data for.
# Skipping blanks is fair for a few gaps, but two lucky metrics must not top the list.
MIN_METRIC_COVERAGE = 0.5


def category_score_col(category: str) -> str:
    """Column holding a category's 0-100 score."""
    return f"{category.replace(' ', '_').lower()}_score"


def build_config(category_weights=None, base_config=METRIC_CONFIG):
    """
    Return a deep copy of the metric config with category weights overridden.
    `category_weights` is a dict like {"Profitability": 0.30, "Valuation": 0.10, ...}.
    Per-metric weights within each category are preserved. Missing categories
    keep their default weight. Weights need not sum to 1 — the scorer
    renormalizes by total category weight.
    """
    import copy
    cfg = copy.deepcopy(base_config)
    if category_weights:
        for cat, w in category_weights.items():
            if cat in cfg:
                cfg[cat]["weight"] = float(w)
    return cfg



def _weighted_mean(values: pd.DataFrame, weights: dict) -> pd.Series:
    """Row-wise weighted mean over the non-missing columns; NaN if none count."""
    w = pd.Series(weights, dtype=float)
    total = values.notna().mul(w).sum(axis=1)
    return values.mul(w).sum(axis=1) / total.where(total > 0)


def compute_quality_score(
    df: pd.DataFrame,
    group_cols=("date",),          # add 'sector' to rank within sector+date
    config=METRIC_CONFIG,
    min_group_size=5,              # below this, fall back to date-only ranking
) -> pd.DataFrame:
    """
    Returns df with added columns:
      _pct_<metric>     (0-1)    direction-adjusted percentile for each metric
      <category>_score  (0-100)  for each category
      quality_score     (0-100)  composite
      quality_coverage  (0-1)    share of the usable metrics this row had

    A missing metric is skipped and the remaining weights are renormalized for
    that row, so gaps in the data are neither rewarded nor punished. Rows below
    MIN_METRIC_COVERAGE get no quality_score (NaN).

    Normalization is done per group (e.g. per date, or per date+sector) so
    scores are relative to peers at the same point in time. If a (date, sector)
    group has fewer than `min_group_size` members, ranking within it is
    statistically meaningless, so those rows fall back to date-only ranking.
    """
    out = df.copy()
    group_cols = list(group_cols)

    # Decide effective grouping: if sector grouping requested but groups are
    # too small, fall back to ranking by date only for the whole frame.
    effective_groups = group_cols
    used_sector = "sector" in group_cols and "sector" in out.columns
    if "sector" in group_cols and "sector" not in out.columns:
        # requested but unavailable -> drop it
        effective_groups = [c for c in group_cols if c != "sector"]
        used_sector = False
    elif used_sector:
        sizes = out.groupby(group_cols)["sector"].transform("size")
        if (sizes < min_group_size).any():
            # mixed case: rank small-sector rows by date-only, others by sector
            def _mkkey(row):
                return "|".join(str(v) for v in row)
            out["_grp_key"] = out[group_cols].apply(_mkkey, axis=1)
            date_only = [c for c in group_cols if c != "sector"]
            small_mask = sizes < min_group_size
            out.loc[small_mask, "_grp_key"] = (
                out.loc[small_mask, date_only].apply(_mkkey, axis=1)
                + "|__ALL_SECTORS__"
            )
            effective_groups = ["_grp_key"]

    category_scores = {}
    pct_cols = []
    for cat, cat_cfg in config.items():
        weights = {}
        for metric, m_cfg in cat_cfg["metrics"].items():
            if metric not in out.columns:
                continue
            direction = m_cfg["direction"]
            # percentile rank within the group; invert if lower-is-better
            group_keys = [out[c] for c in effective_groups]
            values = _rank_input(out, metric, m_cfg, group_keys)
            ranked = values.groupby(group_keys).transform(_percentile_rank)
            if direction < 0:
                ranked = 1.0 - ranked
            # retain the raw percentile for explainability
            out[f"_pct_{metric}"] = ranked
            weights[f"_pct_{metric}"] = m_cfg["weight"]

        if weights:
            cat_score = _weighted_mean(out[list(weights)], weights) * 100.0
            out[category_score_col(cat)] = cat_score
            category_scores[cat] = cat_score
            pct_cols.extend(weights)

    # Composite using category weights
    if category_scores:
        out["quality_score"] = _weighted_mean(
            pd.DataFrame(category_scores),
            {cat: config[cat]["weight"] for cat in category_scores},
        )
        ranked_metrics = out[pct_cols].notna()
        usable = int(ranked_metrics.any().sum())
        out["quality_coverage"] = ranked_metrics.sum(axis=1) / usable if usable else 0.0
        out["quality_score"] = out["quality_score"].where(
            out["quality_coverage"] >= MIN_METRIC_COVERAGE
        )
    else:
        out["quality_score"] = np.nan
        out["quality_coverage"] = 0.0

    # record how each row was ranked (for transparency)
    out["scored_vs"] = "sector peers" if used_sector else "all stocks (by date)"

    # cleanup temp cols (keep _pct_ for explainability)
    out = out.drop(columns=["_grp_key"], errors="ignore")
    return out


def score_label(score: float) -> str:
    if pd.isna(score):
        return "N/A"
    if score >= 80:
        return "Excellent"
    if score >= 65:
        return "Strong"
    if score >= 50:
        return "Average"
    if score >= 35:
        return "Weak"
    return "Poor"


# Human-readable metric names for explanations
METRIC_LABELS = {
    "revenue_growth": "Revenue Growth", "eps_growth": "EPS Growth",
    "operating_profit_growth": "Operating Profit Growth", "fcf_growth": "Free Cash Flow Growth",
    "ebitda_growth": "EBITDA Growth", "roe": "ROE", "roce": "ROCE",
    "net_margin": "Net Margin", "operating_margin": "Operating Margin",
    "gross_margin": "Gross Margin", "debt_to_equity": "Debt-to-Equity",
    "interest_coverage": "Interest Coverage", "current_ratio": "Current Ratio",
    "cash_position": "Cash Position", "dividend_yield": "Dividend Yield",
    "dividend_growth": "Dividend Growth", "buyback_yield": "Buyback Yield",
    "promoter_holding_change": "Promoter Holding Change", "pe": "P/E",
    "pb": "P/B", "ev_ebitda": "EV/EBITDA", "peg": "PEG", "price_sales": "Price/Sales",
}


# Plain-English explanations for hover tooltips (what the metric means + how to read it)
METRIC_TOOLTIPS = {
    "revenue_growth": "Year-over-year change in total sales. Higher = the business is expanding.",
    "eps_growth": "Year-over-year change in earnings per share. Higher = profit per share is rising.",
    "operating_profit_growth": "Growth in profit from core operations (before interest & tax). Higher is better.",
    "fcf_growth": "Growth in free cash flow — cash left after capital spending. Higher = more real cash generated.",
    "ebitda_growth": "Growth in earnings before interest, tax, depreciation & amortisation. A rough cash-earnings proxy.",
    "roe": "Return on Equity: profit as a % of shareholders' money. Higher = more efficient use of equity.",
    "roce": "Return on Capital Employed: profit as a % of all capital used. Higher = efficient use of total capital.",
    "net_margin": "Net profit as a % of revenue — how much of each sales rupee becomes bottom-line profit.",
    "operating_margin": "Operating profit as a % of revenue — profitability of core operations.",
    "gross_margin": "Revenue minus cost of goods, as a % of revenue — pricing power and production efficiency.",
    "debt_to_equity": "Total debt relative to equity. Lower = less leverage and less financial risk. (Lower scores higher.)",
    "interest_coverage": "How many times operating profit covers interest payments. Higher = safer debt servicing.",
    "current_ratio": "Current assets ÷ current liabilities. Above 1 means short-term bills are covered.",
    "cash_position": "Cash & equivalents on hand. More cash = more cushion and flexibility.",
    "dividend_yield": "Annual dividend as a % of share price — income return to shareholders.",
    "dividend_growth": "Year-over-year growth in dividends paid. Higher = rising shareholder payouts.",
    "buyback_yield": "Value of share buybacks as a % of market cap — another way cash is returned to owners.",
    "promoter_holding_change": "Change in promoter (founder/insider) ownership. Rising stake is usually a positive signal. (India)",
    "pe": "Price ÷ earnings per share — how much you pay per rupee of profit. Lower = cheaper. (Lower scores higher.)",
    "pb": "Price ÷ book value per share. Lower = cheaper relative to net assets. (Lower scores higher.)",
    "ev_ebitda": "Enterprise value ÷ EBITDA — valuation including debt. Lower = cheaper. (Lower scores higher.)",
    "peg": "P/E divided by growth rate. Below ~1 suggests growth is cheaply priced. (Lower scores higher.)",
    "price_sales": "Price ÷ sales per share. Lower = cheaper relative to revenue. (Lower scores higher.)",
}

CATEGORY_TOOLTIPS = {
    "Financial Performance": "Growth metrics — is the business getting bigger? (revenue, EPS, operating profit, FCF, EBITDA growth)",
    "Profitability": "How efficiently the company turns activity into profit (ROE, ROCE, and three margins).",
    "Financial Strength": "Balance-sheet resilience — leverage, ability to service debt, liquidity, and cash.",
    "Shareholder Metrics": "How the company rewards owners — dividends, buybacks, and promoter ownership.",
    "Valuation": "How expensive the stock is versus fundamentals (P/E, P/B, EV/EBITDA, PEG, P/S). Cheaper scores higher.",
}

CONCEPT_TOOLTIPS = {
    "quality_score": "Composite 0–100 score blending all five categories, ranked vs peers. Higher = stronger fundamentals relative to the group.",
    "composite_score": "Ranking score = quality score minus a penalty for each red flag. This is what orders the leaderboard.",
    "red_flags": "Rule-based forensic warnings (earnings-quality, financial, governance). More flags = more caution warranted.",
    "data_completeness": "How many core metrics were actually available for this stock. Low completeness = treat the score with less confidence.",
    "data_warning": "Figures that look distorted or implausible (e.g. negative equity, extreme P/E, merger-driven jumps) — verify against filings.",
    "outperform_proba": "Model's estimated probability the stock beats its benchmark. Only meaningful once trained on realized forward returns.",
    "scored_vs": "Whether this stock was ranked against its sector peers or the whole universe.",
}


def explain_score(row, config=METRIC_CONFIG, top_n=5):
    """
    Explain why a scored row got its quality_score.

    Returns a dict with:
      drivers   : list of (metric_label, percentile_0_100, weighted_contribution, raw_value)
                  sorted best-first  -> what pushed the score UP
      drags     : same, sorted worst-first -> what pulled it DOWN
      categories: {category_name: category_score}

    `row` must come from a DataFrame processed by compute_quality_score
    (it needs the _pct_<metric> columns).
    """
    contributions = []
    for cat, cat_cfg in config.items():
        cat_w = cat_cfg["weight"]
        for metric, m_cfg in cat_cfg["metrics"].items():
            pct_col = f"_pct_{metric}"
            if pct_col not in row or pd.isna(row[pct_col]):
                continue
            pct = float(row[pct_col])                 # 0-1, direction-adjusted
            # contribution to composite = metric weight within cat * cat weight * pct
            contrib = m_cfg["weight"] * cat_w * pct
            raw = row[metric] if metric in row and pd.notna(row.get(metric)) else None
            contributions.append({
                "metric": METRIC_LABELS.get(metric, metric),
                "category": cat,
                "percentile": round(pct * 100, 1),
                "contribution": round(contrib * 100, 2),
                "raw_value": raw,
            })

    if not contributions:
        return {"drivers": [], "drags": [], "categories": {}}

    # Drivers = highest percentile (best vs peers); drags = lowest percentile
    by_pct = sorted(contributions, key=lambda d: d["percentile"], reverse=True)
    drivers = by_pct[:top_n]
    drags = [d for d in reversed(by_pct)][:top_n]

    categories = {}
    for cat in config:
        col = f"{cat.replace(' ', '_').lower()}_score"
        if col in row and pd.notna(row[col]):
            categories[cat] = round(float(row[col]), 1)

    return {"drivers": drivers, "drags": drags, "categories": categories}


def explanation_sentence(explain_result, ticker="This stock"):
    """Turn an explain_score result into a one-paragraph plain-English summary."""
    if not explain_result["drivers"]:
        return f"{ticker} has insufficient data to explain its score."
    top = explain_result["drivers"][:3]
    bot = explain_result["drags"][:3]
    strong = ", ".join(f"{d['metric']} ({d['percentile']:.0f}th pct)" for d in top)
    weak = ", ".join(f"{d['metric']} ({d['percentile']:.0f}th pct)" for d in bot)
    return (f"{ticker} scores strongest on {strong}. "
            f"Its weakest areas versus peers are {weak}.")


def config_default():
    return METRIC_CONFIG


def config_categories(config):
    return list(config.keys())


def quality_history(df, group_cols=("date",), config=METRIC_CONFIG,
                    min_group_size=5, min_fields=12):
    """
    Score EACH fiscal-year cross-section separately, so every (ticker, date) row
    gets a quality_score computed against its same-year peers. This is the basis
    for per-stock quality trends over time.

    Returns the full panel (all years) with quality_score + category scores per
    row. Each distinct date is scored as its own cross-section; rows below
    `min_fields` completeness are excluded from scoring so a sparse stub year
    doesn't produce a misleading point.

    Note: requires a `data_fields_present` column (from data_completeness). If
    absent, all rows are scored.
    """
    panel = df.copy()
    if "data_fields_present" in panel.columns:
        scorable = panel[panel["data_fields_present"] >= min_fields].copy()
    else:
        scorable = panel.copy()

    if scorable.empty or "date" not in scorable.columns:
        panel["quality_score"] = np.nan
        return panel

    scored_parts = []
    for dt, grp in scorable.groupby("date"):
        g = grp.copy()
        g["_snap"] = "y"
        gc = ["_snap", "sector"] if ("sector" in group_cols and "sector" in g.columns) else ["_snap"]
        g = compute_quality_score(g, group_cols=tuple(gc), config=config,
                                  min_group_size=min_group_size)
        g = g.drop(columns=["_snap"], errors="ignore")
        scored_parts.append(g)
    scored = pd.concat(scored_parts, ignore_index=True)
    return scored


def ticker_trend(scored_panel, ticker, ticker_col="ticker", date_col="date",
                 min_peer_ratio=0.5):
    """
    Given a panel scored by quality_history, describe one ticker's quality
    trajectory:
      points    : list of {date, quality_score} sorted by date
      delta     : latest minus earliest quality_score (None if <2 pts)
      direction : 'improving' | 'declining' | 'stable' | 'insufficient data'
      category_deltas : per-category score change latest vs earliest
      caveat    : note when peer-group sizes differ a lot between the two years

    `min_peer_ratio`: if the smaller year's peer count is below this fraction of
    the larger year's, the two scores aren't cleanly comparable, so flag it.
    """
    rows = scored_panel[scored_panel[ticker_col] == ticker].sort_values(date_col)
    rows = rows[rows["quality_score"].notna()]
    pts = [{"date": pd.to_datetime(r[date_col]), "quality_score": float(r["quality_score"])}
           for _, r in rows.iterrows()]
    if len(pts) < 2:
        return {"points": pts, "delta": None, "direction": "insufficient data",
                "category_deltas": {}, "caveat": None}

    year_sizes = scored_panel[scored_panel["quality_score"].notna()].groupby(date_col).size()
    caveat = None
    try:
        s_first = year_sizes.get(rows.iloc[0][date_col])
        s_last = year_sizes.get(rows.iloc[-1][date_col])
        if s_first and s_last:
            lo, hi = min(s_first, s_last), max(s_first, s_last)
            if hi > 0 and (lo / hi) < min_peer_ratio:
                caveat = (f"Peer group differs in size between years "
                          f"({int(s_first)} vs {int(s_last)} stocks scored) — "
                          f"the trend is less reliable.")
    except Exception:
        pass

    delta = pts[-1]["quality_score"] - pts[0]["quality_score"]
    if delta >= 3:
        direction = "improving"
    elif delta <= -3:
        direction = "declining"
    else:
        direction = "stable"
    cat_deltas = {}
    first, last = rows.iloc[0], rows.iloc[-1]
    for cat in config_categories(config_default()):
        col = f"{cat.replace(' ', '_').lower()}_score"
        if col in rows.columns and pd.notna(first.get(col)) and pd.notna(last.get(col)):
            cat_deltas[cat] = round(float(last[col]) - float(first[col]), 1)
    return {"points": pts, "delta": round(delta, 1), "direction": direction,
            "category_deltas": cat_deltas, "caveat": caveat}
