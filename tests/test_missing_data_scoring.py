"""Missing inputs must read as 'unknown', never as a bad or a good result."""
import numpy as np
import pandas as pd
import pytest

from src.alerts import evaluate_ticker_alerts
from src.enrich import enrich
from src.institutional_scores import (
    BENEISH_COEF,
    PIOTROSKI_TESTS,
    blend_with_quality,
    compute_altman_z,
    compute_beneish,
    compute_piotroski,
    f_score_band,
    f_score_text,
)
from src.quality_score import compute_quality_score

NAN = float("nan")


def _two_years(**changes):
    base = {
        "net_profit": [100.0, 120.0], "operating_cash_flow": [110.0, 150.0],
        "total_assets": [1000.0, 1000.0], "total_debt": [200.0, 150.0],
        "current_ratio": [1.5, 1.8], "shares_outstanding": [50.0, 50.0],
        "gross_margin": [30.0, 33.0], "revenue": [800.0, 900.0],
        "receivables": [80.0, 90.0], "current_assets": [400.0, 400.0],
    }
    base.update(changes)
    return pd.DataFrame({
        "ticker": ["A", "A"], "date": pd.to_datetime(["2024-03-31", "2025-03-31"]), **base,
    })


# ---- Piotroski ----
def test_piotroski_complete_row_uses_all_nine_tests():
    last = compute_piotroski(_two_years()).iloc[-1]
    assert (last["f_score"], last["f_tests_used"]) == (9, 9)


def test_piotroski_missing_input_is_not_a_failed_test():
    last = compute_piotroski(_two_years(gross_margin=[NAN, 33.0])).iloc[-1]
    assert pd.isna(last["pf_higher_gross_margin"])
    assert (last["f_score"], last["f_tests_used"]) == (8, 8)


def test_piotroski_first_year_has_no_year_over_year_tests():
    first = compute_piotroski(_two_years()).iloc[0]
    assert first["f_tests_used"] == 3
    assert first["f_score"] == 3


def test_piotroski_without_data_has_no_score():
    blank = {c: [NAN, NAN] for c in _two_years().columns if c not in ("ticker", "date")}
    last = compute_piotroski(_two_years(**blank)).iloc[-1]
    assert pd.isna(last["f_score"]) and last["f_tests_used"] == 0
    assert last[PIOTROSKI_TESTS].isna().all()


def test_f_band_uses_share_of_evaluable_tests():
    assert f_score_band(5, 5) == "Strong"
    assert f_score_band(5, 9) == "Moderate"
    assert f_score_band(3, 9) == "Weak"
    assert f_score_band(4, 4) == "N/A"  # too few tests to judge
    assert (f_score_text(7, 9), f_score_text(5, 8), f_score_text(NAN, 0)) == ("7", "5/8", "–")


def test_f_alert_and_blend_account_for_tests_used():
    row = pd.Series({"ticker": "A", "f_score": 3, "f_tests_used": 5})
    assert not evaluate_ticker_alerts(row)  # 3 of 5 passed is not weak
    row["f_tests_used"] = 9
    assert [a["code"] for a in evaluate_ticker_alerts(row)] == ["low_f_score"]

    out = blend_with_quality(pd.DataFrame({
        "quality_score": [50.0, 50.0], "f_score": [6.0, 2.0], "f_tests_used": [6, 2],
    }))
    assert out["quality_plus"].tolist() == [pytest.approx(57.5), 50.0]


# ---- Beneish ----
def test_beneish_missing_index_equals_no_change():
    # Receivables/sales identical both years, so DSRI is exactly 1 when known
    known = compute_beneish(_two_years()).iloc[-1]
    missing = compute_beneish(_two_years(receivables=[NAN, NAN])).iloc[-1]
    assert known["m_dsri"] == pytest.approx(1.0)
    assert pd.isna(missing["m_dsri"])
    assert missing["m_score"] == pytest.approx(known["m_score"])


def test_beneish_all_neutral_company():
    flat = {c: [100.0, 100.0] for c in ("revenue", "receivables", "gross_margin",
                                        "total_debt", "net_profit", "operating_cash_flow")}
    m = compute_beneish(_two_years(**flat)).iloc[-1]["m_score"]
    expected = sum(v for k, v in BENEISH_COEF.items() if k != "tata")
    assert m == pytest.approx(expected)


# ---- Altman ----
def test_altman_skips_financials_and_explains_why():
    row = {
        "total_assets": 1000.0, "total_liabilities": 900.0, "current_assets": 50.0,
        "current_liabilities": 400.0, "retained_earnings": -50.0, "ebit": 10.0,
        "revenue": 200.0, "market_cap": 100.0,
    }
    out = compute_altman_z(pd.DataFrame([
        {**row, "sector": "Financial Services"},
        {**row, "sector": "Industrials"},
        {**row, "sector": np.nan},
        {**row, "sector": "Industrials", "ebit": NAN},
    ]))
    assert out["z_band"].tolist() == ["N/A", "Red", "Red", "N/A"]
    assert "banks" in out["z_note"][0]
    assert out["z_note"][1] == out["z_note"][2] == ""
    assert "missing" in out["z_note"][3]


# ---- Quality ----
def _universe(n=10, **changes):
    vals = np.arange(1.0, n + 1)
    df = pd.DataFrame({
        "ticker": [f"T{i}" for i in range(n)], "_snapshot": "latest",
        "revenue_growth": vals, "eps_growth": vals, "roe": vals, "roce": vals,
        "net_margin": vals, "current_ratio": vals,
    })
    for col, v in changes.items():
        df[col] = v
    return df


def _score(df):
    return compute_quality_score(df, group_cols=("_snapshot",)).set_index("ticker")


def test_missing_metric_does_not_lower_the_score():
    df = _universe()
    full = _score(df).loc["T9"]
    df.loc[df["ticker"] == "T9", "roce"] = NAN
    gap = _score(df).loc["T9"]
    assert full["quality_score"] == gap["quality_score"] == pytest.approx(100.0)


def test_metric_nobody_has_does_not_cap_the_score():
    s = _score(_universe(promoter_holding_change=NAN, dividend_growth=np.arange(1.0, 11)))
    assert s.loc["T9", "shareholder_metrics_score"] == pytest.approx(100.0)
    assert s.loc["T9", "quality_coverage"] == pytest.approx(1.0)


def test_thin_rows_are_unrated_rather_than_zero_or_top():
    df = _universe()
    df.loc[df["ticker"] == "T9", ["revenue_growth", "eps_growth", "roe", "roce"]] = NAN
    df.loc[df["ticker"] == "T0", df.columns[2:]] = NAN
    s = _score(df)
    assert s.loc[["T9", "T0"], "quality_score"].isna().all()
    assert s["quality_score"].notna().sum() == 8


def test_blank_yield_is_zero_only_for_non_payers_with_market_data():
    df = _universe(
        market_cap=[1.0] * 9 + [NAN],
        dividend_yield=[NAN, NAN, 1, 2, 3, 4, 5, 6, 7, NAN],
        dividend_growth=[NAN, 0.1, 0, 0, 0, 0, 0, 0, 0, NAN],
    )
    pct = _score(df)["_pct_dividend_yield"]
    assert pct["T0"] == pct.min()  # pays nothing
    assert pd.isna(pct["T1"])      # paid a dividend, yield unknown
    assert pd.isna(pct["T9"])      # no market data for this row


def test_enrich_leaves_blank_ticker_unrated(sample_panel):
    blank = sample_panel.tail(1).copy()
    blank["ticker"] = "EMPTY"
    metric_cols = [c for c in blank.columns if c not in ("ticker", "date", "sector")]
    blank[metric_cols] = np.nan
    out = enrich(pd.concat([sample_panel, blank], ignore_index=True)).set_index("ticker")
    assert pd.isna(out.loc["EMPTY", "quality_score"])
    assert pd.isna(out.loc["EMPTY", "f_score"])
    assert out.drop("EMPTY")["quality_score"].notna().all()
