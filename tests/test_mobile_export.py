"""Mobile JSON: valid, complete, and re-weightable without the Python code."""
import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.enrich import enrich
from src.mobile_export import build_universe, write_universe
from src.quality_score import CATEGORY_PRESETS, build_config
from src.ranking import rank_universe


@pytest.fixture
def panel(multi_date_panel):
    df = multi_date_panel.drop(columns=["quality_score"])
    df["pe"] = df["pe"].astype(float)
    df.loc[df["ticker"] == "T02", "pe"] = np.inf
    blank = df[df["ticker"] == "T00"].copy()
    blank["ticker"] = "EMPTY"
    blank[[c for c in blank.columns if c not in ("ticker", "date", "sector")]] = np.nan
    return pd.concat([df, blank], ignore_index=True)


def _rank(panel, weights=None):
    return rank_universe(enrich(panel, config=build_config(weights)), w_quality=1, w_ml=0)


def test_written_files_match_manifest_and_are_strict_json(panel, tmp_path):
    payload = build_universe(_rank(panel), use_sector=False)
    data_path, manifest_path = write_universe(payload, tmp_path / "mobile")
    packed = data_path.read_bytes()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["sha256"] == hashlib.sha256(packed).hexdigest()
    assert manifest["size_bytes"] == len(packed)

    def reject(token):
        raise AssertionError(f"non-standard JSON number {token}")

    loaded = json.loads(gzip.decompress(packed), parse_constant=reject)
    assert loaded == payload
    assert (loaded["n_stocks"], loaded["n_rated"]) == (11, 10)


def test_unrated_stock_is_null_not_zero(panel):
    stocks = {s["ticker"]: s for s in build_universe(_rank(panel), use_sector=False)["stocks"]}
    empty = stocks["EMPTY"]
    assert empty["quality"] is None and empty["rank"] is None and empty["composite"] is None
    assert set(empty["categories"].values()) == {None}
    assert empty["f"]["score"] is None and empty["f"]["band"] == "N/A"
    assert stocks["T02"]["metrics"]["pe"] is None  # infinity is not valid JSON


@pytest.mark.parametrize("preset", list(CATEGORY_PRESETS))
def test_app_can_reweight_with_the_documented_formula(panel, preset):
    payload = build_universe(_rank(panel), use_sector=False)
    defs = payload["definitions"]
    weights = next(p["weights"] for p in defs["presets"] if p["label"] == preset)
    expected = _rank(panel, CATEGORY_PRESETS[preset]).set_index("ticker")
    for s in payload["stocks"]:
        cats = {c: v for c, v in s["categories"].items() if v is not None}
        want = expected.loc[s["ticker"]]
        if not cats:
            assert pd.isna(want["quality_score"])
            continue
        quality = sum(weights[c] * v for c, v in cats.items()) / sum(weights[c] for c in cats)
        assert quality == pytest.approx(want["quality_score"], abs=0.02)
        composite = quality - defs["flag_penalty"] * len(s["red_flags"])
        assert composite == pytest.approx(want["composite_score"], abs=0.02)


def test_every_code_in_the_data_has_a_label(panel):
    payload = build_universe(_rank(panel), use_sector=False)
    defs = payload["definitions"]
    categories = {c["id"] for c in defs["categories"]}
    assert all(set(p["weights"]) == categories for p in defs["presets"])
    assert all(m["category"] in categories for m in defs["metrics"].values())
    for s in payload["stocks"]:
        assert set(s["categories"]) == categories
        assert set(s["metrics"]) == set(s["percentiles"]) == set(defs["metrics"])
        assert set(s["red_flags"]) <= set(defs["red_flags"])
        assert set(s["data_warnings"]) <= set(defs["data_warnings"])
        assert set(s["f"]["passed"] + s["f"]["failed"]) <= set(defs["f_tests"])
        assert s["z"]["band"] in defs["z_bands"] and s["m"]["band"] in defs["m_bands"]
