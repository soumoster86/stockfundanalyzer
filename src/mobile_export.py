"""
Mobile universe export
----------------------
Packs the ranked universe into one compact JSON file a phone app can download
once a day and use offline, plus a tiny manifest to check for updates.

  universe.json.gz        everything: labels, presets, one record per stock
  universe_manifest.json  version, timestamp, sha256 and size of the file above

The app can re-weight scores without this code, because the quality score is a
weighted mean of the category scores, skipping categories that are null:

    quality   = sum(weight[c] * categories[c]) / sum(weight[c])
    composite = quality - flag_penalty * number of red_flags

A stock with `quality: null` is unrated and its categories are null too.
Bump SCHEMA_VERSION whenever a field is renamed, removed or changes meaning.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data_quality import WARNING_TEXT
from src.institutional_scores import (
    M_BAND_TEXT,
    PIOTROSKI_LABELS,
    PIOTROSKI_TESTS,
    Z_BAND_TEXT,
    f_score_band,
)
from src.quality_score import (
    CATEGORY_PRESETS,
    CATEGORY_TOOLTIPS,
    METRIC_CONFIG,
    METRIC_LABELS,
    METRIC_TOOLTIPS,
    category_score_col,
)
from src.red_flags import REASON_TEXT
from src.schema import GROWTH_DECIMAL_COLS, PERCENT_POINT_COLS

SCHEMA_VERSION = 1
DATA_NAME = "universe.json.gz"
MANIFEST_NAME = "universe_manifest.json"

# Absolute amounts, in the currency Yahoo reports for the listing
AMOUNT_COLS = ("market_cap", "revenue", "net_profit")


def _num(value, digits: int):
    """Rounded float, or None for missing / infinite values."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def _int(value):
    v = _num(value, 0)
    return None if v is None else int(v)


def _text(value):
    return value if isinstance(value, str) and value else None


def _unit(metric: str) -> str:
    if metric in GROWTH_DECIMAL_COLS:
        return "fraction"  # 0.12 = 12%
    if metric in PERCENT_POINT_COLS:
        return "percent"  # 12 = 12%
    if metric == "cash_position":
        return "amount"
    return "ratio"


def _definitions(flag_penalty: float) -> dict:
    """Labels, weights and texts, so the app never hard-codes scoring rules."""
    return {
        "flag_penalty": flag_penalty,
        "categories": [
            {"id": category_score_col(cat).removesuffix("_score"), "label": cat,
             "help": CATEGORY_TOOLTIPS.get(cat)}
            for cat in METRIC_CONFIG
        ],
        "presets": [
            {"label": name,
             "weights": {category_score_col(c).removesuffix("_score"): w
                         for c, w in weights.items()}}
            for name, weights in CATEGORY_PRESETS.items()
        ],
        "metrics": {
            metric: {
                "label": METRIC_LABELS.get(metric, metric),
                "help": METRIC_TOOLTIPS.get(metric),
                "category": category_score_col(cat).removesuffix("_score"),
                "unit": _unit(metric),
                "higher_is_better": m_cfg["direction"] > 0,
            }
            for cat, cfg in METRIC_CONFIG.items()
            for metric, m_cfg in cfg["metrics"].items()
        },
        "red_flags": REASON_TEXT,
        "data_warnings": WARNING_TEXT,
        "f_tests": PIOTROSKI_LABELS,
        "z_bands": Z_BAND_TEXT,
        "m_bands": M_BAND_TEXT,
    }


def _stock(row: dict) -> dict:
    quality = _num(row.get("quality_score"), 2)
    rated = quality is not None
    metrics = [m for cfg in METRIC_CONFIG.values() for m in cfg["metrics"]]
    tests = {t: _int(row.get(t)) for t in PIOTROSKI_TESTS}
    date = row.get("date")
    return {
        "ticker": str(row["ticker"]),
        "sector": _text(row.get("sector")),
        "fiscal_date": pd.Timestamp(date).strftime("%Y-%m-%d") if pd.notna(date) else None,
        "rank": _int(row.get("rank")) if rated else None,
        "quality": quality,
        "composite": _num(row.get("composite_score"), 2),
        "categories": {
            category_score_col(cat).removesuffix("_score"):
                _num(row.get(category_score_col(cat)), 2) if rated else None
            for cat in METRIC_CONFIG
        },
        "red_flags": list(row.get("red_flags") or []),
        "data_warnings": list(row.get("data_warnings") or []),
        "completeness": _num(row.get("data_completeness"), 2),
        "f": {
            "score": _int(row.get("f_score")),
            "tests_used": _int(row.get("f_tests_used")) or 0,
            "band": f_score_band(row.get("f_score"), row.get("f_tests_used", 0)),
            "passed": [t for t, v in tests.items() if v == 1],
            "failed": [t for t, v in tests.items() if v == 0],
        },
        "z": {"score": _num(row.get("z_score"), 2), "band": row.get("z_band") or "N/A",
              "note": _text(row.get("z_note"))},
        "m": {"score": _num(row.get("m_score"), 2), "band": row.get("m_band") or "N/A",
              "indices_used": _int(row.get("m_indices_used")) or 0},
        "market_cap_bucket": _text(row.get("mcap_bucket")),
        "amounts": {c: _int(row.get(c)) for c in AMOUNT_COLS},
        "metrics": {m: _num(row.get(m), 4) for m in metrics},
        # 0-100 versus peers, already flipped so that higher is always better
        "percentiles": {
            m: None if (p := _num(row.get(f"_pct_{m}"), 6)) is None else round(p * 100)
            for m in metrics
        },
    }


def build_universe(
    ranked: pd.DataFrame,
    *,
    use_sector: bool,
    flag_penalty: float = 5.0,
    generated_at: datetime | None = None,
) -> dict:
    """JSON-ready payload from a frame produced by enrich() + rank_universe()."""
    when = generated_at or datetime.now(timezone.utc)
    stocks = [_stock(r) for r in ranked.to_dict(orient="records")]
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ranked_within": "sector" if use_sector else "universe",
        "n_stocks": len(stocks),
        "n_rated": sum(s["quality"] is not None for s in stocks),
        "definitions": _definitions(flag_penalty),
        "stocks": stocks,
    }


def write_universe(payload: dict, out_dir: str | Path) -> tuple[Path, Path]:
    """Write the gzipped payload and its manifest; returns both paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    packed = gzip.compress(body, mtime=0)
    data_path, manifest_path = out / DATA_NAME, out / MANIFEST_NAME
    data_path.write_bytes(packed)
    manifest = {
        **{k: payload[k] for k in ("schema_version", "generated_at", "n_stocks", "n_rated")},
        "file": DATA_NAME,
        "size_bytes": len(packed),
        "sha256": hashlib.sha256(packed).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return data_path, manifest_path
