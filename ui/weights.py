"""Sidebar scoring-weight sliders: keep them in step with the chosen preset."""

from __future__ import annotations

from collections.abc import MutableMapping

from src.quality_score import CATEGORY_PRESETS, DEFAULT_CATEGORY_WEIGHTS


def slider_key(category: str) -> str:
    return f"w_{category}"


def seed_weight_sliders(session_state: MutableMapping, preset: str) -> None:
    """
    Put the preset's weights into the sliders' state. Call before creating them.

    Streamlit ignores a slider's `value=` once its key has state, so passing the
    preset that way only ever works on the first run. For "Custom" (not a preset)
    the sliders keep their values, starting from the preset shown before it.
    """
    weights = CATEGORY_PRESETS.get(preset)
    for cat, default in DEFAULT_CATEGORY_WEIGHTS.items():
        key = slider_key(cat)
        if weights is not None:
            session_state[key] = float(weights[cat])
        elif key not in session_state:
            session_state[key] = float(default)
