"""Choosing a weight preset must actually move the sliders."""
from streamlit.testing.v1 import AppTest

from src.quality_score import CATEGORY_PRESETS


def _sidebar():
    import streamlit as st

    from src.quality_score import CATEGORY_PRESETS, DEFAULT_CATEGORY_WEIGHTS
    from ui.weights import seed_weight_sliders, slider_key

    preset = st.selectbox("Preset", [*CATEGORY_PRESETS, "Custom"])
    seed_weight_sliders(st.session_state, preset)
    for cat in DEFAULT_CATEGORY_WEIGHTS:
        st.slider(cat, 0.0, 1.0, step=0.05, disabled=preset != "Custom", key=slider_key(cat))


def _values(at):
    return {s.label: s.value for s in at.slider}


def test_every_preset_sets_the_sliders_and_custom_edits_stick():
    at = AppTest.from_function(_sidebar).run()
    for name in [*CATEGORY_PRESETS, "Balanced (default)", "Value tilt"]:
        at.selectbox[0].set_value(name).run()
        assert not at.exception
        assert _values(at) == CATEGORY_PRESETS[name], name

    at.selectbox[0].set_value("Custom").run()
    assert _values(at) == CATEGORY_PRESETS["Value tilt"]  # starts from the last preset
    at.slider[0].set_value(0.7).run()
    at.run()
    assert at.slider[0].value == 0.7

    at.selectbox[0].set_value("Growth tilt").run()
    assert _values(at) == CATEGORY_PRESETS["Growth tilt"]
