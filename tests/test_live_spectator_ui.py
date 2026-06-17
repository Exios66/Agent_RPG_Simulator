"""Live spectator widget factory (notebook 08 controls)."""

from unittest.mock import patch

import pytest

from agent_rpg.live_spectator_ui import (
    _short,
    build_live_spectator_widgets,
    display_live_spectator,
    ensure_ipywidgets,
)
from agent_rpg.model_catalog import HF_ROUTER_INSTRUCT_MODEL_IDS


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_short_truncates_long_strings():
    assert _short("abc", 10) == "abc"
    long_text = "x" * 60
    out = _short(long_text)
    assert len(out) == 52
    assert out.endswith("…")


def test_hf_pool_guard_resets_non_router_models():
    ui = build_live_spectator_widgets()
    local_label = next(
        lbl for lbl, mid in ui.label_to_id.items() if mid not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    ui.pool_sel.value = (local_label,)
    ui.exec_mode.value = "HF Inference API"
    kept = [ui.label_to_id.get(x) for x in ui.pool_sel.value]
    assert all(mid in HF_ROUTER_INSTRUCT_MODEL_IDS for mid in kept if mid)


def test_hf_pool_guard_filters_mixed_selection():
    ui = build_live_spectator_widgets()
    hf_label = next(
        lbl for lbl, mid in ui.label_to_id.items() if mid in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    local_label = next(
        lbl for lbl, mid in ui.label_to_id.items() if mid not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    ui.pool_sel.value = (hf_label, local_label)
    ui.exec_mode.value = "HF Inference API"
    assert local_label not in ui.pool_sel.value
    assert hf_label in ui.pool_sel.value


def test_exec_mode_local_disables_stream_tokens():
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False


def test_exec_mode_hf_enables_stream_tokens():
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False


def test_assign_mode_toggles_pool_vs_per_agent_visibility():
    ui = build_live_spectator_widgets()
    models_tab = ui.root.children[0]
    pool_box = models_tab.children[4]
    per_box = models_tab.children[5]
    ui.assign_mode.value = "Pool + strategy"
    assert pool_box.layout.display is None
    assert per_box.layout.display == "none"
    ui.assign_mode.value = "Pick per agent"
    assert pool_box.layout.display == "none"
    assert per_box.layout.display is None


def test_agent_rows_respect_n_agents_slider():
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 3
    for i, dd in enumerate(ui.agent_dds):
        expected = None if i < 3 else "none"
        assert dd.layout.display == expected, f"agent slot {i}"


def test_agent_dropdowns_have_independent_layouts():
    """Regression: shared Layout made every row inherit the last display value."""
    ui = build_live_spectator_widgets()
    layouts = [dd.layout for dd in ui.agent_dds]
    assert len({id(lay) for lay in layouts}) == len(layouts)


def test_ensure_ipywidgets_raises_when_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ipywidgets":
            raise ImportError("no widgets")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="ipywidgets"):
        ensure_ipywidgets()


def test_display_live_spectator_uses_update_display():
    ui = build_live_spectator_widgets()
    with (
        patch("agent_rpg.live_spectator_ui.W.Widget.close_all"),
        patch("agent_rpg.live_spectator_ui.clear_output"),
        patch("agent_rpg.live_spectator_ui.update_display") as upd,
        patch("agent_rpg.live_spectator_ui.display") as disp,
    ):
        display_live_spectator(ui)
        upd.assert_called_once()
        disp.assert_not_called()


def test_display_live_spectator_falls_back_to_display():
    ui = build_live_spectator_widgets()
    with (
        patch("agent_rpg.live_spectator_ui.W.Widget.close_all"),
        patch("agent_rpg.live_spectator_ui.clear_output"),
        patch(
            "agent_rpg.live_spectator_ui.update_display",
            side_effect=RuntimeError("no display_id"),
        ),
        patch("agent_rpg.live_spectator_ui.display") as disp,
    ):
        display_live_spectator(ui)
        disp.assert_called_once()
