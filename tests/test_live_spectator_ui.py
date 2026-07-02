"""Live spectator widget factory (notebook 08 controls)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agent_rpg.live_spectator_ui import (
    build_live_spectator_widgets,
    display_live_spectator,
    ensure_ipywidgets,
)
from agent_rpg.model_catalog import HF_ROUTER_INSTRUCT_MODEL_IDS, hf_router_model_entries


def _hf_router_labels() -> list[str]:
    return [m["label"] for m in hf_router_model_entries()]


def _local_only_label(ui) -> str:
    for label, model_id in ui.label_to_id.items():
        if model_id not in HF_ROUTER_INSTRUCT_MODEL_IDS:
            return label
    raise AssertionError("expected at least one non-HF-router catalog label")


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_hf_pool_guard_strips_non_router_models():
    """Pool selection must drop local-only models when using HF Inference API."""
    ui = build_live_spectator_widgets()
    router_label = _hf_router_labels()[0]
    local_label = _local_only_label(ui)

    ui.pool_sel.value = (router_label, local_label)
    ui.exec_mode.value = "HF Inference API"

    assert ui.pool_sel.value == (router_label,)


def test_hf_pool_guard_resets_when_all_models_invalid():
    """Selecting only unsupported models must fall back to the HF default."""
    ui = build_live_spectator_widgets()
    local_label = _local_only_label(ui)
    hf_default = _hf_router_labels()[0]

    ui.pool_sel.value = (local_label,)
    ui.exec_mode.value = "HF Inference API"

    assert ui.pool_sel.value == (hf_default,)


def test_exec_mode_disables_stream_for_local_transformers():
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False

    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True


def test_n_agents_slider_bounds_match_agent_slots():
    ui = build_live_spectator_widgets()
    assert ui.n_agents.min == 2
    assert ui.n_agents.max == 8
    assert len(ui.agent_dds) == 8


def test_assign_mode_toggles_pool_vs_per_agent_boxes():
    ui = build_live_spectator_widgets()
    models_tab = ui.root.children[0]
    pool_box, per_box = models_tab.children[4], models_tab.children[5]

    ui.assign_mode.value = "Pool + strategy"
    assert pool_box.layout.display is None
    assert per_box.layout.display == "none"

    ui.assign_mode.value = "Pick per agent"
    assert pool_box.layout.display == "none"
    assert per_box.layout.display is None


def test_display_live_spectator_clears_stale_widgets():
    ui = build_live_spectator_widgets()
    with (
        patch("agent_rpg.live_spectator_ui.W.Widget.close_all") as close_all,
        patch("agent_rpg.live_spectator_ui.clear_output") as clear_output,
        patch("agent_rpg.live_spectator_ui.update_display") as update_display,
    ):
        display_live_spectator(ui)

    close_all.assert_called_once()
    clear_output.assert_called_once_with(wait=True)
    update_display.assert_called_once()


def test_ensure_ipywidgets_raises_when_missing(monkeypatch: pytest.MonkeyPatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ipywidgets":
            raise ImportError("no ipywidgets")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="ipywidgets is required"):
        ensure_ipywidgets()
