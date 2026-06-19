"""Live spectator widget factory (notebook 08 controls)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agent_rpg.live_spectator_ui import (
    _short,
    build_live_spectator_widgets,
    display_live_spectator,
    ensure_ipywidgets,
)
from agent_rpg.model_catalog import HF_ROUTER_INSTRUCT_MODEL_IDS, label_to_id_map


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_short_truncates_long_strings():
    assert _short("abc", n=5) == "abc"
    assert _short("abcdefghij", n=5) == "abcd…"
    assert len(_short("x" * 100)) <= 52


def test_exec_mode_toggles_stream_and_device():
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False

    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True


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
    ui.n_agents.value = 2
    visible = [dd.layout.display for dd in ui.agent_dds]
    assert visible[:2] == [None, None]
    assert all(d == "none" for d in visible[2:])

    ui.n_agents.value = 5
    visible = [dd.layout.display for dd in ui.agent_dds]
    assert visible[:5] == [None] * 5
    assert all(d == "none" for d in visible[5:])


def test_agent_dropdown_layouts_are_independent():
    """Each agent row must own its Layout; a shared object breaks visibility toggles."""
    ui = build_live_spectator_widgets()
    layouts = [dd.layout for dd in ui.agent_dds]
    assert len({id(layout) for layout in layouts}) == len(layouts)


def test_hf_pool_guard_filters_non_router_models():
    ui = build_live_spectator_widgets()
    label_to_id = label_to_id_map()
    local_label = next(
        lbl for lbl in ui.labels if label_to_id[lbl] not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    router_label = next(
        lbl for lbl in ui.labels if label_to_id[lbl] in HF_ROUTER_INSTRUCT_MODEL_IDS
    )

    ui.exec_mode.value = "HF Inference API"
    ui.pool_sel.value = (local_label, router_label)
    kept = set(ui.pool_sel.value)
    assert local_label not in kept
    assert router_label in kept


def test_hf_pool_guard_resets_empty_selection_to_default():
    ui = build_live_spectator_widgets()
    label_to_id = label_to_id_map()
    local_only = tuple(
        lbl for lbl in ui.labels if label_to_id[lbl] not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )[:1]
    assert local_only

    ui.exec_mode.value = "HF Inference API"
    ui.pool_sel.value = local_only
    assert ui.pool_sel.value
    assert label_to_id[ui.pool_sel.value[0]] in HF_ROUTER_INSTRUCT_MODEL_IDS


def test_hf_pool_guard_ignored_in_local_mode():
    ui = build_live_spectator_widgets()
    label_to_id = label_to_id_map()
    local_label = next(
        lbl for lbl in ui.labels if label_to_id[lbl] not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )

    ui.exec_mode.value = "Local Transformers"
    ui.pool_sel.value = (local_label,)
    assert ui.pool_sel.value == (local_label,)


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


def test_display_live_spectator_falls_back_to_display():
    ui = build_live_spectator_widgets()
    with (
        patch("agent_rpg.live_spectator_ui.W.Widget.close_all") as close_all,
        patch("agent_rpg.live_spectator_ui.clear_output") as clear_output,
        patch("agent_rpg.live_spectator_ui.update_display", side_effect=RuntimeError("no comm")),
        patch("agent_rpg.live_spectator_ui.display") as display,
    ):
        display_live_spectator(ui)
        close_all.assert_called_once()
        clear_output.assert_called_once()
        display.assert_called_once()
