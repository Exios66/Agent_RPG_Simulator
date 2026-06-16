"""Live spectator widget factory (notebook 08 controls)."""

from __future__ import annotations

import ipywidgets as W

from agent_rpg.live_spectator_ui import (
    LiveSpectatorWidgets,
    _short,
    build_live_spectator_widgets,
)
from agent_rpg.model_catalog import HF_ROUTER_INSTRUCT_MODEL_IDS, label_to_id_map


def _models_tab(ui: LiveSpectatorWidgets) -> W.VBox:
    return ui.root.children[0]


def _pool_box(ui: LiveSpectatorWidgets) -> W.VBox:
    return _models_tab(ui).children[4]


def _per_box(ui: LiveSpectatorWidgets) -> W.VBox:
    return _models_tab(ui).children[5]


def _hf_pool_hint(ui: LiveSpectatorWidgets) -> W.HTML:
    return _models_tab(ui).children[1]


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_short_truncates_long_strings() -> None:
    assert _short("hello", 10) == "hello"
    assert _short("x" * 60, 52) == "x" * 51 + "…"


def test_hf_pool_guard_rejects_non_router_models() -> None:
    ui = build_live_spectator_widgets()
    label_to_id = label_to_id_map()
    non_router = next(
        lbl for lbl in ui.labels if label_to_id[lbl] not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    hf_router = next(
        lbl for lbl in ui.labels if label_to_id[lbl] in HF_ROUTER_INSTRUCT_MODEL_IDS
    )

    ui.exec_mode.value = "HF Inference API"
    ui.pool_sel.value = (non_router,)
    assert ui.pool_sel.value == (hf_router,)


def test_hf_pool_guard_keeps_valid_router_selection() -> None:
    ui = build_live_spectator_widgets()
    label_to_id = label_to_id_map()
    router_labels = [lbl for lbl in ui.labels if label_to_id[lbl] in HF_ROUTER_INSTRUCT_MODEL_IDS]
    assert router_labels

    ui.exec_mode.value = "HF Inference API"
    ui.pool_sel.value = tuple(router_labels[:2])
    assert set(ui.pool_sel.value) == set(router_labels[:2])


def test_exec_mode_local_disables_hf_stream_and_shows_device_map() -> None:
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False
    assert _hf_pool_hint(ui).layout.display == "none"

    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True
    assert _hf_pool_hint(ui).layout.display is None


def test_assign_mode_toggles_pool_and_per_agent_visibility() -> None:
    ui = build_live_spectator_widgets()
    ui.assign_mode.value = "Pool + strategy"
    assert _pool_box(ui).layout.display is None
    assert _per_box(ui).layout.display == "none"

    ui.assign_mode.value = "Pick per agent"
    assert _pool_box(ui).layout.display == "none"
    assert _per_box(ui).layout.display is None


def test_agent_row_visibility_respects_n_agents() -> None:
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 3
    visible = [dd.layout.display for dd in ui.agent_dds]
    assert visible[:3] == [None, None, None]
    assert visible[3:] == ["none"] * 5

    ui.n_agents.value = 8
    visible = [dd.layout.display for dd in ui.agent_dds]
    assert all(d is None for d in visible)


def test_agent_dropdowns_use_independent_layouts() -> None:
    """Each agent row must own its layout; a shared Layout would break row hiding."""
    ui = build_live_spectator_widgets()
    layouts = [dd.layout for dd in ui.agent_dds]
    assert len({id(layout) for layout in layouts}) == len(layouts)
