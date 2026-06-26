"""Live spectator widget factory (notebook 08 controls)."""

from __future__ import annotations

from typing import Any

from agent_rpg.live_spectator_ui import _short, build_live_spectator_widgets
from agent_rpg.model_catalog import HF_ROUTER_INSTRUCT_MODEL_IDS


def _vbox_containing(root: Any, widget: Any) -> Any | None:
    for child in getattr(root, "children", []) or []:
        if widget in getattr(child, "children", []) or []:
            return child
        found = _vbox_containing(child, widget)
        if found is not None:
            return found
    return None


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_short_truncates_long_strings() -> None:
    assert _short("abc", 10) == "abc"
    long = "x" * 60
    out = _short(long, 52)
    assert len(out) == 52
    assert out.endswith("…")


def test_exec_mode_local_disables_stream_tokens() -> None:
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False


def test_exec_mode_hf_enables_stream_tokens() -> None:
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True


def test_hf_pool_guard_filters_non_router_models() -> None:
    ui = build_live_spectator_widgets()
    non_router = next(
        label for label in ui.labels if ui.label_to_id[label] not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    ui.pool_sel.value = (non_router,)
    ui.exec_mode.value = "HF Inference API"
    kept_id = ui.label_to_id[ui.pool_sel.value[0]]
    assert kept_id in HF_ROUTER_INSTRUCT_MODEL_IDS


def test_hf_pool_guard_skipped_for_local_transformers() -> None:
    ui = build_live_spectator_widgets()
    non_router = next(
        label for label in ui.labels if ui.label_to_id[label] not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    ui.exec_mode.value = "Local Transformers"
    ui.pool_sel.value = (non_router,)
    assert ui.pool_sel.value == (non_router,)


def test_assign_mode_toggles_pool_vs_per_agent_visibility() -> None:
    ui = build_live_spectator_widgets()
    pool_box = _vbox_containing(ui.root, ui.pool_sel)
    per_box = _vbox_containing(ui.root, ui.agent_dds[0])
    assert pool_box is not None
    assert per_box is not None

    ui.assign_mode.value = "Pool + strategy"
    assert pool_box.layout.display is None
    assert per_box.layout.display == "none"

    ui.assign_mode.value = "Pick per agent"
    assert pool_box.layout.display == "none"
    assert per_box.layout.display is None


def test_agent_rows_respect_n_agents_slider() -> None:
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 2
    assert ui.agent_dds[0].layout.display is None
    assert ui.agent_dds[1].layout.display is None
    assert ui.agent_dds[2].layout.display == "none"


def test_agent_dropdowns_have_independent_layouts() -> None:
    ui = build_live_spectator_widgets()
    layout_ids = {id(dd.layout) for dd in ui.agent_dds}
    assert len(layout_ids) == len(ui.agent_dds)
