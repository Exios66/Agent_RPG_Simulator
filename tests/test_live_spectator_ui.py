"""Live spectator widget factory (notebook 08 controls)."""

from __future__ import annotations

from typing import Any

from agent_rpg.live_spectator_ui import (
    _short,
    build_live_spectator_widgets,
)
from agent_rpg.model_catalog import (
    DEFAULT_HF_INFERENCE_MODEL_ID,
    DEFAULT_INSTRUCT_MODEL_ID,
    HF_ROUTER_INSTRUCT_MODEL_IDS,
    labels_by_id,
)


def _container_of(root: Any, target: Any) -> Any:
    if not hasattr(root, "children"):
        return None
    for child in root.children:
        if child is target:
            return root
        found = _container_of(child, target)
        if found is not None:
            return found
    return None


def test_short_truncates_long_strings() -> None:
    assert _short("abc", 5) == "abc"
    assert _short("abcdefgh", 5) == "abcd…"


def test_build_live_spectator_widgets_has_catalog_labels() -> None:
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_default_pool_uses_hf_router_model() -> None:
    ui = build_live_spectator_widgets()
    hf_label = labels_by_id()[DEFAULT_HF_INFERENCE_MODEL_ID]
    assert ui.pool_sel.value == (hf_label,)
    assert ui.label_to_id[hf_label] in HF_ROUTER_INSTRUCT_MODEL_IDS


def test_hf_pool_guard_strips_non_router_models() -> None:
    """Selecting local-only models in HF mode must reset to a router id (regression)."""
    ui = build_live_spectator_widgets()
    local_label = labels_by_id()[DEFAULT_INSTRUCT_MODEL_ID]
    assert ui.label_to_id[local_label] not in HF_ROUTER_INSTRUCT_MODEL_IDS

    ui.pool_sel.value = (local_label,)

    hf_label = labels_by_id()[DEFAULT_HF_INFERENCE_MODEL_ID]
    assert ui.pool_sel.value == (hf_label,)


def test_hf_pool_guard_keeps_router_models() -> None:
    ui = build_live_spectator_widgets()
    hf_label = labels_by_id()[DEFAULT_HF_INFERENCE_MODEL_ID]
    ui.pool_sel.value = (hf_label,)
    assert ui.pool_sel.value == (hf_label,)


def test_exec_mode_local_disables_streaming_enables_device() -> None:
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False


def test_exec_mode_hf_enables_streaming_disables_device() -> None:
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True


def test_assign_mode_toggles_pool_visibility() -> None:
    ui = build_live_spectator_widgets()
    pool_box = _container_of(ui.root, ui.pool_sel)
    per_box = _container_of(ui.root, ui.agent_dds[0])
    assert pool_box is not None and per_box is not None

    ui.assign_mode.value = "Pick per agent"
    assert pool_box.layout.display == "none"
    assert per_box.layout.display is None

    ui.assign_mode.value = "Pool + strategy"
    assert pool_box.layout.display is None
    assert per_box.layout.display == "none"


def test_n_agents_hides_extra_dropdowns() -> None:
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 3
    assert ui.agent_dds[2].layout.display is None
    assert ui.agent_dds[3].layout.display == "none"

    ui.n_agents.value = 8
    assert all(dd.layout.display is None for dd in ui.agent_dds)
