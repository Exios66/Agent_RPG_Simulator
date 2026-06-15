"""Live spectator widget factory (notebook 08 controls)."""

from __future__ import annotations

from agent_rpg.live_spectator_ui import _short, build_live_spectator_widgets
from agent_rpg.model_catalog import HF_ROUTER_INSTRUCT_MODEL_IDS


def _models_tab(ui):
    return ui.root.children[0]


def _pool_box(ui):
    return _models_tab(ui).children[4]


def _per_box(ui):
    return _models_tab(ui).children[5]


def _local_only_label(ui) -> str:
    for label, model_id in ui.label_to_id.items():
        if model_id not in HF_ROUTER_INSTRUCT_MODEL_IDS:
            return label
    raise AssertionError("expected at least one local-only catalog label")


def _hf_router_label(ui) -> str:
    for label, model_id in ui.label_to_id.items():
        if model_id in HF_ROUTER_INSTRUCT_MODEL_IDS:
            return label
    raise AssertionError("expected at least one HF-router catalog label")


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_default_pool_uses_hf_router_model_in_hf_mode():
    ui = build_live_spectator_widgets()
    assert ui.exec_mode.value == "HF Inference API"
    assert ui.pool_sel.value
    for label in ui.pool_sel.value:
        assert ui.label_to_id[label] in HF_ROUTER_INSTRUCT_MODEL_IDS


def test_hf_pool_guard_strips_non_router_models():
    ui = build_live_spectator_widgets()
    hf_label = _hf_router_label(ui)
    local_label = _local_only_label(ui)

    ui.pool_sel.value = (hf_label, local_label)

    assert local_label not in ui.pool_sel.value
    assert hf_label in ui.pool_sel.value


def test_hf_pool_guard_resets_when_only_local_selected():
    ui = build_live_spectator_widgets()
    hf_label = _hf_router_label(ui)
    local_label = _local_only_label(ui)

    ui.pool_sel.value = (local_label,)

    assert ui.pool_sel.value == (hf_label,)


def test_hf_pool_guard_noop_in_local_mode():
    ui = build_live_spectator_widgets()
    local_label = _local_only_label(ui)

    ui.exec_mode.value = "Local Transformers"
    ui.pool_sel.value = (local_label,)

    assert ui.pool_sel.value == (local_label,)


def test_exec_mode_toggles_stream_and_device_controls():
    ui = build_live_spectator_widgets()

    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True

    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False


def test_assign_mode_toggles_pool_vs_per_agent_visibility():
    ui = build_live_spectator_widgets()
    pool_box = _pool_box(ui)
    per_box = _per_box(ui)

    ui.assign_mode.value = "Pool + strategy"
    assert pool_box.layout.display is None
    assert per_box.layout.display == "none"

    ui.assign_mode.value = "Pick per agent"
    assert pool_box.layout.display == "none"
    assert per_box.layout.display is None


def test_n_agents_hides_unused_agent_dropdowns():
    ui = build_live_spectator_widgets()
    ui.assign_mode.value = "Pick per agent"

    ui.n_agents.value = 3
    for i, dd in enumerate(ui.agent_dds):
        expected = None if i < 3 else "none"
        assert dd.layout.display == expected

    ui.n_agents.value = 6
    for i, dd in enumerate(ui.agent_dds):
        expected = None if i < 6 else "none"
        assert dd.layout.display == expected


def test_short_truncates_long_strings():
    assert _short("short") == "short"
    long_text = "x" * 60
    assert len(_short(long_text)) == 52
    assert _short(long_text).endswith("…")
