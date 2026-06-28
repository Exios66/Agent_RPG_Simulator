"""Live spectator widget factory (notebook 08 controls)."""

from agent_rpg.live_spectator_ui import _short, build_live_spectator_widgets
from agent_rpg.model_catalog import (
    DEFAULT_INSTRUCT_MODEL_ID,
    HF_ROUTER_INSTRUCT_MODEL_IDS,
    label_to_id_map,
)


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_short_truncates_long_strings():
    assert _short("hello", 10) == "hello"
    assert _short("x" * 60, 52).endswith("…")
    assert len(_short("x" * 60, 52)) == 52


def test_hf_pool_guard_strips_non_router_models():
    ui = build_live_spectator_widgets()
    label_to_id = label_to_id_map()
    local_label = next(l for l, mid in label_to_id.items() if mid == DEFAULT_INSTRUCT_MODEL_ID)
    hf_label = next(l for l, mid in label_to_id.items() if mid in HF_ROUTER_INSTRUCT_MODEL_IDS)

    ui.exec_mode.value = "HF Inference API"
    ui.pool_sel.value = (local_label, hf_label)
    # Observer fires on value change; re-set exec_mode to re-run guard
    ui.exec_mode.value = "Local Transformers"
    ui.exec_mode.value = "HF Inference API"

    pool_ids = {label_to_id.get(l) for l in ui.pool_sel.value}
    assert pool_ids <= HF_ROUTER_INSTRUCT_MODEL_IDS
    assert hf_label in ui.pool_sel.value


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
    ui.n_agents.value = 3
    visible = [dd.layout.display for dd in ui.agent_dds[:3]]
    hidden = [dd.layout.display for dd in ui.agent_dds[3:]]
    assert all(d is None for d in visible)
    assert all(d == "none" for d in hidden)


def test_agent_dropdowns_have_independent_layouts():
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 4
    layouts = [id(dd.layout) for dd in ui.agent_dds]
    assert len(set(layouts)) == len(layouts)
