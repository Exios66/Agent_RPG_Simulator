"""Live spectator widget factory (notebook 08 controls)."""

from agent_rpg.live_spectator_ui import _short, build_live_spectator_widgets
from agent_rpg.model_catalog import HF_ROUTER_INSTRUCT_MODEL_IDS


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_short_truncates_long_strings():
    long = "a" * 60
    result = _short(long, n=52)
    assert len(result) == 52
    assert result.endswith("…")


def test_short_keeps_short_strings():
    assert _short("hello") == "hello"


def test_hf_pool_guard_filters_non_router_models():
    ui = build_live_spectator_widgets()
    local_labels = [
        lbl for lbl in ui.labels if ui.label_to_id[lbl] not in HF_ROUTER_INSTRUCT_MODEL_IDS
    ]
    assert local_labels
    ui.pool_sel.value = tuple(local_labels)
    for lbl in ui.pool_sel.value:
        assert ui.label_to_id[lbl] in HF_ROUTER_INSTRUCT_MODEL_IDS


def test_exec_mode_local_disables_stream_tokens():
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False


def test_exec_mode_hf_disables_device_map():
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "HF Inference API"
    assert ui.device_map.disabled is True
    assert ui.stream_tokens.disabled is False


def test_agent_rows_respect_n_agents():
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 3
    for i, dd in enumerate(ui.agent_dds):
        if i < 3:
            assert dd.layout.display is None
        else:
            assert dd.layout.display == "none"


def test_agent_dropdowns_have_independent_layouts():
    ui = build_live_spectator_widgets()
    layouts = [dd.layout for dd in ui.agent_dds]
    assert len({id(layout) for layout in layouts}) == len(layouts)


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
