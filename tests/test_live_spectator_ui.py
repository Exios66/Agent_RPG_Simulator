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


def test_short_truncates_long_strings() -> None:
    assert _short("abc", 10) == "abc"
    long = "x" * 60
    out = _short(long, 52)
    assert len(out) == 52
    assert out.endswith("…")


def test_hf_pool_guard_strips_non_router_models() -> None:
    ui = build_live_spectator_widgets()
    local_labels = [
        lbl for lbl in ui.labels if ui.label_to_id.get(lbl) not in HF_ROUTER_INSTRUCT_MODEL_IDS
    ]
    assert local_labels, "catalog must include at least one non-router model for this test"
    ui.pool_sel.value = (local_labels[0],)
    ui.exec_mode.value = "HF Inference API"
    kept = tuple(ui.pool_sel.value)
    assert all(ui.label_to_id.get(lbl) in HF_ROUTER_INSTRUCT_MODEL_IDS for lbl in kept)


def test_exec_mode_local_disables_stream_enables_device() -> None:
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False


def test_exec_mode_hf_enables_stream_disables_device() -> None:
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True


def test_assign_mode_toggles_pool_vs_per_agent_visibility() -> None:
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


def test_n_agents_hides_extra_agent_dropdowns() -> None:
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 3
    assert ui.agent_dds[0].layout.display is None
    assert ui.agent_dds[2].layout.display is None
    assert ui.agent_dds[3].layout.display == "none"


def test_agent_dropdowns_have_independent_layouts() -> None:
    ui = build_live_spectator_widgets()
    layouts = [dd.layout for dd in ui.agent_dds]
    assert len({id(layout) for layout in layouts}) == len(layouts)
