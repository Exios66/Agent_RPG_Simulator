"""Live spectator widget factory (notebook 08 controls)."""

from __future__ import annotations

from agent_rpg.live_spectator_ui import _short, build_live_spectator_widgets
from agent_rpg.model_catalog import HF_ROUTER_INSTRUCT_MODEL_IDS, label_to_id_map


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_short_truncates_long_strings() -> None:
    assert _short("abc", 5) == "abc"
    long = "x" * 60
    out = _short(long, 52)
    assert len(out) == 52
    assert out.endswith("…")


def test_exec_mode_toggles_stream_and_device() -> None:
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False
    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True


def test_assign_mode_toggles_pool_visibility() -> None:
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


def test_n_agents_hides_extra_agent_rows() -> None:
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 3
    for i, dd in enumerate(ui.agent_dds):
        expected = None if i < 3 else "none"
        assert dd.layout.display == expected


def test_hf_pool_guard_filters_non_router_models() -> None:
    ui = build_live_spectator_widgets()
    label_to_id = label_to_id_map()
    non_router = next(
        lbl for lbl, mid in label_to_id.items() if mid not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    router = next(lbl for lbl, mid in label_to_id.items() if mid in HF_ROUTER_INSTRUCT_MODEL_IDS)
    ui.exec_mode.value = "HF Inference API"
    ui.pool_sel.value = (non_router, router)
    kept = tuple(ui.pool_sel.value)
    assert all(label_to_id.get(x) in HF_ROUTER_INSTRUCT_MODEL_IDS for x in kept)
    assert router in kept
    assert non_router not in kept


def test_agent_dropdowns_have_independent_layouts() -> None:
    ui = build_live_spectator_widgets()
    layouts = [dd.layout for dd in ui.agent_dds]
    assert len({id(l) for l in layouts}) == len(layouts)
    ui.agent_dds[0].layout.display = "none"
    assert ui.agent_dds[1].layout.display is None
