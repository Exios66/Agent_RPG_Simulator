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
    assert _short("abcdefghij", 6) == "abcde…"


def test_hf_pool_guard_drops_non_router_models() -> None:
    ui = build_live_spectator_widgets()
    label_to_id = label_to_id_map()
    non_router = next(
        label for label, mid in label_to_id.items() if mid not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    router = next(
        label for label, mid in label_to_id.items() if mid in HF_ROUTER_INSTRUCT_MODEL_IDS
    )

    ui.exec_mode.value = "HF Inference API"
    ui.pool_sel.value = (non_router,)
    assert ui.pool_sel.value == (router,)


def test_exec_mode_toggles_stream_and_device() -> None:
    ui = build_live_spectator_widgets()

    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False

    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True


def _pool_box(ui):
    models_tab = ui.root.children[0]
    return next(c for c in models_tab.children if hasattr(c, "children") and ui.pool_sel in c.children)


def _per_box(ui):
    models_tab = ui.root.children[0]
    return next(c for c in models_tab.children if hasattr(c, "children") and ui.agent_dds[0] in c.children)


def test_assign_mode_toggles_pool_vs_per_agent_visibility() -> None:
    ui = build_live_spectator_widgets()
    pool_box = _pool_box(ui)
    per_box = _per_box(ui)

    ui.assign_mode.value = "Pool + strategy"
    assert pool_box.layout.display is None
    assert per_box.layout.display == "none"

    ui.assign_mode.value = "Pick per agent"
    assert pool_box.layout.display == "none"
    assert per_box.layout.display is None


def test_agent_rows_hide_beyond_n_agents() -> None:
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 2
    assert ui.agent_dds[0].layout.display is None
    assert ui.agent_dds[1].layout.display is None
    assert ui.agent_dds[2].layout.display == "none"


def test_agent_dropdowns_have_independent_layouts() -> None:
    ui = build_live_spectator_widgets()
    layouts = [dd.layout for dd in ui.agent_dds]
    assert len({id(layout) for layout in layouts}) == len(layouts)
