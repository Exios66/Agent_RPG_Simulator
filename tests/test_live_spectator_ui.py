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


def test_short_truncates_long_goal_labels():
    assert _short("short") == "short"
    long_text = "x" * 60
    assert len(_short(long_text)) == 52
    assert _short(long_text).endswith("…")


def test_hf_pool_guard_strips_non_router_models():
    """HF Inference mode must not keep local-only models that fail on the router."""
    ui = build_live_spectator_widgets()
    local_label = next(
        label
        for label, model_id in ui.label_to_id.items()
        if model_id not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )

    ui.pool_sel.value = (local_label,)
    ui.exec_mode.value = "Local Transformers"
    ui.exec_mode.value = "HF Inference API"

    selected_ids = [ui.label_to_id[label] for label in ui.pool_sel.value]
    assert selected_ids
    assert all(model_id in HF_ROUTER_INSTRUCT_MODEL_IDS for model_id in selected_ids)


def test_exec_mode_disables_stream_for_local_transformers():
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False

    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True


def test_n_agents_hides_unused_agent_dropdowns():
    ui = build_live_spectator_widgets()
    ui.n_agents.value = 3
    assert ui.agent_dds[2].layout.display is None
    assert ui.agent_dds[3].layout.display == "none"
