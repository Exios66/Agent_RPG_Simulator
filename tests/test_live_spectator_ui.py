"""Live spectator widget factory (notebook 08 controls)."""

from agent_rpg.live_spectator_ui import build_live_spectator_widgets
from agent_rpg.model_catalog import HF_ROUTER_INSTRUCT_MODEL_IDS, label_to_id_map


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_hf_pool_guard_drops_non_router_models_in_hf_mode():
    """HF Inference mode must not keep local-only catalog entries in the pool."""
    ui = build_live_spectator_widgets()
    label_to_id = label_to_id_map()
    local_only = next(
        label for label in ui.labels if label_to_id[label] not in HF_ROUTER_INSTRUCT_MODEL_IDS
    )
    router_label = next(
        label for label in ui.labels if label_to_id[label] in HF_ROUTER_INSTRUCT_MODEL_IDS
    )

    ui.exec_mode.value = "HF Inference API"
    ui.pool_sel.value = (local_only,)

    assert ui.pool_sel.value == (router_label,)

