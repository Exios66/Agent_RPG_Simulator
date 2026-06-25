"""Live spectator widget factory (notebook 08 controls)."""

from __future__ import annotations

import pytest

from agent_rpg.live_spectator_ui import (
    _short,
    build_live_spectator_widgets,
)
from agent_rpg.model_catalog import (
    HF_ROUTER_INSTRUCT_MODEL_IDS,
    SMALL_INSTRUCT_MODELS,
    hf_router_model_entries,
)


def _label_for_model_id(model_id: str) -> str:
    for entry in SMALL_INSTRUCT_MODELS:
        if entry["id"] == model_id:
            return entry["label"]
    raise KeyError(model_id)


def _first_non_router_label() -> str:
    router_ids = set(HF_ROUTER_INSTRUCT_MODEL_IDS)
    for entry in SMALL_INSTRUCT_MODELS:
        if entry["id"] not in router_ids:
            return entry["label"]
    raise RuntimeError("catalog has no non-router model")


def test_build_live_spectator_widgets_has_catalog_labels():
    ui = build_live_spectator_widgets()
    assert len(ui.labels) >= 1
    assert ui.labels[0] in ui.label_to_id
    assert ui.exec_mode.value in ("HF Inference API", "Local Transformers")
    assert len(ui.agent_dds) == 8
    assert ui.root.children and len(ui.root.children) == 4


def test_short_truncates_long_strings():
    assert _short("abc", n=10) == "abc"
    long = "x" * 60
    out = _short(long, n=52)
    assert len(out) == 52
    assert out.endswith("…")


def test_hf_pool_defaults_to_router_model():
    ui = build_live_spectator_widgets()
    hf_labels = [m["label"] for m in hf_router_model_entries()]
    assert hf_labels
    assert tuple(ui.pool_sel.value) == (hf_labels[0],)


def test_hf_pool_guard_resets_non_router_only_selection():
    ui = build_live_spectator_widgets()
    local_label = _first_non_router_label()
    hf_default = hf_router_model_entries()[0]["label"]

    ui.pool_sel.value = (local_label,)
    assert tuple(ui.pool_sel.value) == (hf_default,)


def test_hf_pool_guard_filters_mixed_pool_to_router_models():
    ui = build_live_spectator_widgets()
    router_label = _label_for_model_id("Qwen/Qwen2.5-7B-Instruct")
    local_label = _first_non_router_label()

    ui.pool_sel.value = (router_label, local_label)
    assert tuple(ui.pool_sel.value) == (router_label,)


def test_hf_pool_guard_skipped_in_local_exec_mode():
    ui = build_live_spectator_widgets()
    local_label = _first_non_router_label()

    ui.exec_mode.value = "Local Transformers"
    ui.pool_sel.value = (local_label,)
    assert tuple(ui.pool_sel.value) == (local_label,)


def test_exec_mode_local_disables_stream_and_enables_device_map():
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    assert ui.stream_tokens.disabled is True
    assert ui.device_map.disabled is False


def test_exec_mode_hf_enables_stream_and_disables_device_map():
    ui = build_live_spectator_widgets()
    ui.exec_mode.value = "Local Transformers"
    ui.exec_mode.value = "HF Inference API"
    assert ui.stream_tokens.disabled is False
    assert ui.device_map.disabled is True


def test_assign_mode_switches_pool_vs_per_agent_visibility():
    ui = build_live_spectator_widgets()
    models_tab = ui.root.children[0]
    pool_box, per_box = models_tab.children[4], models_tab.children[5]

    ui.assign_mode.value = "Pool + strategy"
    assert pool_box.layout.display is None
    assert per_box.layout.display == "none"

    ui.assign_mode.value = "Pick per agent"
    assert pool_box.layout.display == "none"
    assert per_box.layout.display is None


def test_n_agents_slider_defaults_and_bounds():
    ui = build_live_spectator_widgets()
    assert ui.n_agents.value == 3
    assert ui.n_agents.min == 2
    assert ui.n_agents.max == 8
    assert len(ui.agent_dds) == 8


def test_ensure_ipywidgets_raises_without_package(monkeypatch: pytest.MonkeyPatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ipywidgets":
            raise ImportError("no ipywidgets")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from agent_rpg.live_spectator_ui import ensure_ipywidgets

    with pytest.raises(ImportError, match="ipywidgets is required"):
        ensure_ipywidgets()
