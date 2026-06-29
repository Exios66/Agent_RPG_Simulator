"""Tests for per-agent Hub model assignment."""

from __future__ import annotations

import random

from agent_rpg.model_catalog import DEFAULT_INSTRUCT_MODEL_ID
from agent_rpg.multi_model import assign_models_to_agents, set_router_model_if_reactive
from agent_rpg.random_scenario import build_random_scenario


def test_assign_rotate_cycles_pool():
    scenario = build_random_scenario(seed=1, num_agents=4, max_rounds=1, model_id="model-a")
    pool = ["hub/x", "hub/y"]
    assign_models_to_agents(scenario, pool, strategy="rotate", rng=random.Random(0))
    got = [a.model_id for a in scenario.agents]
    assert got == ["hub/x", "hub/y", "hub/x", "hub/y"]


def test_assign_shuffle_is_permutation_of_rotate_cycle():
    scenario = build_random_scenario(seed=2, num_agents=3, max_rounds=1, model_id="z")
    pool = ["a", "b"]
    assign_models_to_agents(scenario, pool, strategy="shuffle", rng=random.Random(99))
    got = [a.model_id for a in scenario.agents]
    assert len(got) == 3
    assert all(x in pool for x in got)


def test_assign_empty_pool_falls_back_to_default():
    scenario = build_random_scenario(seed=3, num_agents=2, max_rounds=1, model_id="custom/base")
    assign_models_to_agents(scenario, [], strategy="rotate")
    assert all(a.model_id == DEFAULT_INSTRUCT_MODEL_ID for a in scenario.agents)


def test_set_router_model_if_reactive_sets_once():
    scenario = build_random_scenario(seed=4, num_agents=2, max_rounds=1, turn_order="reactive")
    scenario.orchestration.reactive_router_model_id = None
    assign_models_to_agents(scenario, ["r1", "r2"], strategy="rotate")
    set_router_model_if_reactive(scenario, "router-model")
    assert scenario.orchestration.reactive_router_model_id == "router-model"


def test_reactive_router_syncs_after_pool_without_explicit_build_model():
    """Pool assignment after build must not leave router on local-default 1.5B."""
    from agent_rpg.model_catalog import DEFAULT_HF_INFERENCE_MODEL_ID, DEFAULT_INSTRUCT_MODEL_ID

    scenario = build_random_scenario(seed=5, num_agents=3, max_rounds=1, turn_order="reactive")
    assert scenario.orchestration.reactive_router_model_id is None
    assign_models_to_agents(
        scenario, [DEFAULT_HF_INFERENCE_MODEL_ID], strategy="rotate", rng=random.Random(0)
    )
    set_router_model_if_reactive(scenario, scenario.agents[0].model_id)
    assert scenario.orchestration.reactive_router_model_id == DEFAULT_HF_INFERENCE_MODEL_ID
    assert all(a.model_id == DEFAULT_HF_INFERENCE_MODEL_ID for a in scenario.agents)
    assert scenario.orchestration.reactive_router_model_id != DEFAULT_INSTRUCT_MODEL_ID


def test_set_router_model_if_reactive_overrides_stale_build_pin():
    """Explicit ``model_id`` must replace a router pinned at build time (e.g. 1.5B baseline)."""
    scenario = build_random_scenario(
        seed=6,
        num_agents=2,
        max_rounds=1,
        turn_order="reactive",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
    )
    assert scenario.orchestration.reactive_router_model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assign_models_to_agents(scenario, ["Qwen/Qwen2.5-7B-Instruct"], strategy="rotate")
    set_router_model_if_reactive(scenario, "Qwen/Qwen2.5-7B-Instruct")
    assert scenario.orchestration.reactive_router_model_id == "Qwen/Qwen2.5-7B-Instruct"
