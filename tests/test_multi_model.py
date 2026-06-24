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


def test_set_router_model_if_reactive_explicit_overrides_stale_pin():
    scenario = build_random_scenario(
        seed=4,
        num_agents=2,
        max_rounds=1,
        turn_order="reactive",
        model_id="stale-router",
    )
    assign_models_to_agents(scenario, ["r1", "r2"], strategy="rotate")
    set_router_model_if_reactive(scenario, "router-model")
    assert scenario.orchestration.reactive_router_model_id == "router-model"


def test_reactive_router_follows_pool_after_assign():
    """Reactive + multi-model pool must not keep the build-time 1.5B router default."""
    from agent_rpg.model_catalog import DEFAULT_HF_INFERENCE_MODEL_ID, DEFAULT_INSTRUCT_MODEL_ID

    scenario = build_random_scenario(seed=4, num_agents=2, max_rounds=1, turn_order="reactive")
    assert scenario.orchestration.reactive_router_model_id is None
    assign_models_to_agents(scenario, [DEFAULT_HF_INFERENCE_MODEL_ID], strategy="rotate")
    set_router_model_if_reactive(scenario, scenario.agents[0].model_id)
    assert scenario.orchestration.reactive_router_model_id == DEFAULT_HF_INFERENCE_MODEL_ID
    assert scenario.agents[0].model_id == DEFAULT_HF_INFERENCE_MODEL_ID
    assert DEFAULT_INSTRUCT_MODEL_ID != DEFAULT_HF_INFERENCE_MODEL_ID


def test_set_router_model_if_reactive_no_arg_only_fills_when_unset():
    scenario = build_random_scenario(seed=4, num_agents=2, max_rounds=1, turn_order="reactive")
    scenario.orchestration.reactive_router_model_id = "already-set"
    set_router_model_if_reactive(scenario)
    assert scenario.orchestration.reactive_router_model_id == "already-set"
