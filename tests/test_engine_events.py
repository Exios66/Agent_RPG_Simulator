"""Regression tests for SimulationEngine event emission paths."""

from __future__ import annotations

from pathlib import Path

from agent_rpg.backends.fake import FakeLLMBackend
from agent_rpg.engine import SimulationEngine
from agent_rpg.loader import load_scenario
from agent_rpg.logging.jsonl import iter_events_jsonl


def test_engine_emits_parse_error_event(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1
    s.orchestration.enable_thought_phase = False

    backend = FakeLLMBackend(responses=["not valid json"] * 2)
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="pe")
    events = iter_events_jsonl(tmp_path / "pe" / "events.jsonl")
    err = [e for e in events if e.event_type == "error" and e.payload.get("stage") == "parse"]
    assert len(err) == 2
    assert err[0].payload.get("raw") == "not valid json"


def test_engine_max_rounds_emits_simulation_end(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.max_rounds = 2
    s.world.max_rounds = 2
    s.orchestration.enable_thought_phase = False

    def fac(_i: int, _msgs: list[dict[str, str]]) -> str:
        return '{"thought":"","say":"ok","directed_at":null}'

    backend = FakeLLMBackend(factory=fac)
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="mr")
    events = iter_events_jsonl(tmp_path / "mr" / "events.jsonl")
    end = [e for e in events if e.event_type == "system" and e.payload.get("message") == "simulation_end"]
    assert len(end) == 1
    assert end[0].payload.get("reason") == "max_rounds"


def test_engine_on_event_callback_receives_events(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1
    s.orchestration.enable_thought_phase = False

    def fac(_i: int, _msgs: list[dict[str, str]]) -> str:
        return '{"thought":"","say":"hi","directed_at":null}'

    backend = FakeLLMBackend(factory=fac)
    received: list[str] = []

    def on_event(ev) -> None:
        received.append(ev.event_type)

    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="cb", on_event=on_event)
    assert "system" in received
    assert "message" in received


def test_engine_thought_event_when_enabled(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1
    s.orchestration.enable_thought_phase = True
    s.agents[0].log_thoughts = True
    s.agents[1].log_thoughts = False

    def fac(_i: int, _msgs: list[dict[str, str]]) -> str:
        return '{"thought":"planning","say":"hello","directed_at":null}'

    backend = FakeLLMBackend(factory=fac)
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="th")
    events = iter_events_jsonl(tmp_path / "th" / "events.jsonl")
    thoughts = [e for e in events if e.event_type == "thought"]
    assert len(thoughts) == 1
    assert thoughts[0].payload.get("text") == "planning"
