"""Engine event emission: parse errors, max rounds, callbacks, thought phase."""

from __future__ import annotations

from pathlib import Path

from agent_rpg.backends.fake import FakeLLMBackend
from agent_rpg.engine import SimulationEngine
from agent_rpg.loader import load_scenario
from agent_rpg.logging.jsonl import iter_events_jsonl


def test_parse_error_emits_error_event(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.agents = s.agents[:1]
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1

    backend = FakeLLMBackend(
        responses=["not valid json at all"],
    )
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="pe")
    events = list(iter_events_jsonl(tmp_path / "pe" / "events.jsonl"))
    errors = [e for e in events if e.event_type == "error"]
    assert len(errors) == 1
    assert errors[0].payload.get("stage") == "parse"
    assert errors[0].payload.get("raw") == "not valid json at all"


def test_max_rounds_emits_simulation_end(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.stop_phrase = None
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1

    backend = FakeLLMBackend(
        responses=['{"thought":"","say":"keep going","directed_at":null}'] * 5,
    )
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="mr")
    events = list(iter_events_jsonl(tmp_path / "mr" / "events.jsonl"))
    end = [e for e in events if e.event_type == "system" and e.payload.get("reason") == "max_rounds"]
    assert len(end) == 1
    assert end[0].payload.get("message") == "simulation_end"


def test_on_event_callback_invoked(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.agents = s.agents[:1]
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1

    seen: list[str] = []

    def on_event(ev) -> None:
        seen.append(ev.event_type)

    backend = FakeLLMBackend(
        responses=['{"thought":"","say":"hi","directed_at":null}'],
    )
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="cb", on_event=on_event)
    assert "message" in seen
    assert "system" in seen


def test_thought_events_when_enabled(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.agents = s.agents[:1]
    s.orchestration.enable_thought_phase = True
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1
    s.agents[0].log_thoughts = True

    backend = FakeLLMBackend(
        responses=['{"thought":"inner monologue","say":"spoken line","directed_at":null}'],
    )
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="th")
    events = list(iter_events_jsonl(tmp_path / "th" / "events.jsonl"))
    thoughts = [e for e in events if e.event_type == "thought"]
    assert len(thoughts) == 1
    assert thoughts[0].payload.get("text") == "inner monologue"
