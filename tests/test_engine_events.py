"""Engine event emission: parse errors, thoughts, max_rounds exit, on_event callback."""

from __future__ import annotations

from pathlib import Path

from agent_rpg.backends.fake import FakeLLMBackend
from agent_rpg.engine import SimulationEngine
from agent_rpg.loader import load_scenario
from agent_rpg.logging.jsonl import iter_events_jsonl
from agent_rpg.schemas.events import SimulationEvent


def test_parse_error_emits_error_event(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1
    bad = "not valid json at all"
    ok = '{"thought":"","say":"ok","directed_at":null}'
    backend = FakeLLMBackend(responses=[bad, ok])
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="pe")
    events = list(iter_events_jsonl(tmp_path / "pe" / "events.jsonl"))
    errors = [e for e in events if e.event_type == "error"]
    assert len(errors) == 1
    assert errors[0].payload.get("stage") == "parse"
    assert errors[0].payload.get("error")


def test_max_rounds_emits_simulation_end(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 2
    s.world.max_rounds = 2
    backend = FakeLLMBackend(
        responses=['{"thought":"","say":"ok","directed_at":null}'] * 10,
    )
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="mr")
    events = list(iter_events_jsonl(tmp_path / "mr" / "events.jsonl"))
    ends = [
        e
        for e in events
        if e.event_type == "system" and e.payload.get("message") == "simulation_end"
    ]
    assert len(ends) == 1
    assert ends[0].payload.get("reason") == "max_rounds"


def test_on_event_callback_receives_events(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1
    backend = FakeLLMBackend(
        responses=[
            '{"thought":"","say":"hi","directed_at":null}',
            '{"thought":"","say":"bye","directed_at":null}',
        ],
    )
    seen: list[SimulationEvent] = []

    def capture(ev: SimulationEvent) -> None:
        seen.append(ev)

    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="cb", on_event=capture)
    assert any(e.event_type == "message" for e in seen)
    assert any(
        e.event_type == "system" and e.payload.get("message") == "simulation_end" for e in seen
    )


def test_thought_phase_emits_thought_event(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = True
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1
    s.agents[0].log_thoughts = True
    backend = FakeLLMBackend(
        responses=[
            '{"thought":"planning move","say":"hello","directed_at":null}',
            '{"thought":"","say":"ack","directed_at":null}',
        ],
    )
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="th")
    events = list(iter_events_jsonl(tmp_path / "th" / "events.jsonl"))
    thoughts = [e for e in events if e.event_type == "thought"]
    assert len(thoughts) == 1
    assert thoughts[0].payload.get("text") == "planning move"
