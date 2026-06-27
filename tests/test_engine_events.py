"""Engine event emission: parse errors, thoughts, max_rounds, on_event callback."""

from __future__ import annotations

from pathlib import Path

from agent_rpg.backends.fake import FakeLLMBackend
from agent_rpg.engine import SimulationEngine
from agent_rpg.loader import load_scenario
from agent_rpg.logging.jsonl import iter_events_jsonl


def test_parse_error_emits_error_event(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1

    ok = '{"thought":"","say":"ok","directed_at":null}'
    backend = FakeLLMBackend(responses=["not valid json", ok])
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="pe")
    events = iter_events_jsonl(tmp_path / "pe" / "events.jsonl")
    errors = [e for e in events if e.event_type == "error"]
    assert len(errors) == 1
    assert errors[0].payload["stage"] == "parse"
    assert errors[0].payload["error"]


def test_max_rounds_emits_simulation_end(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 2
    s.world.max_rounds = 2
    s.orchestration.stop_phrase = ""

    backend = FakeLLMBackend(
        responses=['{"thought":"","say":"ok","directed_at":null}'] * 10,
    )
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="mr")
    events = iter_events_jsonl(tmp_path / "mr" / "events.jsonl")
    ends = [
        e
        for e in events
        if e.event_type == "system" and e.payload.get("message") == "simulation_end"
    ]
    assert len(ends) == 1
    assert ends[0].payload["reason"] == "max_rounds"


def test_on_event_callback_receives_events(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1

    seen: list[str] = []

    def on_event(event) -> None:
        seen.append(event.event_type)

    backend = FakeLLMBackend(
        responses=[
            '{"thought":"","say":"hi","directed_at":null}',
            '{"thought":"","say":"bye","directed_at":null}',
        ],
    )
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="cb", on_event=on_event)
    assert "system" in seen
    assert "message" in seen


def test_thought_event_when_enabled(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = True
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1
    s.agents[0].log_thoughts = True

    backend = FakeLLMBackend(
        responses=[
            '{"thought":"planning","say":"hello","directed_at":null}',
            '{"thought":"","say":"world","directed_at":null}',
        ],
    )
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="th")
    events = iter_events_jsonl(tmp_path / "th" / "events.jsonl")
    thoughts = [e for e in events if e.event_type == "thought"]
    assert len(thoughts) == 1
    assert thoughts[0].payload["text"] == "planning"
