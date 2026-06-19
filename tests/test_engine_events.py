"""Engine event emission: parse errors, thoughts, max_rounds, on_event callback."""

from __future__ import annotations

from pathlib import Path

from agent_rpg.backends.fake import FakeLLMBackend
from agent_rpg.engine import SimulationEngine
from agent_rpg.loader import load_scenario
from agent_rpg.logging.jsonl import iter_events_jsonl


def test_engine_emits_parse_error_event(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1

    def fac(i: int, _m: list[dict[str, str]]) -> str:
        if i == 0:
            return "not valid json at all"
        return '{"thought":"","say":"ok","directed_at":null}'

    backend = FakeLLMBackend(factory=fac)
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="pe")
    events = iter_events_jsonl(tmp_path / "pe" / "events.jsonl")
    errors = [e for e in events if e.event_type == "error"]
    assert len(errors) == 1
    assert errors[0].payload.get("stage") == "parse"
    assert errors[0].payload.get("error") == "invalid_json"


def test_engine_ends_on_max_rounds(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.stop_phrase = None
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 2
    s.world.max_rounds = 2

    def fac(_i: int, _m: list[dict[str, str]]) -> str:
        return '{"thought":"","say":"continue","directed_at":null}'

    backend = FakeLLMBackend(factory=fac)
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="mr")
    events = iter_events_jsonl(tmp_path / "mr" / "events.jsonl")
    end = [e for e in events if e.event_type == "system" and e.payload.get("reason") == "max_rounds"]
    assert len(end) == 1


def test_engine_on_event_callback_receives_events(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.orchestration.enable_thought_phase = False
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1
    seen: list[str] = []

    def fac(_i: int, _m: list[dict[str, str]]) -> str:
        return '{"thought":"","say":"hi","directed_at":null}'

    backend = FakeLLMBackend(factory=fac)
    SimulationEngine(s).run(
        backend,
        output_dir=tmp_path,
        run_id="cb",
        on_event=lambda ev: seen.append(ev.event_type),
    )
    assert "message" in seen
    assert "system" in seen


def test_engine_emits_thought_when_enabled(tmp_path: Path) -> None:
    s = load_scenario("examples/scenarios/minimal.yaml")
    s.agents = s.agents[:1]
    s.orchestration.enable_thought_phase = True
    s.orchestration.max_rounds = 1
    s.world.max_rounds = 1

    def fac(_i: int, _m: list[dict[str, str]]) -> str:
        return '{"thought":"planning","say":"spoken line","directed_at":null}'

    backend = FakeLLMBackend(factory=fac)
    SimulationEngine(s).run(backend, output_dir=tmp_path, run_id="th")
    events = iter_events_jsonl(tmp_path / "th" / "events.jsonl")
    thoughts = [e for e in events if e.event_type == "thought"]
    assert len(thoughts) == 1
    assert thoughts[0].payload.get("text") == "planning"
