"""End-to-end CLI, scenario loading, and latency benchmark verification tests."""

from __future__ import annotations

import json
from pathlib import Path

from src.cli import load_flow_configs, main
from src.mm_engine.benchmarks import run_benchmarks


def test_scenario_configs_load_and_validate() -> None:
    cfgs = load_flow_configs(Path("data/scenarios.json"))
    names = {c.name for c in cfgs}
    assert {
        "calm_mean_reverting",
        "toxic_sweep_storm",
        "latency_arbitrage_arena",
        "flash_crash_shock",
        "mixed_adversarial_tournament",
    }.issubset(names)


def test_latency_benchmark_submillisecond_p99() -> None:
    rep = run_benchmarks(num_ticks=2000, seed=42)
    assert rep.deterministic_replay_match is True
    assert rep.quote_p99_us < 1000.0  # strict sub-millisecond p99 target
    assert rep.quote_ticks_per_sec > 5000.0


def test_cli_run_all_and_json_export(tmp_path: Path) -> None:
    out_json = tmp_path / "report.json"
    exit_code = main(["run-all", "--ticks", "1000", "--seed", "42", "--json-out", str(out_json)])
    assert exit_code == 0
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "tournaments" in payload
    assert "stress" in payload
    assert "benchmark" in payload
    assert payload["benchmark"]["deterministic_replay_match"] is True
