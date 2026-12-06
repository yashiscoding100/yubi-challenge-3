"""Headless CLI for running tournaments, adversarial stress tests, and latency benchmarks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .mm_engine.arena import ArenaConfig, TournamentArena, build_default_tournament_agents
from .mm_engine.benchmarks import run_benchmarks
from .mm_engine.flows import FlowConfig
from .mm_engine.metrics import AgentMetrics, format_leaderboard_table
from .mm_engine.types import Regime

DEFAULT_SCENARIOS_PATH = Path("data/scenarios.json")
DEFAULT_STRESS_PATH = Path("data/tournament_stress.json")


def load_flow_configs(path: Path) -> list[FlowConfig]:
    """Load parameterized scenario configurations from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    configs: list[FlowConfig] = []
    for entry in payload["scenarios"]:
        schedule = entry.get("regime_schedule")
        parsed_schedule = [(float(frac), str(reg)) for frac, reg in schedule] if schedule else None
        configs.append(
            FlowConfig(
                name=entry["name"],
                seed=int(entry.get("seed", 42)),
                total_ticks=int(entry.get("total_ticks", 2000)),
                initial_price=float(entry.get("initial_price", 100.0)),
                tick_size=float(entry.get("tick_size", 0.01)),
                maker_fee_bps=float(entry.get("maker_fee_bps", -0.5)),
                taker_fee_bps=float(entry.get("taker_fee_bps", 2.0)),
                initial_regime=Regime(entry.get("initial_regime", "CALM")),
                calm_sigma_ticks=float(entry.get("calm_sigma_ticks", 1.4)),
                trending_sigma_ticks=float(entry.get("trending_sigma_ticks", 2.2)),
                toxic_sigma_ticks=float(entry.get("toxic_sigma_ticks", 3.2)),
                latency_arb_sigma_ticks=float(entry.get("latency_arb_sigma_ticks", 2.6)),
                flash_crash_sigma_ticks=float(entry.get("flash_crash_sigma_ticks", 5.5)),
                noise_arrival_rate=float(entry.get("noise_arrival_rate", 3.2)),
                sniper_enabled=bool(entry.get("sniper_enabled", True)),
                sniper_edge_ticks=float(entry.get("sniper_edge_ticks", 1.4)),
                sniper_max_qty=int(entry.get("sniper_max_qty", 12)),
                sweep_burst_qty=int(entry.get("sweep_burst_qty", 10)),
                regime_schedule=parsed_schedule,
            )
        )
    return configs


def run_stress_suite(stress_path: Path) -> dict:
    """Run multi-seed out-of-sample adversarial stress evaluation."""
    payload = json.loads(stress_path.read_text(encoding="utf-8"))
    seeds: list[int] = [int(s) for s in payload["seeds"]]
    base_entries = load_flow_configs(stress_path)
    arena = TournamentArena(ArenaConfig(record_history=False))

    agg: dict[str, dict[str, list[float]]] = {}
    per_run: list[dict] = []

    for base_cfg in base_entries:
        for seed in seeds:
            cfg = FlowConfig(
                name=f"{base_cfg.name}_s{seed}",
                seed=seed,
                total_ticks=base_cfg.total_ticks,
                initial_price=base_cfg.initial_price,
                tick_size=base_cfg.tick_size,
                maker_fee_bps=base_cfg.maker_fee_bps,
                taker_fee_bps=base_cfg.taker_fee_bps,
                initial_regime=base_cfg.initial_regime,
                calm_sigma_ticks=base_cfg.calm_sigma_ticks,
                trending_sigma_ticks=base_cfg.trending_sigma_ticks,
                toxic_sigma_ticks=base_cfg.toxic_sigma_ticks,
                latency_arb_sigma_ticks=base_cfg.latency_arb_sigma_ticks,
                flash_crash_sigma_ticks=base_cfg.flash_crash_sigma_ticks,
                noise_arrival_rate=base_cfg.noise_arrival_rate,
                sniper_enabled=base_cfg.sniper_enabled,
                sniper_edge_ticks=base_cfg.sniper_edge_ticks,
                sniper_max_qty=base_cfg.sniper_max_qty,
                sweep_burst_qty=base_cfg.sweep_burst_qty,
                regime_schedule=base_cfg.regime_schedule,
            )
            res = arena.run_tournament(build_default_tournament_agents(), cfg)
            per_run.append(
                {
                    "scenario": base_cfg.name,
                    "seed": seed,
                    "leaderboard": [m.to_dict() for m in res.leaderboard],
                }
            )
            for m in res.leaderboard:
                bucket = agg.setdefault(
                    m.agent_name,
                    {
                        "net_pnl": [],
                        "sharpe_ratio": [],
                        "sortino_ratio": [],
                        "max_drawdown": [],
                        "pnl_to_max_dd": [],
                        "adverse_selection_loss_rate": [],
                        "fill_rate": [],
                        "inventory_turnover": [],
                        "max_abs_inventory_seen": [],
                    },
                )
                bucket["net_pnl"].append(m.net_pnl)
                bucket["sharpe_ratio"].append(m.sharpe_ratio)
                bucket["sortino_ratio"].append(m.sortino_ratio)
                bucket["max_drawdown"].append(m.max_drawdown)
                bucket["pnl_to_max_dd"].append(m.pnl_to_max_dd)
                bucket["adverse_selection_loss_rate"].append(m.adverse_selection_loss_rate)
                bucket["fill_rate"].append(m.fill_rate)
                bucket["inventory_turnover"].append(m.inventory_turnover)
                bucket["max_abs_inventory_seen"].append(float(m.max_abs_inventory_seen))

    summary: list[AgentMetrics] = []
    for agent_name, stats in agg.items():
        n = len(stats["net_pnl"])
        mean = lambda key: sum(stats[key]) / max(1, n)
        summary.append(
            AgentMetrics(
                agent_name=agent_name,
                initial_cash=100_000.0,
                final_cash=100_000.0 + mean("net_pnl"),
                final_inventory=0,
                final_equity=100_000.0 + mean("net_pnl"),
                net_pnl=round(mean("net_pnl"), 4),
                sharpe_ratio=round(mean("sharpe_ratio"), 4),
                sortino_ratio=round(mean("sortino_ratio"), 4),
                max_drawdown=round(mean("max_drawdown"), 4),
                max_drawdown_pct=round(mean("max_drawdown") / 1000.0, 4),
                pnl_to_max_dd=round(mean("pnl_to_max_dd"), 4),
                inventory_turnover=round(mean("inventory_turnover"), 3),
                total_filled_qty=0,
                total_quoted_qty=0,
                fill_rate=round(mean("fill_rate"), 4),
                num_fills=0,
                adverse_selection_loss_rate=round(mean("adverse_selection_loss_rate"), 4),
                mean_markout_bps=0.0,
                net_fees_paid=0.0,
                max_abs_inventory_seen=int(math.ceil(max(stats["max_abs_inventory_seen"]))),
                circuit_breaker_ticks=0,
            )
        )
    summary.sort(key=lambda m: (m.sharpe_ratio, m.net_pnl), reverse=True)
    return {
        "num_runs": len(per_run),
        "seeds": seeds,
        "aggregate_leaderboard": [m.to_dict() for m in summary],
        "table": format_leaderboard_table(summary),
        "runs": per_run,
    }


def _cmd_tournament(args: argparse.Namespace) -> dict:
    configs = load_flow_configs(Path(args.config))
    arena = TournamentArena(ArenaConfig(record_history=False))
    selected = [c for c in configs if args.scenario is None or c.name == args.scenario]
    if not selected:
        raise ValueError(f"Scenario {args.scenario!r} not found in {args.config}")

    results_out: list[dict] = []
    for cfg in selected:
        if args.seed is not None:
            cfg.seed = args.seed
        res = arena.run_tournament(build_default_tournament_agents(), cfg)
        print(f"\n=== Tournament Scenario: {cfg.name} (seed={cfg.seed}, ticks={cfg.total_ticks}) ===")
        print(format_leaderboard_table(res.leaderboard))
        results_out.append(
            {
                "scenario": cfg.name,
                "seed": cfg.seed,
                "ticks": cfg.total_ticks,
                "leaderboard": [m.to_dict() for m in res.leaderboard],
                "conservation_cash_delta": round(
                    res.total_final_system_cash + res.exchange_fee_vault - res.total_initial_system_cash,
                    8,
                ),
                "net_system_inventory": res.net_system_inventory,
            }
        )
    return {"tournaments": results_out}


def _cmd_stress(args: argparse.Namespace) -> dict:
    report = run_stress_suite(Path(args.config))
    print(f"\n=== Multi-Seed Adversarial Stress Suite ({report['num_runs']} out-of-sample runs) ===")
    print(report["table"])
    return report


def _cmd_bench(args: argparse.Namespace) -> dict:
    rep = run_benchmarks(num_ticks=args.ticks, seed=args.seed)
    print("\n=== Latency & Throughput Benchmark ===")
    print(
        f"Ticks: {rep.num_ticks} | p50: {rep.quote_p50_us:.2f} us | "
        f"p95: {rep.quote_p95_us:.2f} us | p99: {rep.quote_p99_us:.2f} us | "
        f"mean: {rep.quote_mean_us:.2f} us"
    )
    print(
        f"Throughput -> Agent: {rep.quote_ticks_per_sec:,.0f} ticks/s | "
        f"Single Arena: {rep.arena_single_ticks_per_sec:,.0f} ticks/s | "
        f"4-Agent Tournament: {rep.arena_tournament_ticks_per_sec:,.0f} ticks/s"
    )
    print(f"Deterministic Replay Parity: {'PASS' if rep.deterministic_replay_match else 'FAIL'}")
    return {"benchmark": rep.to_dict()}


def _cmd_run_all(args: argparse.Namespace) -> dict:
    t_out = _cmd_tournament(
        argparse.Namespace(config=str(DEFAULT_SCENARIOS_PATH), scenario=None, seed=None)
    )
    s_out = _cmd_stress(argparse.Namespace(config=str(DEFAULT_STRESS_PATH)))
    b_out = _cmd_bench(argparse.Namespace(ticks=args.ticks, seed=args.seed))
    combined = {**t_out, "stress": s_out, **b_out}
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
        print(f"\nWrote JSON summary report to {out_path}")
    return combined


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mm-arena",
        description="Adversarial Market-Making Agent & Shared-LOB Tournament CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_all = sub.add_parser("run-all", help="Run scenarios, stress suite, and latency benchmarks")
    p_all.add_argument("--ticks", type=int, default=10_000, help="Ticks for latency benchmark")
    p_all.add_argument("--seed", type=int, default=42, help="Seed for latency benchmark")
    p_all.add_argument("--json-out", type=str, default=None, help="Optional JSON output path")

    p_tour = sub.add_parser("tournament", help="Run head-to-head shared-LOB tournament scenarios")
    p_tour.add_argument("--config", type=str, default=str(DEFAULT_SCENARIOS_PATH))
    p_tour.add_argument("--scenario", type=str, default=None)
    p_tour.add_argument("--seed", type=int, default=None)

    p_stress = sub.add_parser("stress", help="Run multi-seed out-of-sample adversarial stress suite")
    p_stress.add_argument("--config", type=str, default=str(DEFAULT_STRESS_PATH))

    p_bench = sub.add_parser("bench", help="Run latency, throughput, and replay determinism benchmark")
    p_bench.add_argument("--ticks", type=int, default=10_000)
    p_bench.add_argument("--seed", type=int, default=42)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run-all":
        _cmd_run_all(args)
    elif args.command == "tournament":
        _cmd_tournament(args)
    elif args.command == "stress":
        _cmd_stress(args)
    elif args.command == "bench":
        _cmd_bench(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
