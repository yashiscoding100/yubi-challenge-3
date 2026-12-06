"""Microsecond per-tick latency, throughput, and deterministic replay benchmarks."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from .agent import AdversarialMarketMaker, AgentConfig
from .arena import ArenaConfig, TournamentArena, build_default_tournament_agents
from .flows import FlowConfig, MarketFlowSimulator
from .types import MarketObservation


@dataclass(slots=True, frozen=True)
class BenchmarkReport:
    """Measured agent tick latency, arena throughput, and deterministic parity results."""

    num_ticks: int
    seed: int
    quote_p50_us: float
    quote_p95_us: float
    quote_p99_us: float
    quote_mean_us: float
    quote_ticks_per_sec: float
    arena_single_ticks_per_sec: float
    arena_tournament_ticks_per_sec: float
    deterministic_replay_match: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def run_benchmarks(num_ticks: int = 10_000, seed: int = 42) -> BenchmarkReport:
    """Profile per-tick quote latency (ns resolution), arena speed, and deterministic replay."""
    cfg = FlowConfig(name="latency_bench", seed=seed, total_ticks=num_ticks)
    sim = MarketFlowSimulator(cfg)
    agent = AdversarialMarketMaker(AgentConfig(name="AdversarialMM"))

    # Pre-build representative causal observations to isolate pure agent tick latency.
    observations: list[MarketObservation] = []
    mid = cfg.initial_price
    ts = cfg.tick_size
    for t in range(num_ticks):
        step = sim.step_tick(t)
        mid = step.latent_value
        mid_ticks = max(2, int(round(mid / ts)))
        buy_vol = sum(o.qty for o in step.orders if o.side.value == "BUY")
        sell_vol = sum(o.qty for o in step.orders if o.side.value == "SELL")
        inv = ((t % 17) - 8) * 2
        observations.append(
            MarketObservation(
                tick=t,
                total_ticks=num_ticks,
                tick_size=ts,
                best_bid_ticks=mid_ticks - 2,
                best_ask_ticks=mid_ticks + 2,
                best_bid_size=12,
                best_ask_size=12,
                mid_price=mid,
                spread_ticks=4,
                last_trade_price=mid,
                buy_volume_tick=buy_vol,
                sell_volume_tick=sell_vol,
                total_volume_tick=buy_vol + sell_vol,
                signed_volume_tick=buy_vol - sell_vol,
                inventory=inv,
                cash=100_000.0 - inv * mid,
                equity=100_000.0,
                own_fills_tick=(),
            )
        )

    # Warmup cache / Python bytecode
    agent.reset()
    for obs in observations[: min(200, num_ticks)]:
        agent.on_tick(obs)

    agent.reset()
    latencies_ns = np.empty(num_ticks, dtype=np.int64)
    t0_all = time.perf_counter_ns()
    for i, obs in enumerate(observations):
        t0 = time.perf_counter_ns()
        agent.on_tick(obs)
        t1 = time.perf_counter_ns()
        latencies_ns[i] = t1 - t0
    t1_all = time.perf_counter_ns()

    latencies_us = latencies_ns.astype(np.float64) / 1_000.0
    quote_total_s = max(1e-9, (t1_all - t0_all) / 1_000_000_000.0)

    # Full end-to-end single-agent & 4-agent tournament throughput
    arena = TournamentArena(ArenaConfig(record_history=False))
    bench_ticks = min(2500, num_ticks)
    flow_single = FlowConfig(name="arena_single", seed=seed, total_ticks=bench_ticks)

    t_s0 = time.perf_counter_ns()
    res1 = arena.run_single(AdversarialMarketMaker(), flow_single)
    t_s1 = time.perf_counter_ns()

    t_t0 = time.perf_counter_ns()
    tourney1 = arena.run_tournament(build_default_tournament_agents(), flow_single)
    t_t1 = time.perf_counter_ns()

    # Deterministic replay parity check
    res2 = arena.run_single(AdversarialMarketMaker(), flow_single)
    tourney2 = arena.run_tournament(build_default_tournament_agents(), flow_single)
    replay_ok = (
        res1.metrics == res2.metrics
        and tourney1.leaderboard == tourney2.leaderboard
        and res1.equity_curve == res2.equity_curve
    )

    single_s = max(1e-9, (t_s1 - t_s0) / 1_000_000_000.0)
    tourney_s = max(1e-9, (t_t1 - t_t0) / 1_000_000_000.0)

    return BenchmarkReport(
        num_ticks=num_ticks,
        seed=seed,
        quote_p50_us=round(float(np.percentile(latencies_us, 50)), 3),
        quote_p95_us=round(float(np.percentile(latencies_us, 95)), 3),
        quote_p99_us=round(float(np.percentile(latencies_us, 99)), 3),
        quote_mean_us=round(float(np.mean(latencies_us)), 3),
        quote_ticks_per_sec=round(num_ticks / quote_total_s, 1),
        arena_single_ticks_per_sec=round(bench_ticks / single_s, 1),
        arena_tournament_ticks_per_sec=round(bench_ticks / tourney_s, 1),
        deterministic_replay_match=replay_ok,
    )
