"""Mandatory invariant verification tests (INV-1 through INV-6)."""

from __future__ import annotations

import copy
import math
from pathlib import Path

from src.cli import run_stress_suite
from src.mm_engine.agent import (
    AdversarialMarketMaker,
    AgentConfig,
    InventorySkewMM,
    NaiveFixedSpreadMM,
    UnfilteredAvellanedaStoikovMM,
)
from src.mm_engine.arena import ArenaConfig, TournamentArena, build_default_tournament_agents
from src.mm_engine.flows import ExogenousOrderIntent, FlowConfig, MarketFlowSimulator, TickFlowStep
from src.mm_engine.types import MarketObservation, Regime, Side, ticks_to_price


def test_inv1_accounting_conservation(arena: TournamentArena, toxic_flow_config: FlowConfig) -> None:
    """INV-1: Cash + Inventory * Mid == Total Equity, zero phantom PnL or double-fills."""
    agents = build_default_tournament_agents(max_inventory=40, base_quote_size=6)
    res = arena.run_tournament(agents, toxic_flow_config)

    # 1. Closed-system cash and inventory conservation across all participants + fee vault
    cash_delta = (
        res.total_final_system_cash + res.exchange_fee_vault - res.total_initial_system_cash
    )
    assert math.isclose(cash_delta, 0.0, abs_tol=1e-5)
    assert res.net_system_inventory == 0

    # 2. Unique trade IDs and positive quantities (no double-fill duplicates)
    seen_trade_ids = {tr.trade_id for tr in res.trades}
    assert len(seen_trade_ids) == len(res.trades)
    for tr in res.trades:
        assert tr.qty > 0
        assert tr.price > 0.0

    # 3. Per-agent cash + inventory * mid == final equity AND fill-by-fill cash/inv reconciliation
    final_mid = res.mid_series[-1]
    for m in res.leaderboard:
        expected_eq = m.final_cash + m.final_inventory * final_mid
        assert math.isclose(expected_eq, m.final_equity, abs_tol=1e-4)

        reconstructed_cash = m.initial_cash
        reconstructed_inv = 0
        for tr in res.trades:
            if tr.maker_id == m.agent_name:
                if tr.aggressor_side is Side.SELL:
                    reconstructed_inv += tr.qty
                    reconstructed_cash -= tr.qty * tr.price + tr.maker_fee
                else:
                    reconstructed_inv -= tr.qty
                    reconstructed_cash += tr.qty * tr.price - tr.maker_fee
            elif tr.taker_id == m.agent_name:
                if tr.aggressor_side is Side.BUY:
                    reconstructed_inv += tr.qty
                    reconstructed_cash -= tr.qty * tr.price + tr.taker_fee
                else:
                    reconstructed_inv -= tr.qty
                    reconstructed_cash += tr.qty * tr.price - tr.taker_fee

        assert reconstructed_inv == m.final_inventory
        assert math.isclose(reconstructed_cash, m.final_cash, abs_tol=1e-4)


def test_inv2_no_self_crossing_and_valid_quotes(arena: TournamentArena, toxic_flow_config: FlowConfig) -> None:
    """INV-2: bid_price < ask_price whenever both quoted; finite positive ticks & sizes."""
    agents = build_default_tournament_agents(max_inventory=40)
    res = arena.run_tournament(agents, toxic_flow_config)

    for agent_name, dec_list in res.decisions.items():
        assert len(dec_list) == toxic_flow_config.total_ticks
        for dec in dec_list:
            assert math.isfinite(dec.vpin_estimate)
            assert math.isfinite(dec.ofi_signal)
            assert math.isfinite(dec.volatility_estimate)
            assert dec.bid_size >= 0
            assert dec.ask_size >= 0
            if dec.bid_ticks is not None:
                assert dec.bid_ticks > 0
                assert dec.bid_size > 0
                assert math.isfinite(ticks_to_price(dec.bid_ticks, toxic_flow_config.tick_size))
            if dec.ask_ticks is not None:
                assert dec.ask_ticks > 0
                assert dec.ask_size > 0
                assert math.isfinite(ticks_to_price(dec.ask_ticks, toxic_flow_config.tick_size))
            if dec.bid_ticks is not None and dec.ask_ticks is not None:
                assert dec.bid_ticks < dec.ask_ticks, (
                    f"{agent_name} crossed quotes: bid={dec.bid_ticks}, ask={dec.ask_ticks}"
                )

    # Also test degenerate tight/low-price MarketObservation inputs directly
    ag = AdversarialMarketMaker(AgentConfig(max_inventory=20))
    for bad_mid, bb, ba in [(0.02, 1, 2), (100.0, 10000, 10001), (100.0, None, None)]:
        obs = MarketObservation(
            tick=1,
            total_ticks=100,
            tick_size=0.01,
            best_bid_ticks=bb,
            best_ask_ticks=ba,
            best_bid_size=10,
            best_ask_size=10,
            mid_price=bad_mid,
            spread_ticks=1,
            last_trade_price=bad_mid,
            buy_volume_tick=5,
            sell_volume_tick=5,
            total_volume_tick=10,
            signed_volume_tick=0,
            inventory=0,
            cash=100_000.0,
            equity=100_000.0,
        )
        dec = ag.on_tick(obs)
        if dec.bid_ticks is not None and dec.ask_ticks is not None:
            assert dec.bid_ticks < dec.ask_ticks


def test_inv3_strict_inventory_bounds_under_one_sided_sweep_storm(arena: TournamentArena) -> None:
    """INV-3: |inventory| <= max_inventory even under 100% one-sided toxic sweep storms."""
    q_max = 25
    total_ticks = 250

    for sweep_side in (Side.SELL, Side.BUY):
        steps: list[TickFlowStep] = []
        for t in range(total_ticks):
            orders = tuple(
                ExogenousOrderIntent(
                    owner_id="__toxic_sweeper__",
                    side=sweep_side,
                    qty=20,
                    limit_price_ticks=None,
                    flow_tag="storm",
                )
                for _ in range(3)
            )
            steps.append(
                TickFlowStep(
                    tick=t,
                    regime=Regime.TOXIC_SWEEP,
                    latent_value=100.0,
                    bg_reference_ticks=10000,
                    orders=orders,
                )
            )

        for cls in (
            AdversarialMarketMaker,
            UnfilteredAvellanedaStoikovMM,
            InventorySkewMM,
            NaiveFixedSpreadMM,
        ):
            ag = cls(AgentConfig(name=cls.__name__, max_inventory=q_max, base_quote_size=8))
            res = arena.run_single(ag, FlowConfig(name="storm", total_ticks=total_ticks), external_flow_steps=steps)
            assert all(abs(q) <= q_max for q in res.inventory_series), (
                f"{cls.__name__} breached max_inventory={q_max} on {sweep_side.value} storm"
            )
            assert res.metrics.max_abs_inventory_seen <= q_max


def test_inv4_causal_zero_lookahead(arena: TournamentArena) -> None:
    """INV-4: Agent output at tick t is invariant to arbitrary future mutations at ticks > t."""
    total_ticks = 180
    cutoff = 90
    base_cfg = FlowConfig(name="causal_base", seed=99, total_ticks=total_ticks)
    sim = MarketFlowSimulator(base_cfg)
    steps_a = [sim.step_tick(t) for t in range(total_ticks)]
    steps_b = copy.deepcopy(steps_a)

    # Mutate every tick > cutoff wildly in steps_b (massive crash + extreme one-sided flow)
    for t in range(cutoff + 1, total_ticks):
        steps_b[t] = TickFlowStep(
            tick=t,
            regime=Regime.FLASH_CRASH,
            latent_value=55.0,
            bg_reference_ticks=5500,
            orders=(
                ExogenousOrderIntent(
                    owner_id="__crash_sweeper__",
                    side=Side.SELL,
                    qty=80,
                    limit_price_ticks=None,
                    flow_tag="future_mutation",
                ),
            ),
        )

    res_a = arena.run_single(AdversarialMarketMaker(), base_cfg, external_flow_steps=steps_a)
    res_b = arena.run_single(AdversarialMarketMaker(), base_cfg, external_flow_steps=steps_b)

    for t in range(cutoff + 1):
        assert res_a.decisions[t] == res_b.decisions[t], f"Lookahead leak detected at tick {t}"
        assert res_a.equity_curve[t] == res_b.equity_curve[t]
        assert res_a.inventory_series[t] == res_b.inventory_series[t]

    # Future ticks > cutoff must genuinely diverge once the mutated shock arrives
    assert res_a.equity_curve[-1] != res_b.equity_curve[-1]


def test_inv5_deterministic_replay(arena: TournamentArena, toxic_flow_config: FlowConfig) -> None:
    """INV-5: Fixed seed yields bit-for-bit identical fills, PnL, and leaderboard rankings."""
    res1 = arena.run_tournament(build_default_tournament_agents(), toxic_flow_config)
    res2 = arena.run_tournament(build_default_tournament_agents(), toxic_flow_config)

    assert res1.leaderboard == res2.leaderboard
    assert res1.equity_curves == res2.equity_curves
    assert res1.inventory_series == res2.inventory_series
    assert res1.decisions == res2.decisions
    assert res1.trades == res2.trades

    # Confirm different seed yields a distinct trajectory
    other_cfg = copy.copy(toxic_flow_config)
    other_cfg.seed = toxic_flow_config.seed + 1
    res3 = arena.run_tournament(build_default_tournament_agents(), other_cfg)
    assert res1.mid_series != res3.mid_series


def test_inv6_adversarial_outperformance() -> None:
    """INV-6: Out-of-sample toxic regimes show superior Sharpe, PnL/MaxDD, and lower AS loss."""
    stress_path = Path("data/tournament_stress.json")
    report = run_stress_suite(stress_path)
    by_name = {row["agent_name"]: row for row in report["aggregate_leaderboard"]}

    adv = by_name["AdversarialMM"]
    for baseline_name in ("NaiveFixedSpreadMM", "InventorySkewMM", "UnfilteredAS_MM"):
        base = by_name[baseline_name]
        assert adv["sharpe_ratio"] > base["sharpe_ratio"], (
            f"Expected AdversarialMM Sharpe ({adv['sharpe_ratio']}) > {baseline_name} ({base['sharpe_ratio']})"
        )
        assert adv["pnl_to_max_dd"] > base["pnl_to_max_dd"], (
            f"Expected AdversarialMM PnL/MaxDD ({adv['pnl_to_max_dd']}) > {baseline_name} ({base['pnl_to_max_dd']})"
        )
        assert adv["adverse_selection_loss_rate"] < base["adverse_selection_loss_rate"], (
            f"Expected AdversarialMM AS loss ({adv['adverse_selection_loss_rate']}) < "
            f"{baseline_name} ({base['adverse_selection_loss_rate']})"
        )
    assert adv["net_pnl"] > 0.0
