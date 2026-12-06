"""Adversarial stress, toxicity detector, and circuit-breaker edge-case tests."""

from __future__ import annotations

from src.mm_engine.agent import AdversarialMarketMaker, AgentConfig, NaiveFixedSpreadMM
from src.mm_engine.arena import ArenaConfig, TournamentArena
from src.mm_engine.flows import FlowConfig
from src.mm_engine.types import MarketObservation, Regime


def _obs(
    tick: int,
    mid: float,
    buy_vol: int,
    sell_vol: int,
    *,
    inv: int = 0,
    equity: float = 100_000.0,
    bb_sz: int = 12,
    ba_sz: int = 12,
) -> MarketObservation:
    mid_ticks = max(2, int(round(mid / 0.01)))
    return MarketObservation(
        tick=tick,
        total_ticks=500,
        tick_size=0.01,
        best_bid_ticks=mid_ticks - 1,
        best_ask_ticks=mid_ticks + 1,
        best_bid_size=bb_sz,
        best_ask_size=ba_sz,
        mid_price=mid,
        spread_ticks=2,
        last_trade_price=mid,
        buy_volume_tick=buy_vol,
        sell_volume_tick=sell_vol,
        total_volume_tick=buy_vol + sell_vol,
        signed_volume_tick=buy_vol - sell_vol,
        inventory=inv,
        cash=equity - inv * mid,
        equity=equity,
    )


def test_asymmetric_toxicity_widens_toxic_side_and_fades_size() -> None:
    ag = AdversarialMarketMaker(AgentConfig(max_inventory=50, base_quote_size=8))

    # Warm up in calm two-sided flow
    calm_dec = None
    for t in range(30):
        calm_dec = ag.on_tick(_obs(t, 100.0 + (0.01 if t % 2 == 0 else -0.01), 6, 6))
    assert calm_dec is not None
    assert calm_dec.bid_ticks is not None and calm_dec.ask_ticks is not None
    calm_spread = calm_dec.ask_ticks - calm_dec.bid_ticks

    # Stage 1: Moderate toxic sell pressure -> asymmetric spread widening & size fade
    mod_dec = None
    for t in range(30, 36):
        mod_dec = ag.on_tick(
            _obs(t, 100.0 - 0.03 * (t - 29), buy_vol=4, sell_vol=14, bb_sz=5, ba_sz=18)
        )
    assert mod_dec is not None
    assert mod_dec.vpin_estimate > calm_dec.vpin_estimate
    assert mod_dec.ofi_signal < -0.20
    assert mod_dec.bid_ticks is not None and mod_dec.ask_ticks is not None
    mod_spread = mod_dec.ask_ticks - mod_dec.bid_ticks
    assert mod_spread > calm_spread
    assert mod_dec.bid_size < 8

    # Stage 2: Extreme one-sided sell storm -> toxic bid quote pulled completely while ask remains
    storm_dec = None
    for t in range(36, 48):
        storm_dec = ag.on_tick(
            _obs(t, 99.82 - 0.05 * (t - 35), buy_vol=0, sell_vol=28, bb_sz=3, ba_sz=25)
        )
    assert storm_dec is not None
    assert storm_dec.bid_size == 0 and storm_dec.bid_ticks is None
    assert storm_dec.ask_ticks is not None and storm_dec.ask_size > 0


def test_drawdown_circuit_breaker_halts_risk_accumulation() -> None:
    ag = AdversarialMarketMaker(
        AgentConfig(max_inventory=50, base_quote_size=8, max_drawdown_pct=0.02)
    )
    # Initial peak equity = 100,000
    d0 = ag.on_tick(_obs(0, 100.0, 5, 5, inv=15, equity=100_000.0))
    assert not d0.circuit_breaker_active

    # 3% drawdown (> 2% max_drawdown_pct) with positive long inventory: must zero bid_size!
    d1 = ag.on_tick(_obs(1, 98.0, 0, 20, inv=15, equity=97_000.0))
    assert d1.circuit_breaker_active is True
    assert d1.bid_size == 0
    assert d1.ask_size > 0  # only unwinding allowed

    # Once flat under active drawdown breach, both sides stop quoting
    d2 = ag.on_tick(_obs(2, 97.5, 0, 10, inv=0, equity=97_000.0))
    assert d2.circuit_breaker_active is True
    assert d2.bid_size == 0
    assert d2.ask_size == 0


def test_flash_crash_regime_survival() -> None:
    arena = TournamentArena(ArenaConfig(record_history=False))
    cfg = FlowConfig(
        name="flash_stress",
        seed=314,
        total_ticks=800,
        initial_regime=Regime.CALM,
        regime_schedule=[(0.0, "CALM"), (0.25, "FLASH_CRASH"), (0.55, "CALM")],
        sweep_burst_qty=14,
        sniper_max_qty=15,
    )
    ag = AdversarialMarketMaker(AgentConfig(max_inventory=40, max_drawdown_pct=0.03))
    res = arena.run_single(ag, cfg)
    assert res.metrics.max_abs_inventory_seen <= 40
    assert res.metrics.max_drawdown_pct < 3.5


def test_decoupled_external_harness_interface() -> None:
    """External harnesses can feed plain dict order-book states and unpack 4-tuples."""
    ag = AdversarialMarketMaker(AgentConfig(max_inventory=40, base_quote_size=5))
    ext_state = {
        "tick": 0,
        "total_ticks": 500,
        "tick_size": 0.05,
        "best_bid": 250.00,
        "best_ask": 250.10,
        "best_bid_size": 20,
        "best_ask_size": 20,
        "buy_volume": 8,
        "sell_volume": 8,
        "inventory": 0,
        "cash": 100_000.0,
    }
    bid_px, bid_sz, ask_px, ask_sz = ag.on_tick(ext_state)
    assert bid_px is not None and ask_px is not None
    assert bid_px < ask_px
    assert 0 < bid_sz <= 40 and 0 < ask_sz <= 40

    q_tuple = ag.quote(
        {
            "tick": 1,
            "tick_size": 0.05,
            "best_bid": 250.05,
            "best_ask": 250.15,
            "buy_volume": 12,
            "sell_volume": 4,
            "inventory": 10,
            "cash": 97_500.0,
        }
    )
    assert len(q_tuple) == 4
    assert q_tuple[0] < q_tuple[2]


def test_winners_curse_survival_against_tight_rival_mm() -> None:
    """Survive Winner's Curse when pitted against an aggressive 1-tick tight rival MM."""
    arena = TournamentArena(ArenaConfig(record_history=False))
    cfg = FlowConfig(
        name="winners_curse",
        seed=88,
        total_ticks=1500,
        regime_schedule=[
            (0.0, "CALM"),
            (0.25, "TOXIC_SWEEP"),
            (0.55, "CALM"),
            (0.75, "LATENCY_ARB"),
        ],
        sweep_burst_qty=12,
        sniper_max_qty=14,
    )
    adv = AdversarialMarketMaker(AgentConfig(name="AdversarialMM", max_inventory=50))
    tight_rival = NaiveFixedSpreadMM(
        AgentConfig(name="Tight1TickRival", max_inventory=50, naive_half_spread_ticks=1)
    )
    res = arena.run_tournament([adv, tight_rival], cfg)
    m_adv = res.by_name("AdversarialMM")
    m_rival = res.by_name("Tight1TickRival")

    assert m_adv.sharpe_ratio > m_rival.sharpe_ratio
    assert m_adv.net_pnl > m_rival.net_pnl
    assert m_adv.max_drawdown < m_rival.max_drawdown
    assert m_adv.adverse_selection_loss_rate < m_rival.adverse_selection_loss_rate


def test_online_scale_invariance_without_hardcoding() -> None:
    """Agent adapts online to 10x price/tick scale and 10x venue volume without tuning."""
    arena = TournamentArena(ArenaConfig(initial_cash=1_000_000.0, record_history=False))
    cfg = FlowConfig(
        name="scaled_10x",
        seed=123,
        total_ticks=1000,
        initial_price=1000.0,
        tick_size=0.10,
        noise_arrival_rate=3.0,
        noise_size_min=10,
        noise_size_max=50,
        sniper_max_qty=120,
        sweep_burst_qty=100,
        bg_lp_level_size=180,
        regime_schedule=[(0.0, "CALM"), (0.30, "TOXIC_SWEEP"), (0.70, "CALM")],
    )
    adv = AdversarialMarketMaker(AgentConfig(name="Adversarial10x", max_inventory=500, base_quote_size=60))
    naive = NaiveFixedSpreadMM(AgentConfig(name="Naive10x", max_inventory=500, base_quote_size=60))
    res = arena.run_tournament([adv, naive], cfg)
    assert res.by_name("Adversarial10x").sharpe_ratio > res.by_name("Naive10x").sharpe_ratio
    assert res.by_name("Adversarial10x").max_abs_inventory_seen <= 500
