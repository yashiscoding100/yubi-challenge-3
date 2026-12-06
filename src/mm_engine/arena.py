"""Single-agent simulation arena and shared-LOB head-to-head tournament engine."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

from .agent import (
    AdversarialMarketMaker,
    AgentConfig,
    BaseMarketMaker,
    InventorySkewMM,
    NaiveFixedSpreadMM,
    UnfilteredAvellanedaStoikovMM,
)
from .flows import FlowConfig, MarketFlowSimulator
from .lob import LimitOrderBook
from .metrics import AgentMetrics, compute_agent_metrics
from .types import AccountState, MarketObservation, QuoteDecision, Side, Trade, price_to_ticks


@dataclass(slots=True)
class ArenaConfig:
    """Execution parameters for single-agent and tournament simulations."""

    initial_cash: float = 100_000.0
    exogenous_initial_cash: float = 10_000_000.0
    retail_order_ttl: int = 8
    markout_horizon_ticks: int = 5
    record_history: bool = True


@dataclass(slots=True)
class SimulationResult:
    """Complete audit record for a single-agent simulation run."""

    scenario_name: str
    seed: int
    metrics: AgentMetrics
    equity_curve: list[float]
    mid_series: list[float]
    inventory_series: list[int]
    decisions: list[QuoteDecision]
    trades: list[Trade]
    total_initial_system_cash: float
    total_final_system_cash: float
    exchange_fee_vault: float
    net_system_inventory: int


@dataclass(slots=True)
class TournamentResult:
    """Complete audit record for a multi-agent shared-LOB tournament run."""

    scenario_name: str
    seed: int
    leaderboard: list[AgentMetrics]
    equity_curves: dict[str, list[float]]
    inventory_series: dict[str, list[int]]
    mid_series: list[float]
    decisions: dict[str, list[QuoteDecision]]
    trades: list[Trade]
    total_initial_system_cash: float
    total_final_system_cash: float
    exchange_fee_vault: float
    net_system_inventory: int

    def by_name(self, name: str) -> AgentMetrics:
        for m in self.leaderboard:
            if m.agent_name == name:
                return m
        raise KeyError(f"Unknown agent {name!r} in tournament result")


@dataclass(slots=True)
class _ParticipantSlot:
    agent: BaseMarketMaker
    account: AccountState
    resting_order_ids: list[int] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    inventory_series: list[int] = field(default_factory=list)
    decisions: list[QuoteDecision] = field(default_factory=list)
    fills_this_tick: list[Trade] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    total_quoted_qty: int = 0
    max_abs_inv: int = 0
    cb_ticks: int = 0


def build_default_tournament_agents(
    *,
    max_inventory: int = 50,
    base_quote_size: int = 6,
    max_drawdown_pct: float = 0.035,
) -> list[BaseMarketMaker]:
    """Instantiate the four competing market makers with identical physical limits."""
    return [
        AdversarialMarketMaker(
            AgentConfig(
                name="AdversarialMM",
                max_inventory=max_inventory,
                base_quote_size=base_quote_size,
                max_drawdown_pct=max_drawdown_pct,
            )
        ),
        UnfilteredAvellanedaStoikovMM(
            AgentConfig(
                name="UnfilteredAS_MM",
                max_inventory=max_inventory,
                base_quote_size=base_quote_size,
            )
        ),
        InventorySkewMM(
            AgentConfig(
                name="InventorySkewMM",
                max_inventory=max_inventory,
                base_quote_size=base_quote_size,
            )
        ),
        NaiveFixedSpreadMM(
            AgentConfig(
                name="NaiveFixedSpreadMM",
                max_inventory=max_inventory,
                base_quote_size=base_quote_size,
            )
        ),
    ]


class TournamentArena:
    """Deterministic causal LOB arena supporting single-agent and shared-LOB tournaments."""

    def __init__(self, arena_config: ArenaConfig | None = None) -> None:
        self.cfg = arena_config or ArenaConfig()

    def run_single(
        self,
        agent: BaseMarketMaker,
        flow_config: FlowConfig,
        *,
        external_flow_steps: list | None = None,
    ) -> SimulationResult:
        """Run one market-making agent in isolation against exogenous order flow."""
        tourney = self.run_tournament(
            [agent],
            flow_config,
            external_flow_steps=external_flow_steps,
        )
        name = agent.name
        return SimulationResult(
            scenario_name=tourney.scenario_name,
            seed=tourney.seed,
            metrics=tourney.leaderboard[0],
            equity_curve=tourney.equity_curves[name],
            mid_series=tourney.mid_series,
            inventory_series=tourney.inventory_series[name],
            decisions=tourney.decisions[name],
            trades=tourney.trades,
            total_initial_system_cash=tourney.total_initial_system_cash,
            total_final_system_cash=tourney.total_final_system_cash,
            exchange_fee_vault=tourney.exchange_fee_vault,
            net_system_inventory=tourney.net_system_inventory,
        )

    def run_tournament(
        self,
        agents: list[BaseMarketMaker],
        flow_config: FlowConfig,
        *,
        external_flow_steps: list | None = None,
    ) -> TournamentResult:
        """Run competing agents simultaneously on a shared price-time priority LOB."""
        if not agents:
            raise ValueError("At least one market maker is required")

        seen_names: set[str] = set()
        for ag in agents:
            if ag.name in seen_names:
                raise ValueError(f"Duplicate agent name {ag.name!r}")
            seen_names.add(ag.name)
            ag.reset()

        lob = LimitOrderBook(
            tick_size=flow_config.tick_size,
            maker_fee_bps=flow_config.maker_fee_bps,
            taker_fee_bps=flow_config.taker_fee_bps,
            reference_mid=flow_config.initial_price,
        )
        flow_sim = MarketFlowSimulator(flow_config)
        order_rng = random.Random(flow_config.seed ^ 0x9E3779B9)

        accounts: dict[str, AccountState] = {}
        slots: dict[str, _ParticipantSlot] = {}
        for ag in agents:
            acc = AccountState(
                owner_id=ag.name,
                initial_cash=self.cfg.initial_cash,
                cash=self.cfg.initial_cash,
            )
            accounts[ag.name] = acc
            slots[ag.name] = _ParticipantSlot(agent=ag, account=acc)

        exogenous_ids = (
            "__bg_lp__",
            "__noise__",
            "__retail_lp__",
            "__sniper__",
            "__toxic_sweeper__",
            "__momentum__",
            "__crash_sweeper__",
        )
        for exo_id in exogenous_ids:
            accounts[exo_id] = AccountState(
                owner_id=exo_id,
                initial_cash=self.cfg.exogenous_initial_cash,
                cash=self.cfg.exogenous_initial_cash,
            )

        exchange_fee_vault = 0.0
        bg_order_ids: list[int] = []
        retail_orders: deque[tuple[int, int]] = deque()
        mid_series: list[float] = []
        all_trades: list[Trade] = []

        # Seed initial background anchor book prior to tick 0.
        init_ref = price_to_ticks(flow_config.initial_price, flow_config.tick_size)
        self._refresh_background_lp(lob, bg_order_ids, init_ref, flow_config, tick=0)

        def _settle_trades(trades: tuple[Trade, ...]) -> None:
            nonlocal exchange_fee_vault
            for tr in trades:
                if tr.aggressor_side is Side.BUY:
                    buyer_id, seller_id = tr.taker_id, tr.maker_id
                    buyer_fee, seller_fee = tr.taker_fee, tr.maker_fee
                    buyer_is_maker, seller_is_maker = False, True
                else:
                    buyer_id, seller_id = tr.maker_id, tr.taker_id
                    buyer_fee, seller_fee = tr.maker_fee, tr.taker_fee
                    buyer_is_maker, seller_is_maker = True, False

                accounts[buyer_id].apply_fill(Side.BUY, tr.qty, tr.price, buyer_fee, buyer_is_maker)
                accounts[seller_id].apply_fill(Side.SELL, tr.qty, tr.price, seller_fee, seller_is_maker)
                exchange_fee_vault += tr.maker_fee + tr.taker_fee

                if tr.maker_id in slots:
                    slots[tr.maker_id].fills_this_tick.append(tr)
                    slots[tr.maker_id].trades.append(tr)
                if tr.taker_id in slots:
                    slots[tr.taker_id].fills_this_tick.append(tr)
                    slots[tr.taker_id].trades.append(tr)
                if self.cfg.record_history:
                    all_trades.append(tr)

        total_ticks = len(external_flow_steps) if external_flow_steps is not None else flow_config.total_ticks
        agent_list = list(agents)

        for tick in range(total_ticks):
            for slot in slots.values():
                slot.fills_this_tick.clear()

            # Expire aged passive retail orders
            while retail_orders and tick - retail_orders[0][0] >= self.cfg.retail_order_ttl:
                _, oid = retail_orders.popleft()
                lob.cancel_order(oid)

            step = (
                external_flow_steps[tick]
                if external_flow_steps is not None
                else flow_sim.step_tick(tick)
            )

            # 1. Refresh background LP depth strictly around lagged reference
            self._refresh_background_lp(lob, bg_order_ids, step.bg_reference_ticks, flow_config, tick=tick)

            # 2. Execute tick's exogenous flow against resting quotes
            buy_vol_tick = 0
            sell_vol_tick = 0
            for intent in step.orders:
                if intent.limit_price_ticks is None:
                    res = lob.submit_market_order(
                        intent.owner_id,
                        intent.side,
                        intent.qty,
                        tick,
                        latent_value=step.latent_value,
                    )
                else:
                    res = lob.submit_limit_order(
                        intent.owner_id,
                        intent.side,
                        intent.limit_price_ticks,
                        intent.qty,
                        tick,
                        ioc=intent.ioc,
                        latent_value=step.latent_value,
                    )
                    if res.resting and intent.owner_id == "__retail_lp__":
                        retail_orders.append((tick, res.order_id))

                if res.trades:
                    _settle_trades(res.trades)
                    for tr in res.trades:
                        if tr.aggressor_side is Side.BUY:
                            buy_vol_tick += tr.qty
                        else:
                            sell_vol_tick += tr.qty

            # 3. Publish causal observation to every agent and collect QuoteDecisions
            mid_now = lob.mid_price()
            mid_series.append(mid_now)
            bb = lob.best_bid_ticks()
            ba = lob.best_ask_ticks()
            bb_sz = lob.best_bid_size()
            ba_sz = lob.best_ask_size()
            spread_t = lob.spread_ticks()
            last_px = lob.last_trade_price
            tot_vol = buy_vol_tick + sell_vol_tick
            signed_vol = buy_vol_tick - sell_vol_tick

            pending_decisions: dict[str, QuoteDecision] = {}
            for ag in agent_list:
                slot = slots[ag.name]
                acc = slot.account
                eq_now = acc.equity(mid_now)
                slot.equity_curve.append(eq_now)
                slot.inventory_series.append(acc.inventory)
                abs_inv = abs(acc.inventory)
                if abs_inv > slot.max_abs_inv:
                    slot.max_abs_inv = abs_inv

                obs = MarketObservation(
                    tick=tick,
                    total_ticks=total_ticks,
                    tick_size=flow_config.tick_size,
                    best_bid_ticks=bb,
                    best_ask_ticks=ba,
                    best_bid_size=bb_sz,
                    best_ask_size=ba_sz,
                    mid_price=mid_now,
                    spread_ticks=spread_t,
                    last_trade_price=last_px,
                    buy_volume_tick=buy_vol_tick,
                    sell_volume_tick=sell_vol_tick,
                    total_volume_tick=tot_vol,
                    signed_volume_tick=signed_vol,
                    inventory=acc.inventory,
                    cash=acc.cash,
                    equity=eq_now,
                    own_fills_tick=tuple(slot.fills_this_tick),
                )
                decision = ag.on_tick(obs)
                pending_decisions[ag.name] = decision
                if self.cfg.record_history:
                    slot.decisions.append(decision)
                if decision.circuit_breaker_active:
                    slot.cb_ticks += 1

            # 4. Cancel prior quotes and place new quotes in seeded fair permutation order
            for slot in slots.values():
                if slot.resting_order_ids:
                    lob.cancel_owner_orders(slot.resting_order_ids)
                    slot.resting_order_ids.clear()

            submit_order = list(agent_list)
            if len(submit_order) > 1:
                order_rng.shuffle(submit_order)

            for ag in submit_order:
                slot = slots[ag.name]
                dec = pending_decisions[ag.name]

                # Hard arena-level safety clamp matching INV-2 / INV-3
                inv_now = slot.account.inventory
                q_max = ag.cfg.max_inventory
                bid_qty = max(0, min(dec.bid_size, q_max - inv_now)) if dec.bid_ticks is not None else 0
                ask_qty = max(0, min(dec.ask_size, q_max + inv_now)) if dec.ask_ticks is not None else 0

                if bid_qty > 0 and dec.bid_ticks is not None:
                    res = lob.submit_limit_order(
                        ag.name,
                        Side.BUY,
                        dec.bid_ticks,
                        bid_qty,
                        tick,
                        latent_value=step.latent_value,
                    )
                    slot.total_quoted_qty += bid_qty
                    if res.trades:
                        _settle_trades(res.trades)
                    if res.resting:
                        slot.resting_order_ids.append(res.order_id)

                # Recompute headroom after potential immediate bid fill
                inv_now = slot.account.inventory
                ask_qty = max(0, min(ask_qty, q_max + inv_now))
                if ask_qty > 0 and dec.ask_ticks is not None:
                    res = lob.submit_limit_order(
                        ag.name,
                        Side.SELL,
                        dec.ask_ticks,
                        ask_qty,
                        tick,
                        latent_value=step.latent_value,
                    )
                    slot.total_quoted_qty += ask_qty
                    if res.trades:
                        _settle_trades(res.trades)
                    if res.resting:
                        slot.resting_order_ids.append(res.order_id)

        leaderboard: list[AgentMetrics] = []
        for ag in agent_list:
            slot = slots[ag.name]
            leaderboard.append(
                compute_agent_metrics(
                    agent_name=ag.name,
                    account=slot.account,
                    equity_curve=slot.equity_curve,
                    mid_series=mid_series,
                    agent_trades=slot.trades,
                    total_quoted_qty=slot.total_quoted_qty,
                    max_inventory=ag.cfg.max_inventory,
                    max_abs_inventory_seen=slot.max_abs_inv,
                    circuit_breaker_ticks=slot.cb_ticks,
                    markout_horizon=self.cfg.markout_horizon_ticks,
                )
            )

        leaderboard.sort(key=lambda m: (m.sharpe_ratio, m.net_pnl), reverse=True)

        total_init_cash = sum(a.initial_cash for a in accounts.values())
        total_final_cash = sum(a.cash for a in accounts.values())
        net_sys_inv = sum(a.inventory for a in accounts.values())

        return TournamentResult(
            scenario_name=flow_config.name,
            seed=flow_config.seed,
            leaderboard=leaderboard,
            equity_curves={name: slot.equity_curve for name, slot in slots.items()},
            inventory_series={name: slot.inventory_series for name, slot in slots.items()},
            mid_series=mid_series,
            decisions={name: slot.decisions for name, slot in slots.items()},
            trades=all_trades,
            total_initial_system_cash=total_init_cash,
            total_final_system_cash=total_final_cash,
            exchange_fee_vault=exchange_fee_vault,
            net_system_inventory=net_sys_inv,
        )

    def _refresh_background_lp(
        self,
        lob: LimitOrderBook,
        bg_order_ids: list[int],
        ref_ticks: int,
        cfg: FlowConfig,
        *,
        tick: int,
    ) -> None:
        if bg_order_ids:
            lob.cancel_owner_orders(bg_order_ids)
            bg_order_ids.clear()

        half = max(2, cfg.bg_lp_half_spread_ticks)
        for lvl in range(cfg.bg_lp_levels):
            offset = half + lvl * 2
            bid_p = max(1, ref_ticks - offset)
            ask_p = max(bid_p + 1, ref_ticks + offset)
            sz = cfg.bg_lp_level_size + lvl * 5
            res_b = lob.submit_limit_order("__bg_lp__", Side.BUY, bid_p, sz, tick, post_only=True)
            if res_b.resting:
                bg_order_ids.append(res_b.order_id)
            res_a = lob.submit_limit_order("__bg_lp__", Side.SELL, ask_p, sz, tick, post_only=True)
            if res_a.resting:
                bg_order_ids.append(res_a.order_id)
