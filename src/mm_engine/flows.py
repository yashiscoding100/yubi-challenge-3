"""Causal out-of-sample dynamic order-flow and regime-switching market simulator."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .types import Regime, Side, price_to_ticks, ticks_to_price

DEFAULT_MARKOV_TRANSITIONS: dict[str, dict[str, float]] = {
    Regime.CALM.value: {
        Regime.CALM.value: 0.96,
        Regime.TRENDING.value: 0.02,
        Regime.TOXIC_SWEEP.value: 0.01,
        Regime.LATENCY_ARB.value: 0.008,
        Regime.FLASH_CRASH.value: 0.002,
    },
    Regime.TRENDING.value: {
        Regime.CALM.value: 0.08,
        Regime.TRENDING.value: 0.87,
        Regime.TOXIC_SWEEP.value: 0.03,
        Regime.LATENCY_ARB.value: 0.015,
        Regime.FLASH_CRASH.value: 0.005,
    },
    Regime.TOXIC_SWEEP.value: {
        Regime.CALM.value: 0.14,
        Regime.TRENDING.value: 0.06,
        Regime.TOXIC_SWEEP.value: 0.76,
        Regime.LATENCY_ARB.value: 0.03,
        Regime.FLASH_CRASH.value: 0.01,
    },
    Regime.LATENCY_ARB.value: {
        Regime.CALM.value: 0.14,
        Regime.TRENDING.value: 0.04,
        Regime.TOXIC_SWEEP.value: 0.04,
        Regime.LATENCY_ARB.value: 0.77,
        Regime.FLASH_CRASH.value: 0.01,
    },
    Regime.FLASH_CRASH.value: {
        Regime.CALM.value: 0.20,
        Regime.TRENDING.value: 0.12,
        Regime.TOXIC_SWEEP.value: 0.06,
        Regime.LATENCY_ARB.value: 0.02,
        Regime.FLASH_CRASH.value: 0.60,
    },
}


@dataclass(slots=True)
class FlowConfig:
    """Configuration for dynamic out-of-sample microstructure flow generation."""

    name: str = "default"
    seed: int = 42
    total_ticks: int = 2000
    initial_price: float = 100.0
    tick_size: float = 0.01
    maker_fee_bps: float = -0.5
    taker_fee_bps: float = 2.0

    initial_regime: Regime = Regime.CALM
    calm_sigma_ticks: float = 1.4
    trending_sigma_ticks: float = 2.2
    toxic_sigma_ticks: float = 3.2
    latency_arb_sigma_ticks: float = 2.6
    flash_crash_sigma_ticks: float = 5.5

    noise_arrival_rate: float = 3.2
    noise_size_min: int = 1
    noise_size_max: int = 5
    passive_retail_rate: float = 1.2

    sniper_enabled: bool = True
    sniper_edge_ticks: float = 1.4
    sniper_max_qty: int = 12
    sweep_burst_qty: int = 10

    bg_lp_levels: int = 4
    bg_lp_half_spread_ticks: int = 5
    bg_lp_level_size: int = 18

    regime_schedule: list[tuple[float, str]] | None = None
    markov_transitions: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_MARKOV_TRANSITIONS.items()}
    )


@dataclass(slots=True, frozen=True)
class ExogenousOrderIntent:
    """Single exogenous order arriving at tick t."""

    owner_id: str
    side: Side
    qty: int
    limit_price_ticks: int | None  # None => market order
    flow_tag: str
    ioc: bool = False


@dataclass(slots=True, frozen=True)
class TickFlowStep:
    """Strictly causal market innovations and order flow for tick t."""

    tick: int
    regime: Regime
    latent_value: float
    bg_reference_ticks: int
    orders: tuple[ExogenousOrderIntent, ...]


class MarketFlowSimulator:
    """Causal stochastic microstructure generator with zero future lookahead."""

    def __init__(self, config: FlowConfig) -> None:
        self.cfg = config
        self._rng = random.Random(config.seed)
        self._regime = config.initial_regime
        self._latent_value = float(config.initial_price)
        self._prev_latent_value = float(config.initial_price)
        self._trend_dir = 1
        self._sweep_dir = -1
        self._crash_dir = -1
        self._schedule_sorted = (
            sorted(config.regime_schedule, key=lambda x: x[0])
            if config.regime_schedule
            else None
        )

    @property
    def current_latent_value(self) -> float:
        return self._latent_value

    def _poisson(self, lam: float) -> int:
        if lam <= 0.0:
            return 0
        limit = math.exp(-lam)
        k = 0
        p = 1.0
        while True:
            k += 1
            p *= self._rng.random()
            if p <= limit:
                return k - 1

    def _update_regime(self, tick: int) -> Regime:
        if self._schedule_sorted is not None:
            frac = tick / max(1, self.cfg.total_ticks)
            chosen = self._schedule_sorted[0][1]
            for start_frac, regime_name in self._schedule_sorted:
                if frac >= start_frac:
                    chosen = regime_name
                else:
                    break
            new_regime = Regime(chosen)
            if new_regime != self._regime:
                if new_regime is Regime.TRENDING:
                    self._trend_dir = 1 if self._rng.random() < 0.5 else -1
                elif new_regime is Regime.TOXIC_SWEEP:
                    self._sweep_dir = 1 if self._rng.random() < 0.45 else -1
                elif new_regime is Regime.FLASH_CRASH:
                    self._crash_dir = -1 if self._rng.random() < 0.85 else 1
            self._regime = new_regime
            return self._regime

        row = self.cfg.markov_transitions.get(self._regime.value)
        if not row:
            return self._regime
        u = self._rng.random()
        cum = 0.0
        selected = self._regime.value
        for target_name, prob in row.items():
            cum += prob
            if u <= cum:
                selected = target_name
                break
        new_regime = Regime(selected)
        if new_regime != self._regime:
            if new_regime is Regime.TRENDING:
                self._trend_dir = 1 if self._rng.random() < 0.5 else -1
            elif new_regime is Regime.TOXIC_SWEEP:
                self._sweep_dir = 1 if self._rng.random() < 0.45 else -1
            elif new_regime is Regime.FLASH_CRASH:
                self._crash_dir = -1 if self._rng.random() < 0.85 else 1
        self._regime = new_regime
        return self._regime

    def step_tick(self, tick: int) -> TickFlowStep:
        """Advance latent fundamental V_t and generate causal order flow at tick t."""
        regime = self._update_regime(tick)
        ts = self.cfg.tick_size
        self._prev_latent_value = self._latent_value

        # 1. Advance latent value V_t causally
        if regime is Regime.CALM:
            dv = self._rng.gauss(0.0, self.cfg.calm_sigma_ticks * ts)
        elif regime is Regime.TRENDING:
            if self._rng.random() < 0.03:
                self._trend_dir *= -1
            drift = self._trend_dir * 0.9 * ts
            dv = drift + self._rng.gauss(0.0, self.cfg.trending_sigma_ticks * ts)
        elif regime is Regime.TOXIC_SWEEP:
            if self._rng.random() < 0.06:
                self._sweep_dir *= -1
            jump = self._sweep_dir * (3.5 + self._rng.random() * 4.0) * ts if self._rng.random() < 0.35 else 0.0
            drift = self._sweep_dir * 1.4 * ts
            dv = drift + jump + self._rng.gauss(0.0, self.cfg.toxic_sigma_ticks * ts)
        elif regime is Regime.LATENCY_ARB:
            jump_dir = 1 if self._rng.random() < 0.5 else -1
            jump = jump_dir * (2.5 + self._rng.random() * 3.5) * ts if self._rng.random() < 0.45 else 0.0
            dv = jump + self._rng.gauss(0.0, self.cfg.latency_arb_sigma_ticks * ts)
        else:  # FLASH_CRASH
            shock = self._crash_dir * (5.0 + self._rng.random() * 10.0) * ts if self._rng.random() < 0.40 else 0.0
            drift = self._crash_dir * 2.2 * ts
            dv = drift + shock + self._rng.gauss(0.0, self.cfg.flash_crash_sigma_ticks * ts)

        # Anchor floor at 20 ticks to prevent negative prices in extreme crashes
        self._latent_value = max(20.0 * ts, self._latent_value + dv)
        # Background LP anchors sluggishly near lagged value (cannot front-run current shock)
        bg_ref_ticks = price_to_ticks(self._prev_latent_value, ts)
        cur_v_ticks = price_to_ticks(self._latent_value, ts)

        orders: list[ExogenousOrderIntent] = []

        # 2. Uninformed Poisson noise flow (benign spread-paying retail flow)
        n_noise = self._poisson(self.cfg.noise_arrival_rate)
        for _ in range(n_noise):
            side = Side.BUY if self._rng.random() < 0.5 else Side.SELL
            qty = self._rng.randint(self.cfg.noise_size_min, self.cfg.noise_size_max)
            orders.append(
                ExogenousOrderIntent(
                    owner_id="__noise__",
                    side=side,
                    qty=qty,
                    limit_price_ticks=None,
                    flow_tag="noise",
                )
            )

        # 3. Occasional passive retail limit orders near current lagged reference
        n_passive = self._poisson(self.cfg.passive_retail_rate)
        for _ in range(n_passive):
            side = Side.BUY if self._rng.random() < 0.5 else Side.SELL
            offset = self._rng.randint(2, 5)
            p_ticks = max(1, bg_ref_ticks - offset if side is Side.BUY else bg_ref_ticks + offset)
            qty = self._rng.randint(2, 6)
            orders.append(
                ExogenousOrderIntent(
                    owner_id="__retail_lp__",
                    side=side,
                    qty=qty,
                    limit_price_ticks=p_ticks,
                    flow_tag="retail_passive",
                )
            )

        # 4. Predatory / Toxic directional sweeps (correlated multi-tick bursts)
        if regime is Regime.TOXIC_SWEEP:
            sweep_side = Side.BUY if self._sweep_dir > 0 else Side.SELL
            n_bursts = 2 if self._rng.random() < 0.65 else 1
            for _ in range(n_bursts):
                qty = self._rng.randint(max(3, self.cfg.sweep_burst_qty // 2), self.cfg.sweep_burst_qty)
                orders.append(
                    ExogenousOrderIntent(
                        owner_id="__toxic_sweeper__",
                        side=sweep_side,
                        qty=qty,
                        limit_price_ticks=None,
                        flow_tag="toxic_sweep",
                    )
                )
        elif regime is Regime.TRENDING:
            if self._rng.random() < 0.55:
                trend_side = Side.BUY if self._trend_dir > 0 else Side.SELL
                qty = self._rng.randint(3, max(4, self.cfg.sweep_burst_qty // 2))
                orders.append(
                    ExogenousOrderIntent(
                        owner_id="__momentum__",
                        side=trend_side,
                        qty=qty,
                        limit_price_ticks=None,
                        flow_tag="momentum",
                    )
                )
        elif regime is Regime.FLASH_CRASH:
            crash_side = Side.BUY if self._crash_dir > 0 else Side.SELL
            for _ in range(2):
                qty = self._rng.randint(self.cfg.sweep_burst_qty // 2, self.cfg.sweep_burst_qty + 6)
                orders.append(
                    ExogenousOrderIntent(
                        owner_id="__crash_sweeper__",
                        side=crash_side,
                        qty=qty,
                        limit_price_ticks=None,
                        flow_tag="flash_sweep",
                    )
                )

        # 5. Informed Latent-Value Snipers (active across regimes, heightened in LATENCY_ARB / TOXIC)
        if self.cfg.sniper_enabled:
            edge_ticks = max(1, int(round(self.cfg.sniper_edge_ticks)))
            # Sniper will lift any ask strictly <= V_t - edge or hit any bid >= V_t + edge
            buy_cap = max(1, cur_v_ticks - edge_ticks)
            sell_floor = max(1, cur_v_ticks + edge_ticks)
            sniper_qty = self.cfg.sniper_max_qty
            if regime in (Regime.LATENCY_ARB, Regime.TOXIC_SWEEP, Regime.FLASH_CRASH):
                sniper_qty = int(self.cfg.sniper_max_qty * 1.5)
            # Fire both sides as marketable limit orders bounded by V_t +/- edge:
            # only mispriced resting quotes get picked off!
            if self._rng.random() < (0.90 if regime is Regime.LATENCY_ARB else 0.70):
                if dv >= 0:
                    orders.append(
                        ExogenousOrderIntent(
                            owner_id="__sniper__",
                            side=Side.BUY,
                            qty=sniper_qty,
                            limit_price_ticks=buy_cap,
                            flow_tag="informed_sniper",
                            ioc=True,
                        )
                    )
                    orders.append(
                        ExogenousOrderIntent(
                            owner_id="__sniper__",
                            side=Side.SELL,
                            qty=sniper_qty,
                            limit_price_ticks=sell_floor,
                            flow_tag="informed_sniper",
                            ioc=True,
                        )
                    )
                else:
                    orders.append(
                        ExogenousOrderIntent(
                            owner_id="__sniper__",
                            side=Side.SELL,
                            qty=sniper_qty,
                            limit_price_ticks=sell_floor,
                            flow_tag="informed_sniper",
                            ioc=True,
                        )
                    )
                    orders.append(
                        ExogenousOrderIntent(
                            owner_id="__sniper__",
                            side=Side.BUY,
                            qty=sniper_qty,
                            limit_price_ticks=buy_cap,
                            flow_tag="informed_sniper",
                            ioc=True,
                        )
                    )

        return TickFlowStep(
            tick=tick,
            regime=regime,
            latent_value=ticks_to_price(cur_v_ticks, ts),
            bg_reference_ticks=bg_ref_ticks,
            orders=tuple(orders),
        )
