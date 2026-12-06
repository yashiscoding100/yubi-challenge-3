"""Market-making agent hierarchy: Adversarial AS+OFI+VPIN agent and baselines."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping

from .types import MarketObservation, QuoteDecision, Side, ticks_to_price


@dataclass(slots=True)
class AgentConfig:
    """Configuration shared across market-making agent strategies."""

    name: str = "AdversarialMM"
    max_inventory: int = 50
    base_quote_size: int = 6
    min_quote_size: int = 1

    # Dimensionless tick-lot Avellaneda-Stoikov parameters (scale-invariant)
    gamma: float = 0.0085
    kappa_ticks: float = 0.72
    horizon_ticks: float = 35.0
    min_half_spread_ticks: int = 1
    max_half_spread_ticks: int = 45

    # Causal adaptive estimators
    ewma_fast_lambda: float = 0.72
    ewma_slow_lambda: float = 0.95
    ofi_alpha: float = 0.38
    vpin_bucket_ticks_target: float = 2.0
    vpin_window: int = 10
    vpin_threshold: float = 0.32
    tox_gamma_mult: float = 4.5
    tox_spread_beta: float = 3.2
    ofi_skew_coeff: float = 1.65
    drift_skew_coeff: float = 1.25
    jump_threshold: float = 2.5
    markout_horizon_ticks: int = 4

    # Drawdown & risk controls
    soft_drawdown_pct: float = 0.015
    max_drawdown_pct: float = 0.035

    # Baseline strategy parameters
    naive_half_spread_ticks: int = 2
    inv_skew_ticks_per_lot: float = 0.14


def coerce_observation(state: MarketObservation | Mapping[str, Any] | Any) -> MarketObservation:
    """Adapt either an internal MarketObservation or a generic external harness state."""
    if isinstance(state, MarketObservation):
        return state

    getter = state.get if isinstance(state, Mapping) else lambda k, d=None: getattr(state, k, d)
    ts = float(getter("tick_size", 0.01) or 0.01)

    bb_ticks = getter("best_bid_ticks", None)
    if bb_ticks is None:
        bb_px = getter("best_bid", None)
        if bb_px is not None and math.isfinite(float(bb_px)) and float(bb_px) > 0.0:
            bb_ticks = max(1, int(round(float(bb_px) / ts)))

    ba_ticks = getter("best_ask_ticks", None)
    if ba_ticks is None:
        ba_px = getter("best_ask", None)
        if ba_px is not None and math.isfinite(float(ba_px)) and float(ba_px) > 0.0:
            ba_ticks = max(1, int(round(float(ba_px) / ts)))

    mid_raw = getter("mid_price", None)
    if mid_raw is not None and math.isfinite(float(mid_raw)) and float(mid_raw) > 0.0:
        mid_price = float(mid_raw)
    elif bb_ticks is not None and ba_ticks is not None:
        mid_price = 0.5 * (bb_ticks + ba_ticks) * ts
    elif bb_ticks is not None:
        mid_price = bb_ticks * ts
    elif ba_ticks is not None:
        mid_price = ba_ticks * ts
    else:
        last_px = float(getter("last_trade_price", ts * 2.0) or (ts * 2.0))
        mid_price = max(ts, last_px)

    buy_vol = int(getter("buy_volume_tick", getter("buy_volume", 0)) or 0)
    sell_vol = int(getter("sell_volume_tick", getter("sell_volume", 0)) or 0)
    tot_vol = int(getter("total_volume_tick", buy_vol + sell_vol) or (buy_vol + sell_vol))
    signed_vol = int(getter("signed_volume_tick", buy_vol - sell_vol) or (buy_vol - sell_vol))

    inv = int(getter("inventory", 0) or 0)
    cash = float(getter("cash", 0.0) or 0.0)
    eq_raw = getter("equity", None)
    equity = float(eq_raw) if eq_raw is not None else (cash + inv * mid_price)

    spread_ticks = int(
        getter("spread_ticks", max(0, ba_ticks - bb_ticks) if (bb_ticks and ba_ticks) else 0) or 0
    )

    return MarketObservation(
        tick=int(getter("tick", 0) or 0),
        total_ticks=int(getter("total_ticks", 1000) or 1000),
        tick_size=ts,
        best_bid_ticks=bb_ticks,
        best_ask_ticks=ba_ticks,
        best_bid_size=int(getter("best_bid_size", 0) or 0),
        best_ask_size=int(getter("best_ask_size", 0) or 0),
        mid_price=mid_price,
        spread_ticks=spread_ticks,
        last_trade_price=float(getter("last_trade_price", mid_price) or mid_price),
        buy_volume_tick=buy_vol,
        sell_volume_tick=sell_vol,
        total_volume_tick=tot_vol,
        signed_volume_tick=signed_vol,
        inventory=inv,
        cash=cash,
        equity=equity,
        own_fills_tick=tuple(getter("own_fills_tick", ()) or ()),
    )


class _AdaptiveOnlineVPIN:
    """Streaming causal VPIN estimator with online volume-bucket calibration."""

    __slots__ = (
        "target_ticks_per_bucket",
        "window",
        "_bucket_vol",
        "_buckets",
        "_cur_buy",
        "_cur_sell",
        "_last_vpin",
    )

    def __init__(self, target_ticks_per_bucket: float, window: int) -> None:
        self.target_ticks_per_bucket = max(1.0, float(target_ticks_per_bucket))
        self.window = max(1, int(window))
        self._bucket_vol: float | None = None
        self._buckets: deque[tuple[float, float]] = deque(maxlen=self.window)
        self._cur_buy = 0.0
        self._cur_sell = 0.0
        self._last_vpin = 0.0

    def reset(self) -> None:
        self._bucket_vol = None
        self._buckets.clear()
        self._cur_buy = 0.0
        self._cur_sell = 0.0
        self._last_vpin = 0.0

    def update(self, buy_vol: int, sell_vol: int, avg_tick_vol: float) -> float:
        total = buy_vol + sell_vol
        target_bv = max(4.0, self.target_ticks_per_bucket * max(1.0, avg_tick_vol))
        if self._bucket_vol is None:
            self._bucket_vol = target_bv
        else:
            self._bucket_vol = 0.92 * self._bucket_vol + 0.08 * target_bv

        if total <= 0:
            return self._last_vpin

        rem_buy = float(buy_vol)
        rem_sell = float(sell_vol)
        buy_share = rem_buy / total
        bv = self._bucket_vol

        while rem_buy + rem_sell > 1e-9:
            cur_tot = self._cur_buy + self._cur_sell
            space = max(1e-6, bv - cur_tot)
            rem_tot = rem_buy + rem_sell
            if rem_tot < space:
                self._cur_buy += rem_buy
                self._cur_sell += rem_sell
                break

            take_buy = space * buy_share
            take_sell = space - take_buy
            self._buckets.append((self._cur_buy + take_buy, self._cur_sell + take_sell))
            self._cur_buy = 0.0
            self._cur_sell = 0.0
            rem_buy -= take_buy
            rem_sell -= take_sell

        num = 0.0
        den = 0.0
        for b_buy, b_sell in self._buckets:
            num += abs(b_buy - b_sell)
            den += b_buy + b_sell

        cur_tot = self._cur_buy + self._cur_sell
        if cur_tot >= 0.20 * bv:
            weight = min(1.0, cur_tot / bv)
            num += weight * abs(self._cur_buy - self._cur_sell)
            den += weight * cur_tot

        self._last_vpin = min(1.0, max(0.0, num / den)) if den > 1e-9 else 0.0
        return self._last_vpin


class BaseMarketMaker(ABC):
    """Abstract base class enforcing strict causal quoting and invariant guardrails."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.cfg = config or AgentConfig()
        self.name = self.cfg.name

    @abstractmethod
    def reset(self) -> None:
        """Reset all stateful estimators between independent episodes."""

    @abstractmethod
    def _compute_quotes(self, obs: MarketObservation) -> QuoteDecision:
        """Compute causal quotes given a normalized MarketObservation."""

    def on_tick(self, order_book_state: MarketObservation | Mapping[str, Any] | Any) -> QuoteDecision:
        """Accept either MarketObservation or generic external order-book state causally."""
        obs = coerce_observation(order_book_state)
        return self._compute_quotes(obs)

    def quote(
        self, order_book_state: MarketObservation | Mapping[str, Any] | Any
    ) -> tuple[float | None, int, float | None, int]:
        """Harness-friendly causal interface returning `(bid_price, bid_size, ask_price, ask_size)`."""
        return self.on_tick(order_book_state).as_tuple()

    def _sanitize_quotes(
        self,
        obs: MarketObservation,
        bid_price: float,
        ask_price: float,
        bid_size: int,
        ask_size: int,
        *,
        allow_cross_bid: bool = False,
        allow_cross_ask: bool = False,
        circuit_breaker_active: bool = False,
        vpin: float = 0.0,
        ofi: float = 0.0,
        vol: float = 0.0,
        reservation: float = 0.0,
    ) -> QuoteDecision:
        """Enforce finite positive tick prices, strict bid < ask, and |q| <= Q_max."""
        ts = obs.tick_size if math.isfinite(obs.tick_size) and obs.tick_size > 0.0 else 0.01
        if math.isfinite(obs.mid_price) and obs.mid_price > 0.0:
            mid = obs.mid_price
        elif math.isfinite(obs.last_trade_price) and obs.last_trade_price > 0.0:
            mid = obs.last_trade_price
        else:
            mid = ts * 2.0

        if not math.isfinite(bid_price) or bid_price <= 0.0:
            bid_price = max(ts, mid - ts)
        if not math.isfinite(ask_price) or ask_price <= 0.0:
            ask_price = mid + ts

        bid_ticks = max(1, int(math.floor(bid_price / ts + 1e-9)))
        ask_ticks = max(2, int(math.ceil(ask_price / ts - 1e-9)))

        # Passive BBO guard prevents accidental maker-crossing unless explicitly liquidating.
        if not allow_cross_bid and obs.best_ask_ticks is not None and obs.best_ask_ticks > 1:
            bid_ticks = min(bid_ticks, obs.best_ask_ticks - 1)
        if not allow_cross_ask and obs.best_bid_ticks is not None:
            ask_ticks = max(ask_ticks, obs.best_bid_ticks + 1)

        if bid_ticks >= ask_ticks:
            center = max(1, (bid_ticks + ask_ticks) // 2)
            bid_ticks = center
            ask_ticks = center + 1

        max_inv = self.cfg.max_inventory
        bid_headroom = max(0, max_inv - obs.inventory)
        ask_headroom = max(0, max_inv + obs.inventory)

        final_bid_size = max(0, min(int(bid_size), bid_headroom))
        final_ask_size = max(0, min(int(ask_size), ask_headroom))

        out_bid_ticks = bid_ticks if final_bid_size > 0 else None
        out_ask_ticks = ask_ticks if final_ask_size > 0 else None

        return QuoteDecision(
            bid_ticks=out_bid_ticks,
            bid_size=final_bid_size,
            ask_ticks=out_ask_ticks,
            ask_size=final_ask_size,
            bid_price=ticks_to_price(out_bid_ticks, ts) if out_bid_ticks is not None else None,
            ask_price=ticks_to_price(out_ask_ticks, ts) if out_ask_ticks is not None else None,
            circuit_breaker_active=circuit_breaker_active,
            vpin_estimate=vpin,
            ofi_signal=ofi,
            volatility_estimate=vol,
            reservation_price=reservation if math.isfinite(reservation) else mid,
        )


class NaiveFixedSpreadMM(BaseMarketMaker):
    """Symmetric fixed-spread market maker baseline without inventory or toxicity adaptation."""

    def reset(self) -> None:
        return None

    def _compute_quotes(self, obs: MarketObservation) -> QuoteDecision:
        half = max(1, self.cfg.naive_half_spread_ticks) * obs.tick_size
        mid = obs.mid_price
        return self._sanitize_quotes(
            obs,
            bid_price=mid - half,
            ask_price=mid + half,
            bid_size=self.cfg.base_quote_size,
            ask_size=self.cfg.base_quote_size,
            reservation=mid,
        )


class InventorySkewMM(BaseMarketMaker):
    """Fixed-spread market maker with linear inventory reservation skew."""

    def reset(self) -> None:
        return None

    def _compute_quotes(self, obs: MarketObservation) -> QuoteDecision:
        ts = obs.tick_size
        lot_scale = max(1.0, float(self.cfg.base_quote_size) / 6.0)
        skew = (obs.inventory / lot_scale) * self.cfg.inv_skew_ticks_per_lot * ts
        reservation = obs.mid_price - skew
        half = max(1, self.cfg.naive_half_spread_ticks) * ts
        return self._sanitize_quotes(
            obs,
            bid_price=reservation - half,
            ask_price=reservation + half,
            bid_size=self.cfg.base_quote_size,
            ask_size=self.cfg.base_quote_size,
            reservation=reservation,
        )


class UnfilteredAvellanedaStoikovMM(BaseMarketMaker):
    """Classical Avellaneda-Stoikov baseline with EWMA volatility, without toxicity defense."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(config)
        self._prev_mid: float | None = None
        self._var_ticks_ewma = 0.0

    def reset(self) -> None:
        self._prev_mid = None
        self._var_ticks_ewma = 0.0

    def _compute_quotes(self, obs: MarketObservation) -> QuoteDecision:
        ts = obs.tick_size
        mid = obs.mid_price
        if self._prev_mid is None:
            self._prev_mid = mid
            init_ticks = max(1.0, 0.5 * obs.spread_ticks)
            self._var_ticks_ewma = init_ticks * init_ticks
        else:
            dm_ticks = (mid - self._prev_mid) / ts
            self._prev_mid = mid
            lam = self.cfg.ewma_slow_lambda
            self._var_ticks_ewma = lam * self._var_ticks_ewma + (1.0 - lam) * (dm_ticks * dm_ticks)

        sigma_ticks = math.sqrt(max(self._var_ticks_ewma, 0.25))
        tau_eff = max(0.30, 1.0 - 0.5 * (obs.tick / max(1, obs.total_ticks)))
        sigma_h2_ticks = (sigma_ticks * sigma_ticks) * self.cfg.horizon_ticks * tau_eff

        gamma = self.cfg.gamma
        kappa = self.cfg.kappa_ticks
        q_lots = obs.inventory / max(1, self.cfg.base_quote_size)
        raw_skew_ticks = q_lots * gamma * sigma_h2_ticks
        max_skew = 0.65 * self.cfg.max_half_spread_ticks
        skew_ticks = max(-max_skew, min(max_skew, raw_skew_ticks))

        reservation = mid - skew_ticks * ts
        delta_ticks = gamma * sigma_h2_ticks + (2.0 / max(gamma, 1e-6)) * math.log1p(gamma / kappa)
        half = max(
            self.cfg.min_half_spread_ticks * ts,
            min(0.5 * delta_ticks * ts, self.cfg.max_half_spread_ticks * ts),
        )

        return self._sanitize_quotes(
            obs,
            bid_price=reservation - half,
            ask_price=reservation + half,
            bid_size=self.cfg.base_quote_size,
            ask_size=self.cfg.base_quote_size,
            vol=sigma_ticks * ts,
            reservation=reservation,
        )


class AdversarialMarketMaker(BaseMarketMaker):
    """Toxicity-aware Avellaneda-Stoikov market maker with OFI, VPIN, jump & markout defense."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(config)
        self._vpin = _AdaptiveOnlineVPIN(self.cfg.vpin_bucket_ticks_target, self.cfg.vpin_window)
        self._prev_mid: float | None = None
        self._var_fast_ticks = 0.0
        self._var_slow_ticks = 0.0
        self._drift_ticks = 0.0
        self._ofi_ewma = 0.0
        self._vol_scale: float | None = None
        self._trade_vol_ewma: float | None = None
        self._prev_bb: int | None = None
        self._prev_bb_sz = 0
        self._prev_ba: int | None = None
        self._prev_ba_sz = 0
        self._peak_equity: float | None = None
        self._pending_markouts: deque[tuple[int, int, float, int]] = deque()
        self._markout_ewma_ticks = 0.0
        self._circuit_breaker_tripped = False

    def reset(self) -> None:
        self._vpin.reset()
        self._prev_mid = None
        self._var_fast_ticks = 0.0
        self._var_slow_ticks = 0.0
        self._drift_ticks = 0.0
        self._ofi_ewma = 0.0
        self._vol_scale = None
        self._trade_vol_ewma = None
        self._prev_bb = None
        self._prev_bb_sz = 0
        self._prev_ba = None
        self._prev_ba_sz = 0
        self._peak_equity = None
        self._pending_markouts.clear()
        self._markout_ewma_ticks = 0.0
        self._circuit_breaker_tripped = False

    def _update_book_ofi(self, obs: MarketObservation) -> float:
        bb = obs.best_bid_ticks
        ba = obs.best_ask_ticks
        bb_sz = obs.best_bid_size
        ba_sz = obs.best_ask_size

        if self._prev_bb is not None and bb is not None:
            dw_bid = (bb_sz if bb >= self._prev_bb else 0) - (self._prev_bb_sz if bb <= self._prev_bb else 0)
        else:
            dw_bid = 0
        if self._prev_ba is not None and ba is not None:
            dw_ask = (ba_sz if ba <= self._prev_ba else 0) - (self._prev_ba_sz if ba >= self._prev_ba else 0)
        else:
            dw_ask = 0

        book_ofi = float(dw_bid - dw_ask)
        self._prev_bb = bb
        self._prev_bb_sz = bb_sz
        self._prev_ba = ba
        self._prev_ba_sz = ba_sz
        return book_ofi

    def _update_markout_sensor(self, obs: MarketObservation) -> float:
        for tr in obs.own_fills_tick:
            side_sign = 1 if tr.maker_id == self.name and tr.aggressor_side is Side.SELL else -1
            if tr.taker_id == self.name:
                side_sign = 1 if tr.aggressor_side is Side.BUY else -1
            self._pending_markouts.append((obs.tick, side_sign, tr.price, tr.qty))

        horizon = self.cfg.markout_horizon_ticks
        while self._pending_markouts and obs.tick - self._pending_markouts[0][0] >= horizon:
            _, side_sign, fill_price, _ = self._pending_markouts.popleft()
            realized_ticks = side_sign * ((obs.mid_price - fill_price) / obs.tick_size)
            self._markout_ewma_ticks = 0.80 * self._markout_ewma_ticks + 0.20 * realized_ticks

        if self._markout_ewma_ticks < -0.25:
            return min(2.0, abs(self._markout_ewma_ticks))
        return 0.0

    def _compute_quotes(self, obs: MarketObservation) -> QuoteDecision:
        ts = obs.tick_size
        mid = obs.mid_price

        if self._prev_mid is None:
            self._prev_mid = mid
            init_ticks = max(1.0, 0.5 * obs.spread_ticks)
            self._var_fast_ticks = init_ticks * init_ticks
            self._var_slow_ticks = init_ticks * init_ticks
            self._peak_equity = obs.equity
            dm_ticks = 0.0
            jump_ratio = 0.0
        else:
            dm_ticks = (mid - self._prev_mid) / ts
            self._prev_mid = mid
            sigma_slow_prev = math.sqrt(max(self._var_slow_ticks, 0.25))
            jump_ratio = abs(dm_ticks) / max(sigma_slow_prev, 1.0)
            lf = self.cfg.ewma_fast_lambda
            ls = self.cfg.ewma_slow_lambda
            # Cap single-tick variance shock against empty-book prints to avoid runaway feedback.
            dm_capped = max(-15.0, min(15.0, dm_ticks))
            self._var_fast_ticks = lf * self._var_fast_ticks + (1.0 - lf) * (dm_capped * dm_capped)
            self._var_slow_ticks = ls * self._var_slow_ticks + (1.0 - ls) * (dm_capped * dm_capped)

        self._drift_ticks = 0.72 * self._drift_ticks + 0.28 * max(-10.0, min(10.0, dm_ticks))
        sigma_ticks = math.sqrt(max(self._var_fast_ticks, self._var_slow_ticks, 0.25))

        book_ofi = self._update_book_ofi(obs)
        depth_ref = max(
            1.0,
            float(obs.total_volume_tick) + 0.25 * float(obs.best_bid_size + obs.best_ask_size),
        )
        if self._vol_scale is None:
            self._vol_scale = max(depth_ref, float(self.cfg.base_quote_size) * 2.5)
        else:
            self._vol_scale = 0.88 * self._vol_scale + 0.12 * depth_ref

        if self._trade_vol_ewma is None:
            prev_trade_vol = max(float(obs.total_volume_tick), float(self.cfg.base_quote_size))
            self._trade_vol_ewma = prev_trade_vol
        else:
            prev_trade_vol = self._trade_vol_ewma
            if obs.total_volume_tick > 0:
                self._trade_vol_ewma = 0.90 * self._trade_vol_ewma + 0.10 * float(obs.total_volume_tick)

        raw_ofi = (0.78 * float(obs.signed_volume_tick) + 0.22 * book_ofi) / max(self._vol_scale, 1.0)
        self._ofi_ewma = self.cfg.ofi_alpha * raw_ofi + (1.0 - self.cfg.ofi_alpha) * self._ofi_ewma
        ofi_signal = math.tanh(self._ofi_ewma * 1.45)

        vpin = self._vpin.update(obs.buy_volume_tick, obs.sell_volume_tick, prev_trade_vol)
        # Relative burst guard: detects sudden directional sweeps scaled to live venue volume.
        burst_threshold = max(float(self.cfg.base_quote_size) * 1.8, 1.8 * prev_trade_vol)
        if obs.total_volume_tick >= burst_threshold and obs.total_volume_tick > 0:
            inst_imb = abs(obs.signed_volume_tick) / obs.total_volume_tick
            vpin = max(vpin, 0.78 * inst_imb)

        markout_penalty = self._update_markout_sensor(obs)

        if self._peak_equity is None or obs.equity > self._peak_equity:
            self._peak_equity = obs.equity
        dd_pct = (self._peak_equity - obs.equity) / max(abs(self._peak_equity), 1.0)

        # Hard drawdown circuit breaker: halt new risk accumulation, only unwind existing inventory.
        if dd_pct >= self.cfg.max_drawdown_pct:
            self._circuit_breaker_tripped = True
        elif self._circuit_breaker_tripped and dd_pct < 0.5 * self.cfg.max_drawdown_pct and obs.inventory == 0:
            self._circuit_breaker_tripped = False

        if self._circuit_breaker_tripped:
            inv = obs.inventory
            if inv > 0:
                ask_px = (obs.best_bid_ticks * ts) if obs.best_bid_ticks is not None else mid
                return self._sanitize_quotes(
                    obs,
                    bid_price=max(ts, mid - 10.0 * ts),
                    ask_price=ask_px,
                    bid_size=0,
                    ask_size=min(inv, self.cfg.base_quote_size * 2),
                    allow_cross_ask=True,
                    circuit_breaker_active=True,
                    vpin=vpin,
                    ofi=ofi_signal,
                    vol=sigma_ticks * ts,
                    reservation=mid,
                )
            if inv < 0:
                bid_px = (obs.best_ask_ticks * ts) if obs.best_ask_ticks is not None else mid
                return self._sanitize_quotes(
                    obs,
                    bid_price=bid_px,
                    ask_price=mid + 10.0 * ts,
                    bid_size=min(-inv, self.cfg.base_quote_size * 2),
                    ask_size=0,
                    allow_cross_bid=True,
                    circuit_breaker_active=True,
                    vpin=vpin,
                    ofi=ofi_signal,
                    vol=sigma_ticks * ts,
                    reservation=mid,
                )
            return self._sanitize_quotes(
                obs,
                bid_price=max(ts, mid - 5.0 * ts),
                ask_price=mid + 5.0 * ts,
                bid_size=0,
                ask_size=0,
                circuit_breaker_active=True,
                vpin=vpin,
                ofi=ofi_signal,
                vol=sigma_ticks * ts,
                reservation=mid,
            )

        # Dynamic Avellaneda-Stoikov + Toxicity Shield in dimensionless tick-lot space
        tox_excess = max(0.0, vpin - self.cfg.vpin_threshold)
        jump_excess = max(0.0, jump_ratio - self.cfg.jump_threshold)
        inv_ratio = abs(obs.inventory) / max(1, self.cfg.max_inventory)

        gamma_eff = self.cfg.gamma * (
            1.0
            + self.cfg.tox_gamma_mult * tox_excess
            + 0.90 * jump_excess
            + 1.60 * (inv_ratio * inv_ratio)
            + 0.75 * markout_penalty
        )

        tau_eff = max(0.30, 1.0 - 0.5 * (obs.tick / max(1, obs.total_ticks)))
        sigma_h2_ticks = (sigma_ticks * sigma_ticks) * self.cfg.horizon_ticks * tau_eff
        kappa = self.cfg.kappa_ticks

        delta_ticks = gamma_eff * sigma_h2_ticks + (2.0 / max(gamma_eff, 1e-6)) * math.log1p(gamma_eff / kappa)
        half_as = max(self.cfg.min_half_spread_ticks * ts, 0.5 * delta_ticks * ts)

        q_lots = obs.inventory / max(1, self.cfg.base_quote_size)
        raw_inv_skew_ticks = q_lots * gamma_eff * sigma_h2_ticks
        alpha_shift_ticks = (self.cfg.ofi_skew_coeff * ofi_signal * sigma_ticks) + (
            self.cfg.drift_skew_coeff * self._drift_ticks
        )
        max_res_shift = 0.65 * self.cfg.max_half_spread_ticks
        net_shift_ticks = max(-max_res_shift, min(max_res_shift, -raw_inv_skew_ticks + alpha_shift_ticks))
        r_adj = max(ts, mid + net_shift_ticks * ts)

        ask_tox = max(0.0, ofi_signal)
        bid_tox = max(0.0, -ofi_signal)
        tox_intensity = tox_excess + 0.35 * min(jump_excess, 3.0) + 0.30 * markout_penalty

        bid_half = half_as * (1.0 + self.cfg.tox_spread_beta * tox_intensity * (0.25 + bid_tox))
        ask_half = half_as * (1.0 + self.cfg.tox_spread_beta * tox_intensity * (0.25 + ask_tox))

        max_half = self.cfg.max_half_spread_ticks * ts
        bid_half = min(max_half, max(self.cfg.min_half_spread_ticks * ts, bid_half))
        ask_half = min(max_half, max(self.cfg.min_half_spread_ticks * ts, ask_half))

        # Size fading under toxicity, jumps, and directional OFI pressure
        vpin_fade = max(0.18, 1.0 - 0.85 * max(0.0, vpin - 0.28) / 0.72)
        jump_fade = 1.0 / (1.0 + 0.50 * jump_excess)
        dd_fade = 0.5 if dd_pct >= self.cfg.soft_drawdown_pct else 1.0
        eff_size = max(
            self.cfg.min_quote_size,
            int(round(self.cfg.base_quote_size * vpin_fade * jump_fade * dd_fade)),
        )

        bid_size = eff_size
        ask_size = eff_size

        # Asymmetric toxic-side fading / pulling while preserving inventory-reducing quotes
        if bid_tox > 0.30 and (vpin > self.cfg.vpin_threshold + 0.04 or bid_tox > 0.45):
            if obs.inventory >= 0 and vpin > 0.58 and bid_tox > 0.50:
                bid_size = 0
            else:
                bid_size = max(self.cfg.min_quote_size, int(round(eff_size * (1.0 - 0.65 * bid_tox))))
        if ask_tox > 0.30 and (vpin > self.cfg.vpin_threshold + 0.04 or ask_tox > 0.45):
            if obs.inventory <= 0 and vpin > 0.58 and ask_tox > 0.50:
                ask_size = 0
            else:
                ask_size = max(self.cfg.min_quote_size, int(round(eff_size * (1.0 - 0.65 * ask_tox))))

        # Urgent inventory-unwinding boost when holding risky inventory near bounds
        allow_cross_bid = False
        allow_cross_ask = False
        if obs.inventory > int(0.75 * self.cfg.max_inventory) or (
            obs.inventory > 0 and bid_tox > 0.45 and vpin > 0.48
        ):
            ask_size = min(self.cfg.base_quote_size * 2, obs.inventory + self.cfg.base_quote_size)
            ask_half = min(ask_half, ts)
            if obs.inventory > int(0.85 * self.cfg.max_inventory):
                allow_cross_ask = True
        elif obs.inventory < -int(0.75 * self.cfg.max_inventory) or (
            obs.inventory < 0 and ask_tox > 0.45 and vpin > 0.48
        ):
            bid_size = min(self.cfg.base_quote_size * 2, (-obs.inventory) + self.cfg.base_quote_size)
            bid_half = min(bid_half, ts)
            if obs.inventory < -int(0.85 * self.cfg.max_inventory):
                allow_cross_bid = True

        return self._sanitize_quotes(
            obs,
            bid_price=r_adj - bid_half,
            ask_price=r_adj + ask_half,
            bid_size=bid_size,
            ask_size=ask_size,
            allow_cross_bid=allow_cross_bid,
            allow_cross_ask=allow_cross_ask,
            circuit_breaker_active=False,
            vpin=vpin,
            ofi=ofi_signal,
            vol=sigma_ticks * ts,
            reservation=r_adj,
        )
