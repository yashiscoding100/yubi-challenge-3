"""Market-making agent hierarchy: Adversarial AS+OFI+VPIN agent and baselines."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

from .types import MarketObservation, QuoteDecision, Side


@dataclass(slots=True)
class AgentConfig:
    """Configuration shared across market-making agent strategies."""

    name: str = "AdversarialMM"
    max_inventory: int = 50
    base_quote_size: int = 6
    min_quote_size: int = 1

    # Avellaneda-Stoikov parameters
    gamma: float = 0.10
    kappa_ticks: float = 0.68
    horizon_ticks: float = 35.0
    min_half_spread_ticks: int = 1
    max_half_spread_ticks: int = 45

    # Causal toxicity & volatility estimators
    ewma_fast_lambda: float = 0.72
    ewma_slow_lambda: float = 0.95
    ofi_alpha: float = 0.38
    vpin_bucket_volume: int = 32
    vpin_window: int = 16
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


class _OnlineVPIN:
    """Streaming causal volume-synchronized toxicity estimator."""

    __slots__ = ("bucket_volume", "window", "_buckets", "_cur_buy", "_cur_sell", "_last_vpin")

    def __init__(self, bucket_volume: int, window: int) -> None:
        self.bucket_volume = max(1, bucket_volume)
        self.window = max(1, window)
        self._buckets: deque[tuple[float, float]] = deque(maxlen=self.window)
        self._cur_buy = 0.0
        self._cur_sell = 0.0
        self._last_vpin = 0.0

    def reset(self) -> None:
        self._buckets.clear()
        self._cur_buy = 0.0
        self._cur_sell = 0.0
        self._last_vpin = 0.0

    def update(self, buy_vol: int, sell_vol: int) -> float:
        total = buy_vol + sell_vol
        if total <= 0:
            return self._last_vpin

        rem_buy = float(buy_vol)
        rem_sell = float(sell_vol)
        buy_share = rem_buy / total

        while rem_buy + rem_sell > 1e-9:
            cur_tot = self._cur_buy + self._cur_sell
            space = self.bucket_volume - cur_tot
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
        if cur_tot >= 0.20 * self.bucket_volume:
            weight = min(1.0, cur_tot / self.bucket_volume)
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
    def on_tick(self, obs: MarketObservation) -> QuoteDecision:
        """Compute causal quotes given strictly historical observation up to tick t."""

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
        ts = obs.tick_size
        mid = obs.mid_price if math.isfinite(obs.mid_price) and obs.mid_price > 0.0 else 100.0
        if not math.isfinite(bid_price) or bid_price <= 0.0:
            bid_price = mid - ts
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

        return QuoteDecision(
            bid_ticks=bid_ticks if final_bid_size > 0 else None,
            bid_size=final_bid_size,
            ask_ticks=ask_ticks if final_ask_size > 0 else None,
            ask_size=final_ask_size,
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

    def on_tick(self, obs: MarketObservation) -> QuoteDecision:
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

    def on_tick(self, obs: MarketObservation) -> QuoteDecision:
        ts = obs.tick_size
        skew = obs.inventory * self.cfg.inv_skew_ticks_per_lot * ts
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
        self._var_ewma = 0.0

    def reset(self) -> None:
        self._prev_mid = None
        self._var_ewma = 0.0

    def on_tick(self, obs: MarketObservation) -> QuoteDecision:
        ts = obs.tick_size
        mid = obs.mid_price
        if self._prev_mid is None:
            self._prev_mid = mid
            self._var_ewma = (1.5 * ts) ** 2
        else:
            dm = mid - self._prev_mid
            self._prev_mid = mid
            lam = self.cfg.ewma_slow_lambda
            self._var_ewma = lam * self._var_ewma + (1.0 - lam) * (dm * dm)

        sigma = math.sqrt(max(self._var_ewma, (0.5 * ts) ** 2))
        tau_eff = max(0.30, 1.0 - 0.5 * (obs.tick / max(1, obs.total_ticks)))
        sigma_h2 = (sigma * sigma) * self.cfg.horizon_ticks * tau_eff

        gamma = self.cfg.gamma
        kappa = self.cfg.kappa_ticks / ts
        reservation = mid - obs.inventory * gamma * sigma_h2
        delta_as = gamma * sigma_h2 + (2.0 / max(gamma, 1e-6)) * math.log1p(gamma / kappa)
        half = max(self.cfg.min_half_spread_ticks * ts, min(0.5 * delta_as, self.cfg.max_half_spread_ticks * ts))

        return self._sanitize_quotes(
            obs,
            bid_price=reservation - half,
            ask_price=reservation + half,
            bid_size=self.cfg.base_quote_size,
            ask_size=self.cfg.base_quote_size,
            vol=sigma,
            reservation=reservation,
        )


class AdversarialMarketMaker(BaseMarketMaker):
    """Toxicity-aware Avellaneda-Stoikov market maker with OFI, VPIN, jump & markout defense."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(config)
        self._vpin = _OnlineVPIN(self.cfg.vpin_bucket_volume, self.cfg.vpin_window)
        self._prev_mid: float | None = None
        self._var_fast = 0.0
        self._var_slow = 0.0
        self._drift = 0.0
        self._ofi_ewma = 0.0
        self._vol_scale = 20.0
        self._prev_bb: int | None = None
        self._prev_bb_sz = 0
        self._prev_ba: int | None = None
        self._prev_ba_sz = 0
        self._peak_equity: float | None = None
        self._pending_markouts: deque[tuple[int, int, float, int]] = deque()
        self._markout_ewma = 0.0
        self._circuit_breaker_tripped = False

    def reset(self) -> None:
        self._vpin.reset()
        self._prev_mid = None
        self._var_fast = 0.0
        self._var_slow = 0.0
        self._drift = 0.0
        self._ofi_ewma = 0.0
        self._vol_scale = 20.0
        self._prev_bb = None
        self._prev_bb_sz = 0
        self._prev_ba = None
        self._prev_ba_sz = 0
        self._peak_equity = None
        self._pending_markouts.clear()
        self._markout_ewma = 0.0
        self._circuit_breaker_tripped = False

    def _update_book_ofi(self, obs: MarketObservation) -> float:
        bb = obs.best_bid_ticks
        ba = obs.best_ask_ticks
        bb_sz = obs.best_bid_size
        ba_sz = obs.best_ask_size

        book_ofi = 0.0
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
            realized = side_sign * (obs.mid_price - fill_price)
            self._markout_ewma = 0.80 * self._markout_ewma + 0.20 * realized

        if self._markout_ewma < -0.25 * obs.tick_size:
            return min(2.0, abs(self._markout_ewma) / obs.tick_size)
        return 0.0

    def on_tick(self, obs: MarketObservation) -> QuoteDecision:
        ts = obs.tick_size
        mid = obs.mid_price

        if self._prev_mid is None:
            self._prev_mid = mid
            self._var_fast = (1.4 * ts) ** 2
            self._var_slow = (1.4 * ts) ** 2
            self._peak_equity = obs.equity
            dm = 0.0
            jump_ratio = 0.0
        else:
            dm = mid - self._prev_mid
            self._prev_mid = mid
            sigma_slow_prev = math.sqrt(max(self._var_slow, (0.5 * ts) ** 2))
            jump_ratio = abs(dm) / max(sigma_slow_prev, ts)
            lf = self.cfg.ewma_fast_lambda
            ls = self.cfg.ewma_slow_lambda
            self._var_fast = lf * self._var_fast + (1.0 - lf) * (dm * dm)
            self._var_slow = ls * self._var_slow + (1.0 - ls) * (dm * dm)

        self._drift = 0.72 * self._drift + 0.28 * dm
        sigma_tick = math.sqrt(max(self._var_fast, self._var_slow, (0.5 * ts) ** 2))

        book_ofi = self._update_book_ofi(obs)
        depth_ref = max(1.0, float(obs.total_volume_tick) + 0.25 * float(obs.best_bid_size + obs.best_ask_size))
        self._vol_scale = 0.88 * self._vol_scale + 0.12 * depth_ref
        raw_ofi = (0.78 * float(obs.signed_volume_tick) + 0.22 * book_ofi) / max(self._vol_scale, 1.0)
        self._ofi_ewma = self.cfg.ofi_alpha * raw_ofi + (1.0 - self.cfg.ofi_alpha) * self._ofi_ewma
        ofi_signal = math.tanh(self._ofi_ewma * 1.45)

        vpin = self._vpin.update(obs.buy_volume_tick, obs.sell_volume_tick)
        # Immediate tick-level burst guard so large directional sweeps register on onset tick.
        if obs.total_volume_tick >= 14:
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
                    bid_price=mid - 10.0 * ts,
                    ask_price=ask_px,
                    bid_size=0,
                    ask_size=min(inv, self.cfg.base_quote_size * 2),
                    allow_cross_ask=True,
                    circuit_breaker_active=True,
                    vpin=vpin,
                    ofi=ofi_signal,
                    vol=sigma_tick,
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
                    vol=sigma_tick,
                    reservation=mid,
                )
            return self._sanitize_quotes(
                obs,
                bid_price=mid - 5.0 * ts,
                ask_price=mid + 5.0 * ts,
                bid_size=0,
                ask_size=0,
                circuit_breaker_active=True,
                vpin=vpin,
                ofi=ofi_signal,
                vol=sigma_tick,
                reservation=mid,
            )

        # Dynamic Avellaneda-Stoikov + Toxicity Shield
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
        sigma_h2 = (sigma_tick * sigma_tick) * self.cfg.horizon_ticks * tau_eff
        kappa = self.cfg.kappa_ticks / ts

        delta_as = gamma_eff * sigma_h2 + (2.0 / max(gamma_eff, 1e-6)) * math.log1p(gamma_eff / kappa)
        half_as = max(self.cfg.min_half_spread_ticks * ts, 0.5 * delta_as)

        r_as = mid - obs.inventory * gamma_eff * sigma_h2
        r_adj = r_as + (self.cfg.ofi_skew_coeff * ofi_signal * sigma_tick) + (self.cfg.drift_skew_coeff * self._drift)

        ask_tox = max(0.0, ofi_signal)
        bid_tox = max(0.0, -ofi_signal)
        # Apply toxicity spread shield only above calm baseline threshold so benign spread capture stays competitive.
        tox_intensity = tox_excess + 0.35 * min(jump_excess, 3.0) + 0.30 * markout_penalty

        bid_half = half_as * (1.0 + self.cfg.tox_spread_beta * tox_intensity * (0.25 + bid_tox))
        ask_half = half_as * (1.0 + self.cfg.tox_spread_beta * tox_intensity * (0.25 + ask_tox))

        max_half = self.cfg.max_half_spread_ticks * ts
        bid_half = min(max_half, max(self.cfg.min_half_spread_ticks * ts, bid_half))
        ask_half = min(max_half, max(self.cfg.min_half_spread_ticks * ts, ask_half))

        # Size fading under toxicity, jumps, and soft drawdown
        vpin_fade = max(0.18, 1.0 - 0.85 * max(0.0, vpin - 0.28) / 0.72)
        jump_fade = 1.0 / (1.0 + 0.50 * jump_excess)
        dd_fade = 0.5 if dd_pct >= self.cfg.soft_drawdown_pct else 1.0
        eff_size = max(self.cfg.min_quote_size, int(round(self.cfg.base_quote_size * vpin_fade * jump_fade * dd_fade)))

        bid_size = eff_size
        ask_size = eff_size

        # Asymmetric toxic-side fading / pulling while preserving inventory-reducing quotes
        if bid_tox > 0.30 and vpin > self.cfg.vpin_threshold + 0.08:
            if obs.inventory >= 0 and vpin > 0.60 and bid_tox > 0.50:
                bid_size = 0
            else:
                bid_size = max(1, int(round(eff_size * (1.0 - 0.65 * bid_tox))))
        if ask_tox > 0.30 and vpin > self.cfg.vpin_threshold + 0.08:
            if obs.inventory <= 0 and vpin > 0.60 and ask_tox > 0.50:
                ask_size = 0
            else:
                ask_size = max(1, int(round(eff_size * (1.0 - 0.65 * ask_tox))))

        # Urgent inventory-unwinding boost when holding risky inventory near bounds
        allow_cross_bid = False
        allow_cross_ask = False
        if obs.inventory > int(0.75 * self.cfg.max_inventory) or (obs.inventory > 0 and bid_tox > 0.45 and vpin > 0.48):
            ask_size = min(self.cfg.base_quote_size * 2, obs.inventory + self.cfg.base_quote_size)
            ask_half = min(ask_half, ts)
            if obs.inventory > int(0.85 * self.cfg.max_inventory):
                allow_cross_ask = True
        elif obs.inventory < -int(0.75 * self.cfg.max_inventory) or (obs.inventory < 0 and ask_tox > 0.45 and vpin > 0.48):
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
            vol=sigma_tick,
            reservation=r_adj,
        )
