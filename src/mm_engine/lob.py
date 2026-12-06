"""Deterministic price-time priority Limit Order Book (LOB)."""

from __future__ import annotations

import bisect
from collections import deque

from .types import Order, OrderResult, OrderType, Side, Trade, ticks_to_price


class _BookSide:
    """Single side of the LOB using exact integer tick keys and FIFO queues.

    `sign = +1` stores buy prices as `+p` (best = max = `keys[-1]`).
    `sign = -1` stores sell prices as `-p` (best = min = `-keys[-1]`).
    Both sides maintain ascending `keys` so best price lookup and depletion are O(1).
    """

    __slots__ = ("sign", "levels", "level_qty", "keys")

    def __init__(self, sign: int) -> None:
        self.sign = sign
        self.levels: dict[int, deque[Order]] = {}
        self.level_qty: dict[int, int] = {}
        self.keys: list[int] = []

    def best_price(self) -> int | None:
        return self.sign * self.keys[-1] if self.keys else None

    def best_size(self) -> int:
        best = self.best_price()
        return self.level_qty.get(best, 0) if best is not None else 0

    def add(self, order: Order) -> None:
        p = order.price_ticks
        q = self.levels.get(p)
        if q is None:
            q = deque()
            self.levels[p] = q
            self.level_qty[p] = 0
            bisect.insort(self.keys, self.sign * p)
        q.append(order)
        self.level_qty[p] += order.qty

    def remove_qty(self, price_ticks: int, qty: int) -> None:
        new_q = self.level_qty[price_ticks] - qty
        if new_q <= 0:
            self.evict_level(price_ticks)
        else:
            self.level_qty[price_ticks] = new_q

    def evict_level(self, price_ticks: int) -> None:
        self.level_qty.pop(price_ticks, None)
        self.levels.pop(price_ticks, None)
        key = self.sign * price_ticks
        if self.keys and self.keys[-1] == key:
            self.keys.pop()
            return
        idx = bisect.bisect_left(self.keys, key)
        if idx < len(self.keys) and self.keys[idx] == key:
            self.keys.pop(idx)

    def top_levels(self, count: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for key in reversed(self.keys[-count:]):
            p = self.sign * key
            q = self.level_qty.get(p, 0)
            if q > 0:
                out.append((p, q))
        return out


class LimitOrderBook:
    """FIFO price-time priority Limit Order Book with exact integer tick levels."""

    def __init__(
        self,
        tick_size: float = 0.01,
        maker_fee_bps: float = -0.5,
        taker_fee_bps: float = 2.0,
        reference_mid: float = 100.0,
    ) -> None:
        if tick_size <= 0.0:
            raise ValueError("tick_size must be positive")
        self.tick_size = float(tick_size)
        self.maker_fee_bps = float(maker_fee_bps)
        self.taker_fee_bps = float(taker_fee_bps)
        self._last_mid = float(reference_mid)
        self._last_trade_price = float(reference_mid)

        self._buy_side = _BookSide(1)
        self._sell_side = _BookSide(-1)
        self._orders: dict[int, Order] = {}
        self._next_order_id = 1
        self._next_trade_id = 1

    @property
    def last_trade_price(self) -> float:
        return self._last_trade_price

    def best_bid_ticks(self) -> int | None:
        return self._buy_side.best_price()

    def best_ask_ticks(self) -> int | None:
        return self._sell_side.best_price()

    def best_bid_size(self) -> int:
        return self._buy_side.best_size()

    def best_ask_size(self) -> int:
        return self._sell_side.best_size()

    def mid_price(self) -> float:
        bb = self._buy_side.best_price()
        ba = self._sell_side.best_price()
        if bb is not None and ba is not None:
            self._last_mid = ticks_to_price(bb + ba, self.tick_size) * 0.5
        elif bb is not None:
            self._last_mid = ticks_to_price(bb, self.tick_size)
        elif ba is not None:
            self._last_mid = ticks_to_price(ba, self.tick_size)
        return self._last_mid

    def spread_ticks(self) -> int:
        bb = self._buy_side.best_price()
        ba = self._sell_side.best_price()
        if bb is None or ba is None:
            return 0
        return max(0, ba - bb)

    def l2_depth(self, levels: int = 5) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        return self._buy_side.top_levels(levels), self._sell_side.top_levels(levels)

    def active_order_count(self) -> int:
        return len(self._orders)

    def get_order(self, order_id: int) -> Order | None:
        return self._orders.get(order_id)

    def cancel_order(self, order_id: int) -> int:
        """Cancel a resting order in O(1) time. Returns cancelled remaining qty."""
        order = self._orders.pop(order_id, None)
        if order is None or order.qty <= 0:
            return 0
        cancelled = order.qty
        order.qty = 0
        book_side = self._buy_side if order.side is Side.BUY else self._sell_side
        book_side.remove_qty(order.price_ticks, cancelled)
        return cancelled

    def cancel_owner_orders(self, order_ids: list[int] | tuple[int, ...]) -> int:
        """Cancel a list of resting order IDs and return total cancelled qty."""
        total = 0
        for oid in order_ids:
            total += self.cancel_order(oid)
        return total

    def submit_limit_order(
        self,
        owner_id: str,
        side: Side,
        price_ticks: int,
        qty: int,
        tick: int,
        *,
        post_only: bool = False,
        ioc: bool = False,
        prevent_self_match: bool = True,
        latent_value: float = 0.0,
    ) -> OrderResult:
        """Submit a limit order; crosses eligible opposite levels before resting."""
        if price_ticks <= 0:
            raise ValueError(f"Limit price_ticks must be positive, got {price_ticks}")
        if qty <= 0:
            raise ValueError(f"Order qty must be positive, got {qty}")

        order_id = self._next_order_id
        self._next_order_id += 1

        opp_side = self._sell_side if side is Side.BUY else self._buy_side
        if post_only:
            opp_best = opp_side.best_price()
            if opp_best is not None and opp_side.sign * price_ticks <= opp_side.sign * opp_best:
                return OrderResult(
                    order_id=order_id,
                    filled_qty=0,
                    remaining_qty=0,
                    resting=False,
                    trades=(),
                )

        remaining, trades, smp_qty = self._match_incoming(
            taker_order_id=order_id,
            owner_id=owner_id,
            side=side,
            opp_side=opp_side,
            limit_price_ticks=price_ticks,
            qty=qty,
            tick=tick,
            prevent_self_match=prevent_self_match,
            latent_value=latent_value,
        )

        resting = False
        if remaining > 0 and not ioc:
            order = Order(
                order_id=order_id,
                owner_id=owner_id,
                side=side,
                price_ticks=price_ticks,
                qty=remaining,
                orig_qty=qty,
                order_type=OrderType.LIMIT,
                timestamp=tick,
            )
            self._orders[order_id] = order
            own_side = self._buy_side if side is Side.BUY else self._sell_side
            own_side.add(order)
            resting = True

        self.mid_price()
        return OrderResult(
            order_id=order_id,
            filled_qty=qty - remaining,
            remaining_qty=remaining if not ioc else 0,
            resting=resting,
            trades=tuple(trades),
            cancelled_self_match_qty=smp_qty,
        )

    def submit_market_order(
        self,
        owner_id: str,
        side: Side,
        qty: int,
        tick: int,
        *,
        prevent_self_match: bool = True,
        latent_value: float = 0.0,
    ) -> OrderResult:
        """Submit an immediate-or-cancel market order against resting book liquidity."""
        if qty <= 0:
            raise ValueError(f"Market order qty must be positive, got {qty}")

        order_id = self._next_order_id
        self._next_order_id += 1

        opp_side = self._sell_side if side is Side.BUY else self._buy_side
        remaining, trades, smp_qty = self._match_incoming(
            taker_order_id=order_id,
            owner_id=owner_id,
            side=side,
            opp_side=opp_side,
            limit_price_ticks=None,
            qty=qty,
            tick=tick,
            prevent_self_match=prevent_self_match,
            latent_value=latent_value,
        )
        self.mid_price()
        return OrderResult(
            order_id=order_id,
            filled_qty=qty - remaining,
            remaining_qty=remaining,
            resting=False,
            trades=tuple(trades),
            cancelled_self_match_qty=smp_qty,
        )

    def _match_incoming(
        self,
        *,
        taker_order_id: int,
        owner_id: str,
        side: Side,
        opp_side: _BookSide,
        limit_price_ticks: int | None,
        qty: int,
        tick: int,
        prevent_self_match: bool,
        latent_value: float,
    ) -> tuple[int, list[Trade], int]:
        remaining = qty
        trades: list[Trade] = []
        smp_qty = 0

        while remaining > 0:
            best_price = opp_side.best_price()
            if best_price is None:
                break
            if (
                limit_price_ticks is not None
                and opp_side.sign * limit_price_ticks > opp_side.sign * best_price
            ):
                break

            level_q = opp_side.levels[best_price]
            while level_q and remaining > 0:
                maker = level_q[0]
                if maker.qty <= 0:
                    level_q.popleft()
                    continue
                if prevent_self_match and maker.owner_id == owner_id:
                    cancelled = maker.qty
                    smp_qty += cancelled
                    maker.qty = 0
                    level_q.popleft()
                    self._orders.pop(maker.order_id, None)
                    opp_side.level_qty[best_price] -= cancelled
                    continue

                mid_now = self.mid_price()
                fill_qty = remaining if remaining < maker.qty else maker.qty
                fill_price = ticks_to_price(best_price, self.tick_size)
                notional = fill_qty * fill_price
                maker_fee = notional * (self.maker_fee_bps / 10_000.0)
                taker_fee = notional * (self.taker_fee_bps / 10_000.0)

                maker.qty -= fill_qty
                remaining -= fill_qty
                opp_side.level_qty[best_price] -= fill_qty
                self._last_trade_price = fill_price

                trades.append(
                    Trade(
                        trade_id=self._next_trade_id,
                        tick=tick,
                        price_ticks=best_price,
                        price=fill_price,
                        qty=fill_qty,
                        maker_order_id=maker.order_id,
                        taker_order_id=taker_order_id,
                        maker_id=maker.owner_id,
                        taker_id=owner_id,
                        aggressor_side=side,
                        maker_fee=maker_fee,
                        taker_fee=taker_fee,
                        mid_at_fill=mid_now,
                        latent_value_at_fill=latent_value,
                    )
                )
                self._next_trade_id += 1

                if maker.qty == 0:
                    level_q.popleft()
                    self._orders.pop(maker.order_id, None)

            while level_q and level_q[0].qty <= 0:
                level_q.popleft()
            if opp_side.level_qty.get(best_price, 0) <= 0:
                opp_side.evict_level(best_price)

        return remaining, trades, smp_qty
