"""Domain types, tick-quantization utilities, and accounting structures."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class Side(str, Enum):
    """Order book side."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """Supported execution order types."""

    LIMIT = "LIMIT"
    MARKET = "MARKET"


class Regime(str, Enum):
    """Microstructure market regime states."""

    CALM = "CALM"
    TRENDING = "TRENDING"
    TOXIC_SWEEP = "TOXIC_SWEEP"
    LATENCY_ARB = "LATENCY_ARB"
    FLASH_CRASH = "FLASH_CRASH"


def price_to_ticks(price: float, tick_size: float) -> int:
    """Convert a floating price to exact integer ticks."""
    if not math.isfinite(price) or price <= 0.0:
        raise ValueError(f"Price must be positive and finite, got {price!r}")
    if not math.isfinite(tick_size) or tick_size <= 0.0:
        raise ValueError(f"Tick size must be positive and finite, got {tick_size!r}")
    return max(1, int(round(price / tick_size)))


def ticks_to_price(ticks: int, tick_size: float) -> float:
    """Convert exact integer ticks back to a quantized price."""
    return round(ticks * tick_size, 8)


@dataclass(slots=True)
class Order:
    """Mutable resting or incoming order tracked by the Limit Order Book."""

    order_id: int
    owner_id: str
    side: Side
    price_ticks: int
    qty: int
    orig_qty: int
    order_type: OrderType
    timestamp: int


@dataclass(slots=True, frozen=True)
class Trade:
    """Immutable trade execution record emitted by the Limit Order Book."""

    trade_id: int
    tick: int
    price_ticks: int
    price: float
    qty: int
    maker_order_id: int
    taker_order_id: int
    maker_id: str
    taker_id: str
    aggressor_side: Side
    maker_fee: float
    taker_fee: float
    mid_at_fill: float
    latent_value_at_fill: float = 0.0


@dataclass(slots=True, frozen=True)
class OrderResult:
    """Result returned synchronously upon order submission."""

    order_id: int
    filled_qty: int
    remaining_qty: int
    resting: bool
    trades: tuple[Trade, ...]
    cancelled_self_match_qty: int = 0


@dataclass(slots=True)
class AccountState:
    """Exact per-participant cash, inventory, and fee ledger."""

    owner_id: str
    initial_cash: float
    cash: float
    inventory: int = 0
    cumulative_fees: float = 0.0
    total_bought_qty: int = 0
    total_sold_qty: int = 0
    total_notional_traded: float = 0.0
    num_fills: int = 0
    maker_fills: int = 0
    taker_fills: int = 0

    def equity(self, mark_price: float) -> float:
        """Compute exact mark-to-market equity: Cash + Inventory * Mark."""
        return self.cash + self.inventory * mark_price

    def apply_fill(
        self,
        side: Side,
        qty: int,
        price: float,
        fee: float,
        is_maker: bool,
    ) -> None:
        """Apply an atomic trade fill to cash, inventory, and fee counters."""
        if qty <= 0:
            raise ValueError(f"Fill qty must be positive, got {qty}")
        notional = qty * price
        if side is Side.BUY:
            self.cash -= notional + fee
            self.inventory += qty
            self.total_bought_qty += qty
        else:
            self.cash += notional - fee
            self.inventory -= qty
            self.total_sold_qty += qty
        self.cumulative_fees += fee
        self.total_notional_traded += notional
        self.num_fills += 1
        if is_maker:
            self.maker_fills += 1
        else:
            self.taker_fills += 1


@dataclass(slots=True, frozen=True)
class MarketObservation:
    """Strictly causal public market snapshot and private account view at tick t."""

    tick: int
    total_ticks: int
    tick_size: float
    best_bid_ticks: int | None
    best_ask_ticks: int | None
    best_bid_size: int
    best_ask_size: int
    mid_price: float
    spread_ticks: int
    last_trade_price: float
    buy_volume_tick: int
    sell_volume_tick: int
    total_volume_tick: int
    signed_volume_tick: int
    inventory: int
    cash: float
    equity: float
    own_fills_tick: tuple[Trade, ...] = field(default_factory=tuple)


@dataclass(slots=True, frozen=True)
class QuoteDecision:
    """Two-sided quoting action emitted by a market-making agent.

    Supports both structured attribute access and 4-tuple unpacking:
    `(bid_price, bid_size, ask_price, ask_size)`.
    """

    bid_ticks: int | None
    bid_size: int
    ask_ticks: int | None
    ask_size: int
    bid_price: float | None = None
    ask_price: float | None = None
    circuit_breaker_active: bool = False
    vpin_estimate: float = 0.0
    ofi_signal: float = 0.0
    volatility_estimate: float = 0.0
    reservation_price: float = 0.0

    def __iter__(self):
        yield self.bid_price
        yield self.bid_size
        yield self.ask_price
        yield self.ask_size

    def as_tuple(self) -> tuple[float | None, int, float | None, int]:
        """Return standard `(bid_price, bid_size, ask_price, ask_size)` tuple."""
        return (self.bid_price, self.bid_size, self.ask_price, self.ask_size)
