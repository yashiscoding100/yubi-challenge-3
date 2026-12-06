"""Unit tests for the deterministic price-time priority Limit Order Book."""

from __future__ import annotations

import math

import pytest

from src.mm_engine.lob import LimitOrderBook
from src.mm_engine.types import Side, price_to_ticks, ticks_to_price


def test_price_time_fifo_priority() -> None:
    lob = LimitOrderBook(tick_size=0.01, maker_fee_bps=-0.5, taker_fee_bps=2.0)
    p = price_to_ticks(100.00, 0.01)
    r1 = lob.submit_limit_order("mm_a", Side.SELL, p, 5, tick=1)
    r2 = lob.submit_limit_order("mm_b", Side.SELL, p, 5, tick=2)
    r3 = lob.submit_limit_order("mm_c", Side.SELL, p + 1, 5, tick=3)

    assert r1.resting and r2.resting and r3.resting
    assert lob.best_ask_ticks() == p
    assert lob.best_ask_size() == 10

    # Incoming buy of 7 shares must fill mm_a (5) completely then mm_b (2) partially.
    mkt = lob.submit_market_order("taker_1", Side.BUY, 7, tick=4)
    assert mkt.filled_qty == 7
    assert len(mkt.trades) == 2
    assert mkt.trades[0].maker_id == "mm_a"
    assert mkt.trades[0].qty == 5
    assert mkt.trades[1].maker_id == "mm_b"
    assert mkt.trades[1].qty == 2
    assert lob.best_ask_ticks() == p
    assert lob.best_ask_size() == 3


def test_cancel_middle_order_and_empty_level_eviction() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    p1 = 10000
    p2 = 9998

    o1 = lob.submit_limit_order("a", Side.BUY, p1, 4, tick=1)
    o2 = lob.submit_limit_order("b", Side.BUY, p1, 6, tick=1)
    o3 = lob.submit_limit_order("c", Side.BUY, p2, 10, tick=1)

    assert lob.best_bid_ticks() == p1
    assert lob.best_bid_size() == 10

    # Cancel first order at best bid; b remains
    assert lob.cancel_order(o1.order_id) == 4
    assert lob.cancel_order(o1.order_id) == 0  # idempotent
    assert lob.best_bid_ticks() == p1
    assert lob.best_bid_size() == 6

    # Cancel remaining order at p1; best bid falls back to p2
    assert lob.cancel_order(o2.order_id) == 6
    assert lob.best_bid_ticks() == p2
    assert lob.best_bid_size() == 10

    # Cancel o3; bid book empty
    assert lob.cancel_order(o3.order_id) == 10
    assert lob.best_bid_ticks() is None


def test_maker_rebate_taker_fee_and_partial_limit_cross() -> None:
    lob = LimitOrderBook(tick_size=0.01, maker_fee_bps=-1.0, taker_fee_bps=2.5)
    lob.submit_limit_order("maker", Side.BUY, 10000, 10, tick=1)

    # Crossing sell limit of 14 shares fills 10 and rests 4 at 100.00
    res = lob.submit_limit_order("taker", Side.SELL, 10000, 14, tick=2)
    assert res.filled_qty == 10
    assert res.remaining_qty == 4
    assert res.resting is True
    assert lob.best_ask_ticks() == 10000
    assert lob.best_ask_size() == 4

    tr = res.trades[0]
    notional = 10 * ticks_to_price(10000, 0.01)
    assert math.isclose(tr.maker_fee, -notional * 1e-4, rel_tol=1e-9)
    assert math.isclose(tr.taker_fee, notional * 2.5e-4, rel_tol=1e-9)


def test_post_only_ioc_and_self_match_prevention() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.submit_limit_order("mm", Side.SELL, 10005, 5, tick=1)
    lob.submit_limit_order("ext", Side.SELL, 10006, 8, tick=1)

    # post_only buy crossing best ask must reject cleanly
    po = lob.submit_limit_order("other", Side.BUY, 10005, 3, tick=2, post_only=True)
    assert po.filled_qty == 0 and not po.resting
    assert lob.best_ask_size() == 5

    # Self-match prevention cancels mm's own ask and matches ext at 10006
    smp = lob.submit_limit_order("mm", Side.BUY, 10006, 4, tick=3, prevent_self_match=True)
    assert smp.cancelled_self_match_qty == 5
    assert smp.filled_qty == 4
    assert smp.trades[0].maker_id == "ext"

    # IOC marketable limit fills what is crossable and expires remainder
    ioc = lob.submit_limit_order("sniper", Side.BUY, 10006, 10, tick=4, ioc=True)
    assert ioc.filled_qty == 4
    assert ioc.remaining_qty == 0
    assert ioc.resting is False
    assert lob.best_ask_ticks() is None


def test_book_never_self_crosses() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.submit_limit_order("b1", Side.BUY, 10000, 5, tick=1)
    lob.submit_limit_order("s1", Side.SELL, 10005, 5, tick=1)
    lob.submit_limit_order("b2", Side.BUY, 10010, 8, tick=2)
    bb = lob.best_bid_ticks()
    ba = lob.best_ask_ticks()
    if bb is not None and ba is not None:
        assert bb < ba
    with pytest.raises(ValueError):
        lob.submit_limit_order("bad", Side.BUY, 0, 1, tick=3)
