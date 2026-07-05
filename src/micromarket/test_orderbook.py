"""Correctness tests for the limit order book / CDA matching engine.

Run: python3 -m pytest src/micromarket/test_orderbook.py   (or run this file directly).
Covers the subtle rules where matching engines usually break: price priority,
time priority (FIFO), partial fills, market-order sweeps, price improvement, and
cancellation.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.micromarket import LimitOrderBook


def fresh():
    return LimitOrderBook()


def test_resting_and_quotes():
    b = fresh()
    b.add_limit_order("buy", 99, 10)
    b.add_limit_order("sell", 101, 5)
    assert b.best_bid() == 99 and b.best_ask() == 101
    assert b.mid() == 100.0 and b.spread() == 2
    assert b.depth("buy", 99) == 10 and b.depth("sell", 101) == 5


def test_no_cross_no_trade():
    b = fresh()
    r1 = b.add_limit_order("buy", 99, 10)
    r2 = b.add_limit_order("sell", 100, 10)   # not marketable (100 > 99)
    assert r1.trades == [] and r2.trades == []
    assert b.best_bid() == 99 and b.best_ask() == 100


def test_marketable_limit_matches_immediately():
    b = fresh()
    b.add_limit_order("sell", 100, 5)
    r = b.add_limit_order("buy", 100, 5)      # crosses
    assert r.filled == 5 and r.resting_id is None
    assert len(r.trades) == 1 and r.trades[0].price == 100 and r.trades[0].qty == 5
    assert b.best_ask() is None and b.best_bid() is None   # book empty


def test_partial_fill_leaves_remainder():
    b = fresh()
    b.add_limit_order("sell", 100, 3)
    r = b.add_limit_order("buy", 100, 10)     # fills 3, rests 7
    assert r.filled == 3 and r.resting_id is not None
    assert b.best_bid() == 100 and b.depth("buy", 100) == 7
    assert b.best_ask() is None


def test_price_priority():
    # incoming buy should hit the CHEAPEST ask first
    b = fresh()
    b.add_limit_order("sell", 102, 5)
    b.add_limit_order("sell", 100, 5)
    b.add_limit_order("sell", 101, 5)
    r = b.submit_market_order("buy", 6)       # should take all of 100, then 1 of 101
    prices = [(t.price, t.qty) for t in r.trades]
    assert prices == [(100, 5), (101, 1)], prices
    assert b.best_ask() == 101 and b.depth("sell", 101) == 4
    assert b.depth("sell", 102) == 5


def test_time_priority_fifo():
    # two sells at the same price: the earlier one fills first
    b = fresh()
    r_a = b.add_limit_order("sell", 100, 5)   # first
    r_b = b.add_limit_order("sell", 100, 5)   # second
    r = b.submit_market_order("buy", 5)
    assert r.trades[0].sell_id == r_a.order_id   # oldest filled
    # r_b remains fully resting
    assert b.depth("sell", 100) == 5
    r2 = b.submit_market_order("buy", 5)
    assert r2.trades[0].sell_id == r_b.order_id


def test_execution_at_resting_price_improvement():
    # aggressor buys at 105 but resting ask is 100 -> trade at 100 (passive price)
    b = fresh()
    b.add_limit_order("sell", 100, 5)
    r = b.add_limit_order("buy", 105, 5)
    assert r.trades[0].price == 100


def test_market_order_exhausts_book():
    b = fresh()
    b.add_limit_order("sell", 100, 3)
    b.add_limit_order("sell", 101, 2)
    r = b.submit_market_order("buy", 10)      # only 5 available
    assert r.filled == 5
    assert b.best_ask() is None               # book swept clean
    # no resting for market orders even if unfilled
    assert r.resting_id is None


def test_sell_side_symmetry():
    b = fresh()
    b.add_limit_order("buy", 100, 5)
    b.add_limit_order("buy", 101, 5)          # best bid
    r = b.submit_market_order("sell", 6)      # hits 101 first (highest bid), then 100
    prices = [(t.price, t.qty) for t in r.trades]
    assert prices == [(101, 5), (100, 1)], prices


def test_cancel():
    b = fresh()
    r = b.add_limit_order("buy", 99, 10)
    assert b.cancel(r.order_id) is True
    assert b.best_bid() is None
    assert b.cancel(r.order_id) is False      # already gone
    # a filled order can't be cancelled
    b.add_limit_order("sell", 100, 5)
    rf = b.add_limit_order("buy", 100, 5)     # fully fills, doesn't rest
    assert b.cancel(rf.order_id) is False


def test_conservation_of_quantity():
    # every unit that leaves one side arrives on the other; trades reconcile
    import random
    rng = random.Random(0)
    b = fresh()
    submitted_buy = submitted_sell = 0
    traded = 0
    for _ in range(2000):
        side = rng.choice(["buy", "sell"])
        price = 100 + rng.randint(-5, 5)
        qty = rng.randint(1, 5)
        r = b.add_limit_order(side, price, qty)
        if side == "buy":
            submitted_buy += qty
        else:
            submitted_sell += qty
        traded += sum(t.qty for t in r.trades)
    resting_buy = b.total_volume("buy")
    resting_sell = b.total_volume("sell")
    # units in = units resting + units traded (per side)
    assert submitted_buy == resting_buy + traded
    assert submitted_sell == resting_sell + traded


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print("  ok  %s" % fn.__name__)
        passed += 1
    print("\n%d/%d tests passed" % (passed, len(fns)))


if __name__ == "__main__":
    _run()
