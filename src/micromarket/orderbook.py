"""Price-time-priority limit order book with continuous-double-auction matching.

The foundational, correctness-critical piece of the micromarket vehicle. Prices are
integer ticks (avoids float-comparison bugs in matching); quantities are integers.
Matching follows standard exchange rules:

- **Price priority:** an incoming buy matches the lowest-priced asks first (and a
  sell matches the highest-priced bids first).
- **Time priority:** within a price level, the oldest resting order fills first (FIFO).
- **Partial fills:** an order may fill against several resting orders and/or leave a
  resting remainder.

A marketable limit order (buy priced >= best ask, or sell priced <= best bid) is
matched immediately on arrival (continuous double auction); any unfilled remainder
rests in the book. A market order matches against the best available prices until
filled or the book is exhausted.

Stdlib-only (Python 3.7+). Correctness is prioritised over speed.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional


@dataclass
class Order:
    id: int
    side: str          # 'buy' or 'sell'
    price: Optional[int]  # tick price for limit orders; None for market orders
    qty: int           # remaining quantity (mutated as it fills)
    time: int          # arrival sequence number (for time priority)


@dataclass
class Trade:
    price: int
    qty: int
    buy_id: int
    sell_id: int
    time: int
    aggressor: str     # side of the incoming (aggressing) order


@dataclass
class LimitOrderBook:
    """A single-asset limit order book. Not thread-safe; single-writer."""
    bids: Dict[int, Deque[Order]] = field(default_factory=dict)   # price -> FIFO queue
    asks: Dict[int, Deque[Order]] = field(default_factory=dict)
    _orders: Dict[int, Order] = field(default_factory=dict)       # id -> Order (resting)
    _next_id: int = 1
    _time: int = 0

    # ---- inspection -------------------------------------------------------
    def best_bid(self) -> Optional[int]:
        return max(self.bids) if self.bids else None

    def best_ask(self) -> Optional[int]:
        return min(self.asks) if self.asks else None

    def mid(self) -> Optional[float]:
        b, a = self.best_bid(), self.best_ask()
        return (b + a) / 2.0 if b is not None and a is not None else None

    def spread(self) -> Optional[int]:
        b, a = self.best_bid(), self.best_ask()
        return (a - b) if b is not None and a is not None else None

    def depth(self, side: str, price: int) -> int:
        book = self.bids if side == "buy" else self.asks
        return sum(o.qty for o in book.get(price, ()))

    def total_volume(self, side: str) -> int:
        book = self.bids if side == "buy" else self.asks
        return sum(o.qty for q in book.values() for o in q)

    # ---- internal helpers -------------------------------------------------
    def _rest(self, order: Order) -> None:
        book = self.bids if order.side == "buy" else self.asks
        book.setdefault(order.price, deque()).append(order)
        self._orders[order.id] = order

    def _remove_if_empty(self, book: Dict[int, Deque[Order]], price: int) -> None:
        if price in book and not book[price]:
            del book[price]

    def _match(self, incoming: Order) -> List[Trade]:
        """Match an incoming order against the opposite side. Mutates incoming.qty
        and the resting book; returns the trades generated."""
        trades: List[Trade] = []
        if incoming.side == "buy":
            opp = self.asks
            crossable = lambda best: incoming.price is None or best <= incoming.price
            best_fn = lambda: min(opp) if opp else None
        else:
            opp = self.bids
            crossable = lambda best: incoming.price is None or best >= incoming.price
            best_fn = lambda: max(opp) if opp else None

        while incoming.qty > 0:
            best = best_fn()
            if best is None or not crossable(best):
                break
            level = opp[best]
            while level and incoming.qty > 0:
                resting = level[0]
                fill = min(incoming.qty, resting.qty)
                # trade executes at the resting (passive) order's price
                buy_id = incoming.id if incoming.side == "buy" else resting.id
                sell_id = resting.id if incoming.side == "buy" else incoming.id
                trades.append(Trade(price=best, qty=fill, buy_id=buy_id,
                                    sell_id=sell_id, time=self._time,
                                    aggressor=incoming.side))
                incoming.qty -= fill
                resting.qty -= fill
                if resting.qty == 0:
                    level.popleft()
                    self._orders.pop(resting.id, None)
            self._remove_if_empty(opp, best)
        return trades

    # ---- public API -------------------------------------------------------
    def add_limit_order(self, side: str, price: int, qty: int) -> "OrderResult":
        """Submit a limit order. Marketable portion matches immediately (CDA);
        remainder rests. Returns the trades and the resting order id (if any)."""
        assert side in ("buy", "sell"), side
        assert qty > 0 and price is not None
        # Reject non-positive prices at the engine boundary. The agent/market layer is
        # responsible for generating prices on a positive grid (see the ZI driver); this
        # assert guarantees a walk toward 0 surfaces as an error, not a silent artifact.
        assert price > 0, "price must be positive, got %r" % price
        self._time += 1
        order = Order(id=self._next_id, side=side, price=price, qty=qty, time=self._time)
        self._next_id += 1
        trades = self._match(order)
        resting_id = None
        if order.qty > 0:
            self._rest(order)
            resting_id = order.id
        return OrderResult(order_id=order.id, trades=trades,
                           filled=qty - order.qty, resting_id=resting_id)

    def submit_market_order(self, side: str, qty: int) -> "OrderResult":
        """Submit a market order: match against best prices until filled or book
        exhausted. Never rests."""
        assert side in ("buy", "sell"), side
        assert qty > 0
        self._time += 1
        order = Order(id=self._next_id, side=side, price=None, qty=qty, time=self._time)
        self._next_id += 1
        trades = self._match(order)
        return OrderResult(order_id=order.id, trades=trades,
                           filled=qty - order.qty, resting_id=None)

    def cancel(self, order_id: int) -> bool:
        """Cancel a resting order by id. Returns True if it was found and removed."""
        order = self._orders.get(order_id)
        if order is None:
            return False
        book = self.bids if order.side == "buy" else self.asks
        level = book.get(order.price)
        if level and order in level:
            level.remove(order)
            self._remove_if_empty(book, order.price)
        self._orders.pop(order_id, None)
        return True


@dataclass
class OrderResult:
    order_id: int
    trades: List[Trade]
    filled: int                 # quantity that executed immediately
    resting_id: Optional[int]   # id of the remainder resting in the book, if any
