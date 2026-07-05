"""Engine-agnostic Market interface + a continuous-double-auction (CDA) implementation.

Built interface-first (per the design review) so agent drivers cannot couple to
CDA-only observables: an agent only ever sees an `Observation` that *both* the CDA and
the (later) frequent-batch-auction engine can honestly produce. The clock counts order
ARRIVALS (events), giving a common event-time across engines so a herding window `w`
means the same physical horizon under either design.
"""
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Optional

from .orderbook import LimitOrderBook, OrderResult


@dataclass
class Observation:
    clock: int                     # event-time (order-arrival count)
    mid: Optional[float]           # engine-honest reference (CDA: mid; FBA: last clear)
    last_price: Optional[int]      # last trade / clearing price
    ofi_w: int                     # signed order-flow imbalance over the window (buy +, sell -)
    best_bid: Optional[int]
    best_ask: Optional[int]


class Market(ABC):
    """What every matching engine must expose to agents. Agents see nothing else."""

    @abstractmethod
    def submit_limit(self, side: str, price: int, qty: int) -> OrderResult: ...
    @abstractmethod
    def submit_market(self, side: str, qty: int) -> OrderResult: ...
    @abstractmethod
    def cancel(self, order_id: int) -> bool: ...
    @abstractmethod
    def observe(self, window: int) -> Observation: ...


class ContinuousDoubleAuction(Market):
    """CDA: every order matches immediately against the book (via LimitOrderBook)."""

    def __init__(self, max_window: int = 10000):
        self.book = LimitOrderBook()
        self.clock = 0
        self.last_price: Optional[int] = None
        self._tape = deque()          # (clock, signed_volume) of executed trades
        self._max_window = max_window

    def _record(self, result: OrderResult) -> None:
        for t in result.trades:
            sign = +1 if t.aggressor == "buy" else -1
            self._tape.append((self.clock, sign * t.qty))
            self.last_price = t.price
        # prune tape older than the longest window we'd ever query
        cutoff = self.clock - self._max_window
        while self._tape and self._tape[0][0] <= cutoff:
            self._tape.popleft()

    def submit_limit(self, side, price, qty):
        self.clock += 1
        r = self.book.add_limit_order(side, price, qty)
        self._record(r)
        return r

    def submit_market(self, side, qty):
        self.clock += 1
        r = self.book.submit_market_order(side, qty)
        self._record(r)
        return r

    def cancel(self, order_id):
        return self.book.cancel(order_id)

    def observe(self, window):
        cutoff = self.clock - window
        ofi = sum(v for (c, v) in self._tape if c > cutoff)
        return Observation(clock=self.clock, mid=self.book.mid(),
                           last_price=self.last_price, ofi_w=ofi,
                           best_bid=self.book.best_bid(), best_ask=self.book.best_ask())
