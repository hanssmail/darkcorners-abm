"""micromarket — an explicit market-microstructure ABM vehicle.

Phase 1: a price-time-priority limit order book with continuous-double-auction
matching. Later phases add a frequent-batch-auction engine, agent order flow
(zero-intelligence baseline + herding coupling), and market-design experiments.
"""
from .orderbook import LimitOrderBook, Order, Trade, OrderResult

__all__ = ["LimitOrderBook", "Order", "Trade", "OrderResult"]
