"""Agent order flow: a zero-intelligence (ZI) baseline + an optional herding (chartist) hook.

Flow-level agents (no budgets/inventory — stated, per design review): each event is a
fresh order-generation decision, not a persistent strategic agent.

Two populations:
- **Noise / ZI traders** anchor limit prices to a random-walking FUNDAMENTAL value. They
  are the implicit restoring force (elastic liquidity around fair value) and make the
  baseline mid diffusive at long lags.
- **Herders / chartists** (a fraction phi of orders) CHASE PRICE, not value: their limit
  prices anchor to the CURRENT MID (`anchor="mid"`), and their side follows a positive-
  feedback signal — by default recent PRICE MOMENTUM (buy when the mid just rose):
      P(buy) = 1/2 + (kappa/2) * tanh(signal / scale)
  This is the standard DeLong/Lux-Marchesi positive-feedback trader.

DESIGN HISTORY (why this shape): the first version anchored herd prices to the
*fundamental* and used the OFI signal. Two independent referees + an anchor-ablation
diagnostic showed that made "following the signal" equivalent to (degraded)
fundamentalism — herders were placing orders at the true value, so the result
("herding stabilises") was carried by the placement tether, not the signal, and was
substantially built into the model. The fix: herders anchor to the CURRENT PRICE, and
use price momentum. `signal="ofi"` and `anchor="fundamental"` remain available only to
reproduce that superseded diagnostic; the DEFAULT is the corrected chartist.

`scrambled=True` = a directional-correlation control: herd orders keep the herd anchor
but take a RANDOM side (kappa disabled). NB: with herders differing from noise only in
anchor+direction, this is close to baseline in distribution — treat it as a plain "is it
the side-correlation that matters?" control, NOT as an order-mix/liquidity-drain null.
"""
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional

from .market import Market


@dataclass
class ZIParams:
    p_market: float = 0.15     # prob an event is a market order (else limit)
    p_cancel: float = 0.05     # prob an event cancels a random resting order instead
    band: int = 4              # limit prices scattered within +/- band ticks of the reference
    ref0: int = 1000           # initial fundamental/reference price (ticks)
    sigma_f: float = 0.05      # fundamental random-walk vol per event (0 => pinned reference)
                               # 0.05 validated: tight stationary spread + long-lag diffusion
    # Noise traders anchor to a random-walking FUNDAMENTAL value, not the current mid.
    # This makes the baseline mid diffusive at long lags (tracks the fundamental) with
    # short-lag microstructure reversion, instead of being pinned to itself. A pinned
    # baseline would make any "herding creates trends" result trivial.


@dataclass
class HerdParams:
    phi: float = 0.0                     # fraction of orders that are herd (chartist) orders
    kappa: float = 0.0                   # herding strength (0..1)
    window: int = 200                    # signal window in event-time
    scale: float = 2.0                   # signal normalisation inside tanh (price-momentum: ticks;
                                         # 2.0 ~ baseline 200-event mid-move std => responsive signal)
    signal: str = "price_momentum"       # "price_momentum" (default, corrected) or "ofi" (superseded)
    anchor: str = "mid"                  # herd price anchor: "mid" (chase price) or "fundamental" (superseded)
    scrambled: bool = False              # directional-correlation control: herd anchor, random side


def run(market: Market, n_events: int, zi: ZIParams = ZIParams(),
        herd: Optional[HerdParams] = None, seed: int = 0, burn_in: int = 0):
    """Drive `market` with ZI (+ optional herding) flow for `n_events`; return series
    (mid, spread, last_price, depth, herd-side prob) recorded after `burn_in` events."""
    rng = random.Random(seed)
    resting = []                # ids of our resting limit orders (for cancellation)
    fundamental = float(zi.ref0)  # random-walking anchor for noise-trader order placement
    mid_hist = deque(maxlen=(herd.window + 1) if herd else 1)  # for the price-momentum signal
    out = {"mid": [], "spread": [], "last": [], "depth_bid": [], "depth_ask": [],
           "pbuy": [], "fundamental": []}

    for e in range(n_events):
        # fundamental value random walk (the diffusive anchor)
        if zi.sigma_f > 0:
            fundamental = max(1.0, fundamental + rng.gauss(0.0, zi.sigma_f))

        # 1. cancellation
        if resting and rng.random() < zi.p_cancel:
            oid = resting[rng.randrange(len(resting))]
            if market.cancel(oid):
                resting.remove(oid)

        obs = market.observe(herd.window if herd else 1)
        cur_mid = obs.mid if obs.mid is not None else fundamental
        if herd:
            mid_hist.append(cur_mid)

        # 2. herd (chartist) vs noise: pick side AND price anchor
        pbuy = 0.5
        if herd and herd.phi > 0 and rng.random() < herd.phi:
            if herd.scrambled:
                side = "buy" if rng.random() < 0.5 else "sell"
            else:
                if herd.signal == "price_momentum":
                    past_mid = mid_hist[0] if len(mid_hist) > herd.window else cur_mid
                    sig = cur_mid - past_mid            # recent price change (ticks)
                else:                                    # "ofi" (superseded diagnostic path)
                    sig = obs.ofi_w
                pbuy = 0.5 + 0.5 * herd.kappa * math.tanh(sig / herd.scale)
                side = "buy" if rng.random() < pbuy else "sell"
            # herders CHASE PRICE: anchor to the current mid (not the fundamental)
            ref = cur_mid if herd.anchor == "mid" else fundamental
        else:
            side = "buy" if rng.random() < 0.5 else "sell"
            ref = fundamental                            # noise traders anchor to fair value

        # 3. market vs limit (shared ZI kernel; only the anchor `ref` and side differ)
        if rng.random() < zi.p_market:
            # only meaningful if the opposite side has depth
            opp_depth = (obs.best_ask is not None) if side == "buy" else (obs.best_bid is not None)
            if opp_depth:
                market.submit_market(side, 1)
            else:
                market.observe(1)  # no-op event to keep the clock advancing
        else:
            # limit price scattered symmetrically around the mid: prices inside the
            # spread narrow it; prices past the opposite touch cross and trade.
            price = int(round(ref)) + rng.randint(-zi.band, zi.band)
            price = max(1, price)
            r = market.submit_limit(side, price, 1)
            if r.resting_id is not None:
                resting.append(r.resting_id)

        if e >= burn_in:
            out["mid"].append(obs.mid)
            out["spread"].append(obs.best_ask - obs.best_bid
                                 if obs.best_bid is not None and obs.best_ask is not None else None)
            out["last"].append(obs.last_price)
            out["depth_bid"].append(market_depth(market, "buy"))
            out["depth_ask"].append(market_depth(market, "sell"))
            out["pbuy"].append(pbuy)
            out["fundamental"].append(fundamental)
    return out


def market_depth(market: Market, side: str) -> int:
    book = getattr(market, "book", None)
    return book.total_volume(side) if book is not None else 0
