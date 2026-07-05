# micromarket — foundation validation (Phase 1–2)

Provenance for the CDA + ZI baseline. Every claim here is reproducible from the
scripts noted; regenerate before citing in a paper.

## Order book / CDA matching (`orderbook.py`)
`test_orderbook.py` — **11/11 pass**, including a quantity-conservation invariant over
2000 random orders (units in = units resting + units traded, per side). Covers price
priority, FIFO time priority, partial fills, market-order sweeps, passive-price
execution (price improvement), and cancellation. Non-positive prices are rejected at
the engine boundary.

## ZI baseline on CDA — corrected gates (per design review)
Config: `ZIParams()` defaults (p_market=0.15, p_cancel=0.05, band=4, ref0=1000,
**sigma_f=0.05**), 300k events, 20k burn-in, on `ContinuousDoubleAuction`.

| Gate | Target | Result | Pass |
|---|---|---|---|
| Spread | stationary & bounded | mean 3.34, stationary across halves | ✓ |
| Depth | stable, ~balanced | ~2650 bid / 2440 ask | ✓ |
| Price impact | concave / sublinear in size | impact/size falls 0.42→0.07 over size 1→32 | ✓ |
| Diffusion | diffusive at long lags; short-lag reversion ok | Var/k reverts at short lags, **flattens** at k≳16k (0.0010→0.0009); price tracks a random-walk fundamental (corr 0.90), not pinned | ✓ |

**NOT expected of ZI (and not claimed):** fat-tailed returns / volatility clustering —
these require feedback and are the *herding layer's* expected outputs (a validation that
herding does something real), per Farmer–Patelli–Zovko / Smith et al.

### Design note: the fundamental random walk
Noise traders anchor limit-order prices to a slowly random-walking **fundamental value**
(`sigma_f`), not the current mid. Anchoring to the mid pinned the price at all horizons
(Hurst≈0.10 — a fixed, non-diffusive level), which would make any "herding creates
trends" result trivial. With `sigma_f=0.05` the baseline mid diffuses at long lags while
the spread stays tight; the reversion→diffusion crossover sits at long lags (realistic).
`sigma_f` is the knob if a shorter crossover is wanted (0.10 tested — wider, noisier
spread; 0.30 — spread breaks). This is a baseline calibration parameter the loop may
revisit.

## Scripts (in scratchpad; promote into `src/micromarket/` if reused)
- ZI gate suite (spread/depth/impact/diffusion), long-lag diffusion probe, sigma_f calibration.

## Status
CDA + ZI foundation **validated**. Next: FBA engine (+ τ→0 regression test), then the
herding layer (+ scrambled-sign null), then the ablation ladder — under the hardened
research loop.
