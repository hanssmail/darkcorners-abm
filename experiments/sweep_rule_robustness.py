"""Iteration-2 robustness check #1 (AGENDA priority 1): does the liquidity-stress
crossover + its scrambled null survive a change in the HERDING SIGNAL?

Iteration 1 established the effect under `signal="price_momentum"` (the default,
corrected chartist in `src/micromarket/agents.py`: herders anchor to the current mid and
buy/sell based on recent price momentum). `signal="ofi"` (order-flow imbalance over the
same window) is the alternative rule kept in the model for exactly this kind of check
(see agents.py docstring "DESIGN HISTORY").

Design (matches iter-1 `sweep_phase_diagram.py` conventions for comparability):
  - REDUCED grid: phi in {0.3,0.45,0.6,0.75,0.9} x kappa in {0.4,0.6,0.8,1.0}
    (phi=0/kappa=0 rows dropped: iter-1 already showed frac_none=0 there for BOTH
    signals whenever phi=0, since no herders act; that row is uninformative for a
    rule-robustness test and only adds slow scrambled/thin-herding wall-time).
  - For EACH cell: N_SEEDS_REAL real (signal=ofi) + N_SEEDS_SCR scrambled-null seeds,
    never-reused seeds, no CRN across conditions (herders are reactive).
  - Same (window, scale, n_events, burn_in, ZIParams) as iter-1's main sweep, so the
    ONLY thing that differs from the iter-1 grid at these same (phi,kappa) cells is the
    herding signal -- a clean A/B test of rule-robustness.
  - GOLD-STANDARD CHECK (reused from the cross-model referee's iter-1 diagnostic, ported
    to the ofi signal): an OPEN-LOOP SHADOW control at the (0.9,1.0) corner. We run an
    INDEPENDENT baseline market (phi=0, own book/tape) and record ITS OWN ofi_w(e) series
    over the full run (a faithful copy of agents.run's event loop). We then drive a fresh
    "shadow" market's herd side by that INDEPENDENT ofi series (mid-anchored placement is
    still the shadow market's OWN current mid -- only the SIGNAL is exogenous, severing
    the feedback loop). A REPLAY control takes the pbuy series from a REAL ofi corner run
    and replays it open-loop into a fresh market (closed-loop-generated signal, open-loop
    application). If frac_none collapses under shadow but is restored under replay, the
    feedback loop is load-bearing for the ofi rule too, not just for price-momentum.

Detached-job usage: launched via the iter-2 orchestrator (`run_iter2_all.py`) or directly
via nohup; writes raw CSV once at the end; periodic progress line to the log.
"""
import os
import sys
import csv
import math
import time
import random
import itertools
import multiprocessing as mp
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from micromarket.market import ContinuousDoubleAuction  # noqa: E402
from micromarket.agents import run as sim_run, ZIParams, HerdParams  # noqa: E402

N_EVENTS = 150000
BURN_IN = 20000
WINDOW = 200
SCALE = 2.0

PHI_GRID = [0.3, 0.45, 0.6, 0.75, 0.9]
KAPPA_GRID = [0.4, 0.6, 0.8, 1.0]
N_SEEDS_REAL = 3
N_SEEDS_SCR = 2

CORNER = (0.9, 1.0)
N_SHADOW = 3
N_REPLAY = 2

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_GRID = os.path.join(BASE, "evidence/data/rule_robustness_ofi_raw.csv")
OUT_CONTROL = os.path.join(BASE, "evidence/data/rule_robustness_ofi_shadow_raw.csv")
LOG_PATH = "/private/tmp/claude-501/-Users-jannovotny-Documents-Work-ClaudeProjects-IsingMarkets/18fb7f48-99a5-4179-8536-c3962e32660a/scratchpad/rule_robustness.log"


def frac_none_of(mids):
    return sum(1 for m in mids if m is None) / len(mids)


def one_job(args):
    phi, kappa, seed, scrambled = args
    market = ContinuousDoubleAuction(max_window=WINDOW + 10)
    zi = ZIParams()
    herd = HerdParams(phi=phi, kappa=kappa, window=WINDOW, scale=SCALE,
                       signal="ofi", scrambled=scrambled)
    out = sim_run(market, n_events=N_EVENTS, zi=zi, herd=herd, seed=seed, burn_in=BURN_IN)
    fn = frac_none_of(out["mid"])
    dev = [(m - f) for m, f in zip(out["mid"], out["fundamental"]) if m is not None]
    rms = (sum(x * x for x in dev) / len(dev)) ** 0.5 if dev else float("nan")
    return dict(phi=phi, kappa=kappa, seed=seed, scrambled=scrambled,
                signal="ofi", frac_none=fn, rms_mispricing=rms)


def build_grid_jobs():
    jobs = []
    for phi, kappa in itertools.product(PHI_GRID, KAPPA_GRID):
        base_real = 200000 + (PHI_GRID.index(phi) * len(KAPPA_GRID) + KAPPA_GRID.index(kappa)) * 100
        for s in range(N_SEEDS_REAL):
            jobs.append((phi, kappa, base_real + s, False))
        base_scr = base_real + 50
        for s in range(N_SEEDS_SCR):
            jobs.append((phi, kappa, base_scr + s, True))
    return jobs


# ---- open-loop shadow / replay control (ofi signal), custom event loop -------------
# Faithful copy of micromarket.agents.run's event loop with a pluggable side rule,
# so the shadow/replay conditions can reuse an EXOGENOUS ofi/pbuy series while every
# other mechanic (ZI kernel, mid-anchored placement, cancellation) is identical.

def run_custom(seed, phi, kappa, mode, ext_series=None, record_ofi=False, record_pbuy=False):
    market = ContinuousDoubleAuction(max_window=WINDOW + 10)
    zi = ZIParams()
    rng = random.Random(seed)
    resting = []
    fundamental = float(zi.ref0)
    out_mid, out_pbuy, out_ofi = [], [], []
    for e in range(N_EVENTS):
        if zi.sigma_f > 0:
            fundamental = max(1.0, fundamental + rng.gauss(0.0, zi.sigma_f))
        if resting and rng.random() < zi.p_cancel:
            oid = resting[rng.randrange(len(resting))]
            if market.cancel(oid):
                resting.remove(oid)
        obs = market.observe(WINDOW)
        cur_mid = obs.mid if obs.mid is not None else fundamental
        pbuy = 0.5
        if phi > 0 and rng.random() < phi:
            if mode == "scrambled":
                side = "buy" if rng.random() < 0.5 else "sell"
            elif mode in ("shadow", "replay"):
                pbuy = ext_series[e]
                side = "buy" if rng.random() < pbuy else "sell"
            else:  # real (ofi, closed-loop)
                pbuy = 0.5 + 0.5 * kappa * math.tanh(obs.ofi_w / SCALE)
                side = "buy" if rng.random() < pbuy else "sell"
            ref = cur_mid
        else:
            side = "buy" if rng.random() < 0.5 else "sell"
            ref = fundamental
        if rng.random() < zi.p_market:
            opp_depth = (obs.best_ask is not None) if side == "buy" else (obs.best_bid is not None)
            if opp_depth:
                market.submit_market(side, 1)
            else:
                market.observe(1)
        else:
            price = max(1, int(round(ref)) + rng.randint(-zi.band, zi.band))
            r = market.submit_limit(side, price, 1)
            if r.resting_id is not None:
                resting.append(r.resting_id)
        if e >= BURN_IN:
            out_mid.append(obs.mid)
        if record_ofi:
            out_ofi.append(obs.ofi_w)
        if record_pbuy:
            out_pbuy.append(pbuy)
    return dict(mid=out_mid, ofi=out_ofi, pbuy=out_pbuy)


def control_job(args):
    kind = args[0]
    if kind == "official_corner":
        _, seed, scrambled = args
        market = ContinuousDoubleAuction(max_window=WINDOW + 10)
        herd = HerdParams(phi=CORNER[0], kappa=CORNER[1], window=WINDOW, scale=SCALE,
                           signal="ofi", scrambled=scrambled)
        out = sim_run(market, n_events=N_EVENTS, zi=ZIParams(), herd=herd, seed=seed, burn_in=BURN_IN)
        return ("official_corner", seed, scrambled, frac_none_of(out["mid"]))
    if kind == "shadow":
        _, seed, series = args
        out = run_custom(seed, CORNER[0], CORNER[1], "shadow", ext_series=series)
        return ("shadow", seed, None, frac_none_of(out["mid"]))
    if kind == "replay":
        _, seed, series = args
        out = run_custom(seed, CORNER[0], CORNER[1], "replay", ext_series=series)
        return ("replay", seed, None, frac_none_of(out["mid"]))


def run_grid(logf):
    jobs = build_grid_jobs()
    n = len(jobs)
    t0 = time.time()
    logf.write(f"[grid] {n} jobs, phi_grid={PHI_GRID}, kappa_grid={KAPPA_GRID}, "
               f"n_real={N_SEEDS_REAL}, n_scr={N_SEEDS_SCR}, signal=ofi\n")
    logf.flush()
    results = []
    with mp.Pool(processes=8) as pool:
        for i, res in enumerate(pool.imap_unordered(one_job, jobs, chunksize=1)):
            results.append(res)
            if (i + 1) % 20 == 0 or (i + 1) == n:
                logf.write(f"  [grid] completed {i+1}/{n}, elapsed {time.time()-t0:.0f}s\n")
                logf.flush()
    fieldnames = ["phi", "kappa", "seed", "scrambled", "signal", "frac_none", "rms_mispricing"]
    os.makedirs(os.path.dirname(OUT_GRID), exist_ok=True)
    with open(OUT_GRID, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow(r)
    logf.write(f"[grid] wrote {OUT_GRID} ({len(results)} rows), {time.time()-t0:.0f}s total\n")
    logf.flush()


def run_control(logf):
    t0 = time.time()
    logf.write("[control] prep: independent baseline (phi=0) market, recording its own ofi_w series ...\n")
    logf.flush()
    base = run_custom(seed=210001, phi=0.0, kappa=0.0, mode="real", record_ofi=True)
    ofi_series = base["ofi"]  # length N_EVENTS, independent market's own trade-tape OFI
    shadow_signal = [0.5 + 0.5 * CORNER[1] * math.tanh(v / SCALE) for v in ofi_series]
    ab_shadow = sum(abs(p - 0.5) for p in shadow_signal) / len(shadow_signal)
    logf.write(f"[control] shadow pbuy: mean|pbuy-0.5|={ab_shadow:.3f}\n")

    logf.write("[control] prep: real ofi corner run for replay signal + comparison ...\n")
    corner = run_custom(seed=210002, phi=CORNER[0], kappa=CORNER[1], mode="real", record_pbuy=True)
    replay_signal = corner["pbuy"]
    ab_replay = sum(abs(p - 0.5) for p in replay_signal) / len(replay_signal)
    fn_corner = frac_none_of(corner["mid"])
    logf.write(f"[control] corner (custom loop) frac_none={fn_corner:.4f}, mean|pbuy-0.5|={ab_replay:.3f}\n")
    logf.flush()

    jobs = []
    for s in range(3):
        jobs.append(("official_corner", 211000 + s, False))
    for s in range(2):
        jobs.append(("official_corner", 212000 + s, True))
    for s in range(N_SHADOW):
        jobs.append(("shadow", 213000 + s, shadow_signal))
    for s in range(N_REPLAY):
        jobs.append(("replay", 214000 + s, replay_signal))

    logf.write(f"[control] dispatching {len(jobs)} jobs ...\n")
    logf.flush()
    with mp.Pool(processes=8) as pool:
        res = pool.map(control_job, jobs)

    rows = []
    rows.append(dict(condition="official_real", seed="prep-210002", frac_none=fn_corner))
    for kind, seed, scr, fn in res:
        label = kind if scr is None else f"{kind}_{'scrambled' if scr else 'real'}"
        rows.append(dict(condition=label, seed=seed, frac_none=fn))
    fieldnames = ["condition", "seed", "frac_none"]
    os.makedirs(os.path.dirname(OUT_CONTROL), exist_ok=True)
    with open(OUT_CONTROL, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    logf.write(f"[control] wrote {OUT_CONTROL} ({len(rows)} rows), {time.time()-t0:.0f}s total\n")
    logf.flush()


def main():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as logf:
        t0 = time.time()
        logf.write("=== sweep_rule_robustness.py starting ===\n")
        logf.flush()
        run_grid(logf)
        run_control(logf)
        logf.write(f"=== sweep_rule_robustness.py DONE, total {time.time()-t0:.0f}s ===\n")


if __name__ == "__main__":
    main()
