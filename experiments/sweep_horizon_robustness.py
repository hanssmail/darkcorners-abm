"""Iteration-2 robustness check #2 (AGENDA priority 2): is the liquidity-stress dry-up a
knife-edge of ONE herding horizon, or robust to the momentum window `w` and the tanh
`scale`?

At two fixed (phi,kappa) points -- the CORNER (0.9,1.0) and an ONSET point (0.6,0.8)
that is already in iter-1's main grid (`phase_diagram_raw.csv`, frac_none ~ 0.128-0.147
there; the w=200,scale=2.0 baseline for both points is reused from that file, NOT rerun)
-- we sweep:
  - window w in {50,100,400,800} at scale=2.0 fixed
  - scale  in {0.5,1.0,4.0,8.0} at w=200 fixed
using the default (corrected) price-momentum signal, REAL + a reduced scrambled-null
(1 seed/cell -- the null is already established at n=3 in iter-1 and at n=2 in the
iter-2 rule-robustness grid; here we only need to confirm it stays ~0 at each new
horizon, not re-estimate its variance).
"""
import os
import sys
import csv
import time
import itertools
import multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from micromarket.market import ContinuousDoubleAuction  # noqa: E402
from micromarket.agents import run as sim_run, ZIParams, HerdParams  # noqa: E402

N_EVENTS = 150000
BURN_IN = 20000

POINTS = [("corner", 0.9, 1.0), ("onset", 0.6, 0.8)]
WINDOW_GRID = [50, 100, 400, 800]       # scale fixed at 2.0 (baseline)
SCALE_GRID = [0.5, 1.0, 4.0, 8.0]       # window fixed at 200 (baseline)
N_SEEDS_REAL = 3
N_SEEDS_SCR = 1

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_RAW = os.path.join(BASE, "evidence/data/horizon_robustness_raw.csv")
LOG_PATH = "/private/tmp/claude-501/-Users-jannovotny-Documents-Work-ClaudeProjects-IsingMarkets/18fb7f48-99a5-4179-8536-c3962e32660a/scratchpad/horizon_robustness.log"


def frac_none_of(mids):
    return sum(1 for m in mids if m is None) / len(mids)


def one_job(args):
    label, phi, kappa, window, scale, seed, scrambled, sweep_axis = args
    market = ContinuousDoubleAuction(max_window=window + 10)
    zi = ZIParams()
    herd = HerdParams(phi=phi, kappa=kappa, window=window, scale=scale, scrambled=scrambled)
    out = sim_run(market, n_events=N_EVENTS, zi=zi, herd=herd, seed=seed, burn_in=BURN_IN)
    fn = frac_none_of(out["mid"])
    return dict(point=label, phi=phi, kappa=kappa, window=window, scale=scale,
                sweep_axis=sweep_axis, seed=seed, scrambled=scrambled, frac_none=fn)


def build_jobs():
    jobs = []
    seed_ctr = 300000
    for label, phi, kappa in POINTS:
        for window in WINDOW_GRID:
            for s in range(N_SEEDS_REAL):
                jobs.append((label, phi, kappa, window, 2.0, seed_ctr, False, "window"))
                seed_ctr += 1
            for s in range(N_SEEDS_SCR):
                jobs.append((label, phi, kappa, window, 2.0, seed_ctr, True, "window"))
                seed_ctr += 1
        for scale in SCALE_GRID:
            for s in range(N_SEEDS_REAL):
                jobs.append((label, phi, kappa, 200, scale, seed_ctr, False, "scale"))
                seed_ctr += 1
            for s in range(N_SEEDS_SCR):
                jobs.append((label, phi, kappa, 200, scale, seed_ctr, True, "scale"))
                seed_ctr += 1
    return jobs


def main():
    jobs = build_jobs()
    n = len(jobs)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as logf:
        t0 = time.time()
        logf.write(f"Horizon-robustness sweep: {n} jobs, points={POINTS}, "
                   f"window_grid={WINDOW_GRID}, scale_grid={SCALE_GRID}\n")
        logf.flush()
        results = []
        with mp.Pool(processes=8) as pool:
            for i, res in enumerate(pool.imap_unordered(one_job, jobs, chunksize=1)):
                results.append(res)
                if (i + 1) % 20 == 0 or (i + 1) == n:
                    logf.write(f"  completed {i+1}/{n}, elapsed {time.time()-t0:.0f}s\n")
                    logf.flush()
        fieldnames = ["point", "phi", "kappa", "window", "scale", "sweep_axis", "seed",
                      "scrambled", "frac_none"]
        os.makedirs(os.path.dirname(OUT_RAW), exist_ok=True)
        with open(OUT_RAW, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in results:
                w.writerow(r)
        logf.write(f"Wrote {OUT_RAW} ({len(results)} rows), {time.time()-t0:.0f}s total\nDONE\n")


if __name__ == "__main__":
    main()
