"""Iteration-2 robustness check #3 (AGENDA priority 3): characterise the ONSET BOUNDARY
phi*(kappa) -- where frac_none first becomes significant -- across several kappa rows,
at finer phi resolution than iter-1's main grid (Delta_phi=0.15).

Iter-1's coarse grid + the cross-model referee's own fine scan (Delta_phi=0.03, kappa=1.0
ONLY) established "smooth, not sharp" at one kappa row. Here we extend the fine scan to
THREE kappa rows (0.6, 0.8, 1.0) so the onset boundary phi*(kappa) can be traced as a
curve, not a single point, using Delta_phi=0.05 windows bracketing each row's iter-1
coarse-grid transition:
  kappa=0.6: phi in [0.40, 0.70]  (iter-1: phi=0.45->0.001, phi=0.6->0.051, phi=0.75->0.147)
  kappa=0.8: phi in [0.30, 0.60]  (iter-1: phi=0.3->0, phi=0.45->0.022, phi=0.6->0.128)
  kappa=1.0: phi in [0.30, 0.60]  (iter-1: phi=0.3->0, phi=0.45->0.083, phi=0.6->0.193;
             independently reproduced smooth at Delta_phi=0.025-0.03 by the iter-1
             cross-model referee -- this rerun uses the OFFICIAL sweep code fresh seeds
             at Delta_phi=0.05, one row among three, for the phi*(kappa) boundary curve)

REAL (N_SEEDS_REAL) + scrambled-null (N_SEEDS_SCR, reduced -- the null's ~0 value is
already well-established at higher seed counts in iter-1's coarse grid and iter-2's
rule-robustness grid; here we only confirm it stays ~0 at each new fine-grid cell).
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
WINDOW = 200
SCALE = 2.0
N_SEEDS_REAL = 3
N_SEEDS_SCR = 1

ROWS = {
    0.6: [round(0.40 + 0.05 * i, 2) for i in range(7)],   # 0.40..0.70
    0.8: [round(0.30 + 0.05 * i, 2) for i in range(7)],   # 0.30..0.60
    1.0: [round(0.30 + 0.05 * i, 2) for i in range(7)],   # 0.30..0.60
}

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_RAW = os.path.join(BASE, "evidence/data/onset_boundary_raw.csv")
LOG_PATH = "/private/tmp/claude-501/-Users-jannovotny-Documents-Work-ClaudeProjects-IsingMarkets/18fb7f48-99a5-4179-8536-c3962e32660a/scratchpad/onset_boundary.log"


def frac_none_of(mids):
    return sum(1 for m in mids if m is None) / len(mids)


def one_job(args):
    kappa, phi, seed, scrambled = args
    market = ContinuousDoubleAuction(max_window=WINDOW + 10)
    zi = ZIParams()
    herd = HerdParams(phi=phi, kappa=kappa, window=WINDOW, scale=SCALE, scrambled=scrambled)
    out = sim_run(market, n_events=N_EVENTS, zi=zi, herd=herd, seed=seed, burn_in=BURN_IN)
    fn = frac_none_of(out["mid"])
    return dict(kappa=kappa, phi=phi, seed=seed, scrambled=scrambled, frac_none=fn)


def build_jobs():
    jobs = []
    seed_ctr = 400000
    for kappa, phis in ROWS.items():
        for phi in phis:
            for s in range(N_SEEDS_REAL):
                jobs.append((kappa, phi, seed_ctr, False))
                seed_ctr += 1
            for s in range(N_SEEDS_SCR):
                jobs.append((kappa, phi, seed_ctr, True))
                seed_ctr += 1
    return jobs


def main():
    jobs = build_jobs()
    n = len(jobs)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as logf:
        t0 = time.time()
        logf.write(f"Onset-boundary fine scan: {n} jobs, rows={ROWS}\n")
        logf.flush()
        results = []
        with mp.Pool(processes=8) as pool:
            for i, res in enumerate(pool.imap_unordered(one_job, jobs, chunksize=1)):
                results.append(res)
                if (i + 1) % 20 == 0 or (i + 1) == n:
                    logf.write(f"  completed {i+1}/{n}, elapsed {time.time()-t0:.0f}s\n")
                    logf.flush()
        fieldnames = ["kappa", "phi", "seed", "scrambled", "frac_none"]
        os.makedirs(os.path.dirname(OUT_RAW), exist_ok=True)
        with open(OUT_RAW, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in results:
                w.writerow(r)
        logf.write(f"Wrote {OUT_RAW} ({len(results)} rows), {time.time()-t0:.0f}s total\nDONE\n")


if __name__ == "__main__":
    main()
