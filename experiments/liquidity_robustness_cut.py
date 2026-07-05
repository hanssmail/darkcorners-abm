"""Artifact-ruling-out check #2: does the Dark Corner (located in the phi x kappa grid,
see phase_diagram_raw.csv / RESULTS.md) survive a change in a genuine LIQUIDITY parameter,
or is it purely an artifact of one specific ZI-liquidity setting?

We hold (phi, kappa) FIXED at points straddling the located transition and vary
`ZIParams.band` (the +/- tick width noise limit orders scatter around the fundamental --
a standard depth/liquidity-provision-breadth knob) across {2, 4 (baseline), 8}. This
directly answers the AGENDA's mandatory check: rule out that a "crash" is just the book
being handed near-zero liquidity by construction -- here liquidity provision is varied but
never removed, and phi/kappa (the destabilising channel) are held fixed, so if the
transition's LOCATION in (phi,kappa) is insensitive to band (only magnitude/sharpness
shifts smoothly), that is evidence of a genuine mechanism rather than a liquidity-setting
artifact.

Fill in PHI_POINTS / KAPPA_FIXED from the main sweep's identified transition before running.

ITERATION-2 FIX (referee minor #2, both referees independently flagged this): the
original `metrics_from_run` below computed RMS by *dropping* events where mid is None --
exactly the definition `sweep_phase_diagram.py`'s own docstring calls out as biased
("consistent definitions across compared conditions"), since it silently discards the
most-stressed events (asymmetrically, since frac_none differs strongly by phi/band).
Fixed in iteration 2 to use the SAME continuous-reference definition as the main sweep
(mid, else last-traded price, else carry-forward) -- see `metrics_from_run` below and
`sweep_phase_diagram.py::metrics_from_run` for the original fix this ports. Also added
the phi=0.45 onset row to the corner-only band scan (referee minor #1: the corner
(phi in {0.6,0.75,0.9}) is band-invariant, but phi=0.45 is NOT -- the onset location is
mildly band-sensitive even though the saturated corner isn't). Output goes to
`liquidity_robustness_raw_v2.csv`; the original `liquidity_robustness_raw.csv` (iter-1,
old RMS definition) is kept for provenance, not deleted.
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
N_SEEDS = 5

# defaults; overwritten by set_transition_points() before running, based on main-grid results
KAPPA_FIXED = 1.0
PHI_POINTS = [0.45, 0.6, 0.75, 0.9]  # 0.45 = onset row, straddle the frac_none ramp at kappa=1.0
BAND_GRID = [2, 4, 8]

OUT_RAW = "data/liquidity_robustness_raw_v2.csv"
LOG_PATH = "/private/tmp/claude-501/-Users-jannovotny-Documents-Work-ClaudeProjects-IsingMarkets/18fb7f48-99a5-4179-8536-c3962e32660a/scratchpad/liquidity_robustness_v2.log"


def set_transition_points(kappa_fixed, phi_points):
    global KAPPA_FIXED, PHI_POINTS
    KAPPA_FIXED = kappa_fixed
    PHI_POINTS = phi_points


def metrics_from_run(out):
    """FIXED (iter-2): continuous reference series (mid, else last-traded price, else
    carry-forward) -- identical definition to `sweep_phase_diagram.py::metrics_from_run`,
    so RMS/max-dev/mean-dev are consistent between the main sweep and this band cut."""
    mid_raw = out["mid"]
    last_raw = out["last"]
    fund = out["fundamental"]
    n = len(mid_raw)
    n_none = sum(1 for m in mid_raw if m is None)
    frac_none = n_none / n if n else float("nan")

    ref = []
    last_val = None
    for m, lp in zip(mid_raw, last_raw):
        if m is not None:
            v = m
        elif lp is not None:
            v = lp
        elif last_val is not None:
            v = last_val
        else:
            v = fund[0]
        ref.append(v)
        last_val = v

    dev = [(r - f) for r, f in zip(ref, fund)]
    rms_mis = (sum(x * x for x in dev) / len(dev)) ** 0.5 if dev else float("nan")
    max_abs_dev = max((abs(x) for x in dev), default=float("nan"))
    mean_dev = (sum(dev) / len(dev)) if dev else float("nan")
    return dict(rms_mispricing=rms_mis, max_abs_dev=max_abs_dev, frac_none=frac_none, mean_dev=mean_dev)


def one_job(args):
    phi, kappa, band, seed = args
    market = ContinuousDoubleAuction(max_window=WINDOW + 10)
    zi = ZIParams(band=band)
    herd = HerdParams(phi=phi, kappa=kappa, window=WINDOW, scale=SCALE)
    out = sim_run(market, n_events=N_EVENTS, zi=zi, herd=herd, seed=seed, burn_in=BURN_IN)
    m = metrics_from_run(out)
    m.update(phi=phi, kappa=kappa, band=band, seed=seed)
    return m


def build_jobs():
    jobs = []
    for phi, band in itertools.product(PHI_POINTS, BAND_GRID):
        base = 90000 + int(phi * 1000) + band * 17
        for s in range(N_SEEDS):
            jobs.append((phi, KAPPA_FIXED, band, base + s))
    return jobs


def main():
    jobs = build_jobs()
    n = len(jobs)
    t0 = time.time()
    with open(LOG_PATH, "a") as logf:
        logf.write(f"Liquidity robustness cut: {n} jobs, kappa_fixed={KAPPA_FIXED}, "
                    f"phi_points={PHI_POINTS}, band_grid={BAND_GRID}\n")
        logf.flush()
        results = []
        with mp.Pool(processes=8) as pool:
            for i, res in enumerate(pool.imap_unordered(one_job, jobs, chunksize=1)):
                results.append(res)
                if (i + 1) % 10 == 0 or (i + 1) == n:
                    logf.write(f"  completed {i+1}/{n}, elapsed {time.time()-t0:.0f}s\n")
                    logf.flush()
        fieldnames = ["phi", "kappa", "band", "seed", "rms_mispricing", "max_abs_dev", "frac_none", "mean_dev"]
        os.makedirs(os.path.dirname(OUT_RAW), exist_ok=True)
        with open(OUT_RAW, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in results:
                w.writerow(r)
        logf.write(f"Wrote {OUT_RAW} ({len(results)} rows)\nDONE\n")


if __name__ == "__main__":
    main()
