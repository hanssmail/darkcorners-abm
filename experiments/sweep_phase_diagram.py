"""Iteration-1 phase-diagram sweep for the darkcorners_abm project.

Vehicle: `src/micromarket/` (CDA order book + ZI liquidity + corrected price-momentum,
mid-anchored chartist herding), REUSED UNMODIFIED. See src/micromarket/VALIDATION.md and
src/micromarket/agents.py docstring for the model's validated foundation and design history.

Grid: herding fraction phi (x-axis) x herding strength kappa (y-axis) -- the two control
parameters of the SAME destabilising imitation mechanism validated in the sibling
`research/` workspace (chartist momentum destabilises RMS|mid-fundamental| growing with
phi; real-vs-scrambled decomposition shows a genuine, non-degenerate imitation channel).
This iteration maps that mechanism's full 2D phase space and locates the Dark Corner
(discontinuity in the order parameters), instead of assuming a single (phi,kappa) point.

For EACH (phi, kappa) cell we run:
  - REAL herding, N_SEEDS_REAL independent seeds
  - SCRAMBLED control (same order-type mix / same reduction in ZI-order arrival rate as
    phi rises, but RANDOM herd side -- severs the imitation/correlation channel while
    preserving the mechanical "fewer ZI orders at high phi" channel), N_SEEDS_SCR seeds
This lets us decompose, at every grid cell, whether any apparent destabilisation is
(a) a trivial consequence of phi mechanically diluting ZI order-arrival rate (present in
both real and scrambled), or (b) a genuine imitation/momentum-chasing effect (real only).

Order parameters recorded per run:
  - rms_mispricing = sqrt(mean((mid-fundamental)^2))  [post burn-in]
  - vol25 = std of mid-to-mid returns sampled every 25 events (matches sibling convention)
  - max_abs_dev = peak |mid-fundamental| excursion (crash/bubble magnitude)
  - max_drawdown = largest peak-to-trough decline in mid within any 1000-event window
  - frac_none = fraction of post-burn-in events where the book has no two-sided mid
    (an EMERGENT liquidity dry-up indicator -- ZI order arrival rate/composition is
    fixed by (phi) only, never directly set to zero, so any dry-up here is a consequence
    of herding dynamics, not a manipulated liquidity knob)
  - final_dev = mid-fundamental at the last recorded event (persistent bubble/crash sign)
  - mean_dev = signed mean(mid-fundamental) (bubble vs crash direction)

Detached-job usage: launched via nohup; writes raw CSV incrementally-safe (each worker
returns a dict; parent writes once at the end) plus a periodic progress line to stdout/log.
"""
import os
import sys
import csv
import time
import random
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
DT_RET = 25
DRAWDOWN_WIN = 1000

PHI_GRID = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
KAPPA_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
N_SEEDS_REAL = 5
N_SEEDS_SCR = 3

OUT_RAW = "data/phase_diagram_raw.csv"
LOG_PATH = "/private/tmp/claude-501/-Users-jannovotny-Documents-Work-ClaudeProjects-IsingMarkets/18fb7f48-99a5-4179-8536-c3962e32660a/scratchpad/phase_diagram_sweep.log"


def metrics_from_run(out):
    """CORRECTNESS-CRITICAL: build a CONTINUOUS reference price series that does not
    silently drop events where the book is one-sided (obs.mid is None).

    Calibration run (dc_calib.py) showed frac_none reaches ~0.34 in the REAL herding
    condition at high (phi,kappa) but stays 0 in the matched SCRAMBLED condition -- i.e.
    a naive "drop events where mid is None" definition (as first drafted) excludes
    precisely the most stressed events from REAL only, asymmetrically biasing the
    real-vs-scrambled comparison (the exact metric confound the pitfalls doc warns
    about: "consistent definitions across compared conditions"). Fix: when mid is None,
    fall back to the last TRADED price (`out["last"]`, always defined once any trade has
    occurred -- updated on every execution regardless of book-sidedness), not a stale
    mid or a silent drop. This is what actually happened in the market during a one-sided
    stretch (aggressive orders keep sweeping/trading against the thin side). Only if no
    trade has occurred yet do we fall back to the initial fundamental."""
    mid_raw = out["mid"]
    last_raw = out["last"]
    fund = out["fundamental"]
    n = len(mid_raw)
    n_none = sum(1 for m in mid_raw if m is None)
    frac_none = n_none / n if n else float("nan")

    ref = []  # continuous reference price: mid if available, else last trade, else carry-fwd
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
    filled = ref  # (kept name `filled` for the return/drawdown block below)

    dev = [(r - f) for r, f in zip(ref, fund)]
    rms_mis = (sum(x * x for x in dev) / len(dev)) ** 0.5 if dev else float("nan")
    mean_dev = (sum(dev) / len(dev)) if dev else float("nan")
    max_abs_dev = max((abs(x) for x in dev), default=float("nan"))

    # returns dt=25 on the continuous reference series
    if len(filled) > DT_RET:
        rets = [filled[i + DT_RET] - filled[i] for i in range(0, len(filled) - DT_RET, DT_RET)]
        vol25 = (sum(r * r for r in rets) / len(rets)) ** 0.5 if rets else float("nan")
        if len(rets) > 1:
            mean_r = sum(rets) / len(rets)
            var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
            vol25 = var_r ** 0.5
    else:
        vol25 = float("nan")

    # max drawdown within non-overlapping windows of DRAWDOWN_WIN events
    max_dd = 0.0
    for start in range(0, len(filled), DRAWDOWN_WIN):
        w = filled[start:start + DRAWDOWN_WIN]
        if len(w) < 2:
            continue
        peak = w[0]
        dd = 0.0
        for x in w:
            if x > peak:
                peak = x
            dd = max(dd, peak - x)
        max_dd = max(max_dd, dd)

    final_dev = dev[-1] if dev else float("nan")
    return dict(rms_mispricing=rms_mis, vol25=vol25, max_abs_dev=max_abs_dev,
                max_drawdown=max_dd, frac_none=frac_none, final_dev=final_dev,
                mean_dev=mean_dev)


def one_job(args):
    phi, kappa, seed, scrambled = args
    t0 = time.time()
    market = ContinuousDoubleAuction(max_window=WINDOW + 10)
    zi = ZIParams()
    herd = HerdParams(phi=phi, kappa=kappa, window=WINDOW, scale=SCALE, scrambled=scrambled)
    out = sim_run(market, n_events=N_EVENTS, zi=zi, herd=herd, seed=seed, burn_in=BURN_IN)
    m = metrics_from_run(out)
    m.update(phi=phi, kappa=kappa, seed=seed, scrambled=scrambled, wall_s=time.time() - t0)
    return m


def build_jobs():
    jobs = []
    for phi, kappa in itertools.product(PHI_GRID, KAPPA_GRID):
        # global, never-reused seed counter per (phi,kappa,condition) -- no CRN across conditions
        base_real = 1000 + (PHI_GRID.index(phi) * len(KAPPA_GRID) + KAPPA_GRID.index(kappa)) * 100
        for s in range(N_SEEDS_REAL):
            jobs.append((phi, kappa, base_real + s, False))
        base_scr = base_real + 50
        for s in range(N_SEEDS_SCR):
            jobs.append((phi, kappa, base_scr + s, True))
    return jobs


def main():
    jobs = build_jobs()
    n = len(jobs)
    t_start = time.time()
    with open(LOG_PATH, "a") as logf:
        logf.write(f"Starting phase-diagram sweep: {n} jobs, n_events={N_EVENTS}, "
                    f"burn_in={BURN_IN}, phi_grid={PHI_GRID}, kappa_grid={KAPPA_GRID}, "
                    f"n_seeds_real={N_SEEDS_REAL}, n_seeds_scr={N_SEEDS_SCR}\n")
        logf.flush()
        results = []
        with mp.Pool(processes=8) as pool:
            for i, res in enumerate(pool.imap_unordered(one_job, jobs, chunksize=1)):
                results.append(res)
                if (i + 1) % 20 == 0 or (i + 1) == n:
                    elapsed = time.time() - t_start
                    logf.write(f"  completed {i+1}/{n} jobs, elapsed {elapsed:.0f}s\n")
                    logf.flush()

        fieldnames = ["phi", "kappa", "seed", "scrambled", "rms_mispricing", "vol25",
                      "max_abs_dev", "max_drawdown", "frac_none", "final_dev", "mean_dev", "wall_s"]
        os.makedirs(os.path.dirname(OUT_RAW), exist_ok=True)
        with open(OUT_RAW, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in results:
                w.writerow(r)
        total = time.time() - t_start
        logf.write(f"Wrote raw CSV: {OUT_RAW} ({len(results)} rows)\n")
        logf.write(f"Total sweep wall time: {total:.0f}s ({total/60:.1f} min)\n")
        logf.write("DONE\n")


if __name__ == "__main__":
    main()
