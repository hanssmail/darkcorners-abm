"""Iteration-3 DEFINITIVE amplitude-matched mechanism experiment.

Responds to the cross-model referee's MAJOR (reviews/review_iter_2_crossmodel.md): the
iter-2 "reflexive momentum vs open-loop OFI" dichotomy is confounded by tanh-saturation
(OFI std ~21-34 -> near-hard sign at scale=2.0; momentum std ~1.8-2.8 -> linear regime).
This script:

  (1) MATCHES the herd-side closed-loop directional-bias amplitude (mean|pbuy-0.5| at the
      corner phi=0.9,kappa=1.0) between price-momentum (kept at its published scale=2.0,
      used as the reference amplitude) and OFI (its `scale` is bisected in CLOSED LOOP,
      not just against the open-loop baseline, so the match is measured under the actual
      dynamics under test).
  (2) At that matched amplitude, for BOTH signals: closed-loop (real) vs open-loop SHADOW
      (>=3 independent driving baseline series, >=6 seeds total) vs REPLAY (closed-loop
      -generated pbuy series replayed open-loop). >=6 seeds/condition.
  (3) Quantifies the REFLEXIVE COMPONENT = real - amplitude-matched shadow, per rule, with
      SEM, and a z-type significance check against 0.
  (4) An explicit amplitude x persistence CONTINUUM grid using a synthetic two-state
      (telegraph) exogenous drive with independently controllable amplitude and mean
      run-length (persistence) -- decoupled from "which rule" produced it -- to show
      frac_none is a smooth function of both knobs, not a categorical jump. The natural
      (amplitude, persistence) operating points of momentum and matched-OFI are located
      on this grid for reference.

Reuses the referee's diagnostic machinery (reviews/review_iter_2_crossmodel_diag.py)
faithfully re-implemented here (same event loop, same model semantics) with a
parametrizable `scale` (the referee's script hardcoded scale=2.0 globally) and a
synthetic-telegraph driving mode added for goal (4).

`OPENBLAS_NUM_THREADS=1` set before any numeric import (single-threaded worker processes;
avoids thread oversubscription under multiprocessing).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import csv
import math
import random
import time
import multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from micromarket.market import ContinuousDoubleAuction  # noqa: E402
from micromarket.agents import run as sim_run, ZIParams, HerdParams  # noqa: E402

N_EVENTS = 150000
BURN_IN = 20000
WINDOW = 200
MOM_SCALE = 2.0          # unchanged reference (published default) -- the amplitude TARGET
CORNER = (0.9, 1.0)      # (phi, kappa)
BASE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(BASE, "evidence", "data")
os.makedirs(OUTDIR, exist_ok=True)


# --------------------------------------------------------------------- core event loop
def run_loop(seed, phi, kappa, mode, signal="ofi", scale=MOM_SCALE, ext_series=None,
             record_series=False):
    """Faithful copy of micromarket.agents.run's event loop with a pluggable side rule.

    mode: 'real' (closed loop, signal in {'ofi','price_momentum'}), 'scrambled'
          (random side, herd anchor), 'ext' (open-loop: side ~ Bernoulli(ext_series[e])).
    """
    market = ContinuousDoubleAuction(max_window=WINDOW + 10)
    zi = ZIParams()
    rng = random.Random(seed)
    resting = []
    fundamental = float(zi.ref0)
    out_mid, out_pbuy, out_ofi, out_cmid = [], [], [], []
    cmid_hist = []
    for e in range(N_EVENTS):
        if zi.sigma_f > 0:
            fundamental = max(1.0, fundamental + rng.gauss(0.0, zi.sigma_f))
        if resting and rng.random() < zi.p_cancel:
            oid = resting[rng.randrange(len(resting))]
            if market.cancel(oid):
                resting.remove(oid)
        obs = market.observe(WINDOW)
        cur_mid = obs.mid if obs.mid is not None else fundamental
        cmid_hist.append(cur_mid)
        pbuy = 0.5
        if phi > 0 and rng.random() < phi:
            if mode == "scrambled":
                side = "buy" if rng.random() < 0.5 else "sell"
            elif mode == "ext":
                pbuy = ext_series[e]
                side = "buy" if rng.random() < pbuy else "sell"
            else:  # real closed loop
                if signal == "ofi":
                    sig = obs.ofi_w
                else:  # price_momentum, same definition as agents.py
                    past = cmid_hist[e - WINDOW] if e >= WINDOW else cur_mid
                    sig = cur_mid - past
                pbuy = 0.5 + 0.5 * kappa * math.tanh(sig / scale)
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
        if record_series:
            # unconditional on burn-in (full N_EVENTS length): needed so a recorded
            # series can be re-indexed by raw event index `e` when reused as an
            # ext_series driving signal elsewhere (baseline_job's output). Amplitude/
            # persistence statistics computed from it are taken over out_pbuy[BURN_IN:]
            # by the caller where steady-state matters.
            out_ofi.append(obs.ofi_w)
            out_cmid.append(cur_mid)
            out_pbuy.append(pbuy)
    return dict(mid=out_mid, ofi=out_ofi, cmid=out_cmid, pbuy=out_pbuy)


def frac_none_of(mids):
    return sum(1 for m in mids if m is None) / len(mids)


def mean_abs_amp(pb):
    return sum(abs(p - 0.5) for p in pb) / len(pb) if pb else float("nan")


def mean_run_len(pb):
    """Mean same-side run length of sign(pbuy-0.5) (events), ignoring exact 0.5 (kappa=0
    ticks). Scale-invariant: sign(tanh(x/s)) = sign(x) for s>0, so this measures the raw
    signal's persistence, not an artifact of the tanh scale."""
    runs, cur, cur_s = [], 0, 0
    for p in pb:
        s = 1 if p > 0.5 else (-1 if p < 0.5 else 0)
        if s == 0:
            continue
        if s == cur_s:
            cur += 1
        else:
            if cur:
                runs.append(cur)
            cur, cur_s = 1, s
    if cur:
        runs.append(cur)
    return sum(runs) / len(runs) if runs else float("nan")


def mean_sem(xs):
    n = len(xs)
    m = sum(xs) / n
    if n > 1:
        var = sum((x - m) ** 2 for x in xs) / (n - 1)
        sem = (var / n) ** 0.5
    else:
        sem = 0.0
    return m, sem, n


# --------------------------------------------------------------------- worker jobs
def official_real_job(args):
    """Real closed-loop condition via the OFFICIAL model API (sim_run), not the local
    copy -- guarantees the headline "real" numbers are the actual published model."""
    label, signal, scale, seed = args
    market = ContinuousDoubleAuction(max_window=WINDOW + 10)
    herd = HerdParams(phi=CORNER[0], kappa=CORNER[1], window=WINDOW, scale=scale,
                      signal=signal)
    out = sim_run(market, n_events=N_EVENTS, zi=ZIParams(), herd=herd, seed=seed,
                  burn_in=BURN_IN)
    amp = mean_abs_amp(out["pbuy"])
    return dict(label=label, seed=seed, frac_none=frac_none_of(out["mid"]), amp=amp,
                pbuy=out["pbuy"])


def calib_job(args):
    """One closed-loop OFI run at a candidate scale, for the bisection (local loop,
    identical semantics to sim_run, cheaper -- no need for the full pbuy series)."""
    scale, seed = args
    out = run_loop(seed, CORNER[0], CORNER[1], "real", signal="ofi", scale=scale,
                   record_series=True)
    return mean_abs_amp(out["pbuy"][BURN_IN:])


def record_real_pbuy_job(args):
    """Full-length (all N_EVENTS, not just post-burn-in) closed-loop pbuy recording via
    the LOCAL event loop (run_loop), used as a REPLAY source: replaying into a fresh
    market requires ext_series[e] defined for every e in range(N_EVENTS), which
    sim_run's post-burn-in-only out['pbuy'] cannot provide. Cross-checked against the
    official sim_run frac_none for the same signal/scale as a faithfulness sanity check
    (see main()'s printed comparison)."""
    label, signal, scale, seed = args
    out = run_loop(seed, CORNER[0], CORNER[1], "real", signal=signal, scale=scale,
                   record_series=True)
    return dict(label=label, seed=seed, frac_none=frac_none_of(out["mid"]),
                amp=mean_abs_amp(out["pbuy"][BURN_IN:]), pbuy=out["pbuy"])


def baseline_job(seed):
    """phi=0 market: full raw ofi_w / cmid series recorded regardless (obs computed every
    step); used to (a) get a fast open-loop amplitude-scale initial guess and (b) as
    independent driving series for the shadow control."""
    out = run_loop(seed, 0.0, 0.0, "real", signal="ofi", scale=MOM_SCALE, record_series=True)
    return out


def ext_job(args):
    label, seed, series = args
    out = run_loop(seed, CORNER[0], CORNER[1], "ext", ext_series=series)
    pb = [p for p in series[BURN_IN:]]
    return dict(label=label, seed=seed, frac_none=frac_none_of(out["mid"]),
                amp=mean_abs_amp(pb), persistence=mean_run_len(pb))


def telegraph_series(seed, amp, persistence, n=N_EVENTS):
    """Two-state (telegraph) synthetic drive: per-step switch prob = 1/persistence gives
    geometric run lengths with mean ~ persistence; amplitude fixed at `amp`. Decouples
    amplitude from persistence completely (unlike rescaling a real signal's tanh scale,
    which only changes amplitude, never persistence -- see mean_run_len docstring)."""
    rng = random.Random(seed)
    p_switch = 1.0 / persistence
    sign = 1 if rng.random() < 0.5 else -1
    series = [0.0] * n
    for e in range(n):
        if rng.random() < p_switch:
            sign = -sign
        series[e] = 0.5 + amp * sign
    return series


def continuum_job(args):
    amp, persistence, seed = args
    series = telegraph_series(seed, amp, persistence)
    out = run_loop(seed, CORNER[0], CORNER[1], "ext", ext_series=series)
    pb = series[BURN_IN:]
    return dict(amplitude=amp, persistence=persistence, seed=seed,
                frac_none=frac_none_of(out["mid"]),
                realized_amp=mean_abs_amp(pb), realized_persistence=mean_run_len(pb))


# --------------------------------------------------------------------- initial-guess bisection (open-loop, analytic, cheap)
def match_scale_from_series(series, target_amp, lo=1e-3, hi=1e5):
    def amp(s):
        return sum(0.5 * abs(math.tanh(v / s)) for v in series) / len(series)
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if amp(mid) > target_amp:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def main():
    t_start = time.time()
    N_SEEDS = 6           # main comparison, per condition per rule (agenda: >=6)
    N_SHADOW_SERIES = 3   # independent driving series (agenda: >=3)

    print("=== Step 0: 3 independent phi=0 baseline series (raw ofi_w, cmid) ===", flush=True)
    with mp.Pool(processes=3) as pool:
        bases = pool.map(baseline_job, [400001, 400002, 400003])
    base_signals = []
    for i, b in enumerate(bases):
        ofi, cmid = b["ofi"], b["cmid"]
        mom = [cmid[k] - cmid[k - WINDOW] if k >= WINDOW else 0.0 for k in range(len(cmid))]
        std_ofi = (sum(v * v for v in ofi) / len(ofi)) ** 0.5
        std_mom = (sum(v * v for v in mom) / len(mom)) ** 0.5
        persist_ofi = mean_run_len([0.5 + 0.5 * math.tanh(v / MOM_SCALE) for v in ofi])
        persist_mom = mean_run_len([0.5 + 0.5 * math.tanh(v / MOM_SCALE) for v in mom])
        print(f"  [base {i}] std(ofi)={std_ofi:.2f} std(mom)={std_mom:.2f} "
              f"persistence(ofi)={persist_ofi:.1f} persistence(mom)={persist_mom:.1f}", flush=True)
        base_signals.append(dict(ofi=ofi, mom=mom, std_ofi=std_ofi, std_mom=std_mom,
                                 persist_ofi=persist_ofi, persist_mom=persist_mom))

    # ----------------------------------------------------------------- Step 1: momentum reference amplitude (unchanged scale=2.0)
    print("=== Step 1: momentum closed-loop reference (scale=2.0, corner) -> AMP TARGET ===",
          flush=True)
    mom_seeds = [410001 + i for i in range(N_SEEDS)]
    with mp.Pool(processes=N_SEEDS) as pool:
        mom_real = pool.map(official_real_job,
                            [("mom_real", "price_momentum", MOM_SCALE, s) for s in mom_seeds])
    mom_amp_target, mom_amp_target_sem, _ = mean_sem([r["amp"] for r in mom_real])
    print(f"  momentum closed-loop amp = {mom_amp_target:.4f} +/- {mom_amp_target_sem:.4f} "
          f"(n={N_SEEDS}) <- MATCH TARGET for OFI scale", flush=True)

    # ----------------------------------------------------------------- Step 2: bisect OFI scale in CLOSED LOOP to match that amplitude
    print("=== Step 2: bisect OFI scale (closed-loop) to match momentum amplitude ===",
          flush=True)
    # cheap initial guess from the open-loop baseline (analytic, no simulation) -- NOTE:
    # this underestimates the needed scale, because the closed-loop OFI amplitude decays
    # with scale much more slowly than the open-loop baseline signal does (the feedback
    # loop appears to sustain/regenerate a larger effective |ofi_w| as the book dries),
    # so the bracket must be VERIFIED (not assumed) before bisecting.
    scale0 = match_scale_from_series(base_signals[0]["ofi"], mom_amp_target)
    print(f"  open-loop analytic initial guess: scale0={scale0:.2f}", flush=True)
    calib_seeds_pool = iter(range(420001, 420200))
    calib_trace = []

    def closed_loop_amp(scale, n_seeds=2, label="bracket"):
        seeds = [next(calib_seeds_pool) for _ in range(n_seeds)]
        with mp.Pool(processes=n_seeds) as pool:
            amps = pool.map(calib_job, [(scale, s) for s in seeds])
        for s, a in zip(seeds, amps):
            calib_trace.append((label, scale, s, a))
        return sum(amps) / len(amps)

    # bracket expansion: find hi with closed-loop amp(hi) < target (verified, not assumed)
    lo, hi = max(1.0, scale0 * 0.3), scale0 * 3.0
    amp_lo = closed_loop_amp(lo)
    amp_hi = closed_loop_amp(hi)
    print(f"  bracket check: amp({lo:.1f})={amp_lo:.4f}  amp({hi:.1f})={amp_hi:.4f} "
          f"(target {mom_amp_target:.4f})", flush=True)
    expand = 0
    while amp_hi > mom_amp_target and expand < 6:
        lo, hi = hi, hi * 2.5
        amp_lo, amp_hi = amp_hi, closed_loop_amp(hi)
        expand += 1
        print(f"  expanding bracket (amp(hi) still above target): "
              f"lo={lo:.1f}(amp={amp_lo:.4f}) hi={hi:.1f}(amp={amp_hi:.4f})", flush=True)
    if amp_hi > mom_amp_target:
        print("  WARNING: could not bracket target amp within expansion budget; "
              "proceeding with best available bracket.", flush=True)
    n_iter = 9
    for it in range(n_iter):
        cand = math.sqrt(lo * hi)
        n0 = len(calib_trace)
        m_amp = closed_loop_amp(cand, label=f"bisect{it}")
        rows_added = calib_trace[n0:]
        print(f"  iter {it}: scale={cand:.3f} amps={[round(a,4) for _, _, _, a in rows_added]} "
              f"mean={m_amp:.4f} (target {mom_amp_target:.4f})", flush=True)
        if m_amp > mom_amp_target:
            lo = cand   # amp decreases as scale increases -> need larger scale
        else:
            hi = cand
    scale_ofi_matched = math.sqrt(lo * hi)
    print(f"  MATCHED OFI SCALE = {scale_ofi_matched:.3f}", flush=True)

    with open(os.path.join(OUTDIR, "mechanism_calibration_raw.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iter", "scale", "seed", "amp"])
        w.writeheader()
        for it, cand, seed, amp in calib_trace:
            w.writerow(dict(iter=it, scale=cand, seed=seed, amp=amp))

    # ----------------------------------------------------------------- Step 3: final matched OFI closed-loop (the "real" OFI condition, reused from calib is NOT reused -- fresh never-used seeds)
    print("=== Step 3: OFI closed-loop at matched scale, fresh seeds (main 'real' condition) ===",
          flush=True)
    ofi_seeds = [430001 + i for i in range(N_SEEDS)]
    with mp.Pool(processes=N_SEEDS) as pool:
        ofi_real = pool.map(official_real_job,
                            [("ofi_real", "ofi", scale_ofi_matched, s) for s in ofi_seeds])
    ofi_amp_final, ofi_amp_final_sem, _ = mean_sem([r["amp"] for r in ofi_real])
    print(f"  OFI closed-loop amp @ matched scale = {ofi_amp_final:.4f} +/- {ofi_amp_final_sem:.4f} "
          f"(target was {mom_amp_target:.4f})", flush=True)

    # ----------------------------------------------------------------- Step 4: shadow (open-loop, >=3 independent driving series, matched scale for OFI / unchanged scale for momentum)
    print("=== Step 4: shadow (open-loop, matched amplitude, 3 independent driving series) ===",
          flush=True)
    # IMPORTANT: the shadow's exogenous driving series comes from an OPEN-LOOP (phi=0)
    # baseline market, whose raw ofi_w has SMALLER natural magnitude than the CLOSED-LOOP
    # ofi_w (the feedback loop itself amplifies |ofi_w| as the book dries -- this is why
    # the Step-2 closed-loop bisection needed a scale ~3x the open-loop analytic guess).
    # Reusing `scale_ofi_matched` (calibrated on the CLOSED loop) to transform the
    # OPEN-LOOP baseline series under-amplitudes the OFI shadow relative to the target
    # (checked: ~0.11-0.14 instead of 0.269) -- an amplitude mismatch specific to the
    # shadow leg that would silently reintroduce exactly the confound this experiment
    # exists to remove. Fix: calibrate a SEPARATE, per-baseline-series shadow scale so the
    # shadow driving signal's OWN mean|pbuy-0.5| hits the same target as momentum/closed
    # -loop OFI (cheap analytic bisection over the saved series, no simulation needed).
    print("  per-series OFI shadow scale (matched to target on the BASELINE series):",
          flush=True)
    ofi_shadow_scales = []
    for i in range(N_SHADOW_SERIES):
        s = match_scale_from_series(base_signals[i]["ofi"], mom_amp_target)
        ofi_shadow_scales.append(s)
        print(f"    base {i}: shadow scale={s:.2f} (closed-loop matched scale was "
              f"{scale_ofi_matched:.2f})", flush=True)

    shadow_jobs = []
    seed_ctr = 440001
    per_series = N_SEEDS // N_SHADOW_SERIES  # 2 seeds per series (6/3)
    extra = N_SEEDS - per_series * N_SHADOW_SERIES
    for i in range(N_SHADOW_SERIES):
        n_this = per_series + (1 if i < extra else 0)
        mom_pb = [0.5 + 0.5 * math.tanh(v / MOM_SCALE) for v in base_signals[i]["mom"]]
        ofi_pb = [0.5 + 0.5 * math.tanh(v / ofi_shadow_scales[i]) for v in base_signals[i]["ofi"]]
        for _ in range(n_this):
            shadow_jobs.append((f"mom_shadow_b{i}", seed_ctr, mom_pb)); seed_ctr += 1
            shadow_jobs.append((f"ofi_shadow_b{i}", seed_ctr, ofi_pb)); seed_ctr += 1
    with mp.Pool(processes=8) as pool:
        shadow_res = pool.map(ext_job, shadow_jobs)

    # ----------------------------------------------------------------- Step 5: replay
    # sim_run's out['pbuy'] is post-burn-in ONLY (length N_EVENTS-BURN_IN) and cannot be
    # re-indexed by raw event index e over range(N_EVENTS) for a fresh receiving market
    # (whose own burn-in period needs a value too). Generate dedicated FULL-LENGTH
    # closed-loop pbuy recordings via the local run_loop (record_real_pbuy_job), with
    # FRESH seeds independent of the official real-condition seeds, then replay each into
    # a fresh market with yet another fresh seed (closed-loop-generated signal, open-loop
    # application). Faithfulness of run_loop vs official sim_run is cross-checked below.
    print("=== Step 5: replay (closed-loop pbuy series replayed open-loop) ===", flush=True)
    replay_src_jobs = ([("mom_src", "price_momentum", MOM_SCALE, 445001 + i) for i in range(N_SEEDS)]
                       + [("ofi_src", "ofi", scale_ofi_matched, 446001 + i) for i in range(N_SEEDS)])
    with mp.Pool(processes=8) as pool:
        replay_src = pool.map(record_real_pbuy_job, replay_src_jobs)
    mom_src = [r for r in replay_src if r["label"] == "mom_src"]
    ofi_src = [r for r in replay_src if r["label"] == "ofi_src"]
    mom_src_fn, mom_src_sem, _ = mean_sem([r["frac_none"] for r in mom_src])
    ofi_src_fn, ofi_src_sem, _ = mean_sem([r["frac_none"] for r in ofi_src])
    mom_official_fn, _, _ = mean_sem([r["frac_none"] for r in mom_real])
    ofi_official_fn, _, _ = mean_sem([r["frac_none"] for r in ofi_real])
    print(f"  faithfulness check (run_loop 'real' vs official sim_run 'real'): "
          f"momentum {mom_src_fn:.4f}+/-{mom_src_sem:.4f} (official {mom_official_fn:.4f}); "
          f"ofi {ofi_src_fn:.4f}+/-{ofi_src_sem:.4f} (official {ofi_official_fn:.4f})",
          flush=True)
    replay_jobs = []
    for i, r in enumerate(mom_src):
        replay_jobs.append((f"mom_replay", 450001 + i, r["pbuy"]))
    for i, r in enumerate(ofi_src):
        replay_jobs.append((f"ofi_replay", 460001 + i, r["pbuy"]))
    with mp.Pool(processes=8) as pool:
        replay_res = pool.map(ext_job, replay_jobs)

    # ----------------------------------------------------------------- write main matched-comparison raw CSV
    main_rows = []
    for r in mom_real:
        main_rows.append(dict(rule="momentum", condition="real", seed=r["seed"],
                              frac_none=r["frac_none"], amp=r["amp"], persistence="",
                              scale=MOM_SCALE))
    for r in ofi_real:
        main_rows.append(dict(rule="ofi", condition="real", seed=r["seed"],
                              frac_none=r["frac_none"], amp=r["amp"], persistence="",
                              scale=scale_ofi_matched))
    for r in shadow_res:
        rule = "momentum" if r["label"].startswith("mom_") else "ofi"
        if rule == "momentum":
            scale = MOM_SCALE
        else:
            series_idx = int(r["label"].split("_b")[-1])
            scale = ofi_shadow_scales[series_idx]
        main_rows.append(dict(rule=rule, condition="shadow", seed=r["seed"],
                              frac_none=r["frac_none"], amp=r["amp"],
                              persistence=r["persistence"], scale=scale))
    for r in replay_res:
        rule = "momentum" if r["label"].startswith("mom_") else "ofi"
        scale = MOM_SCALE if rule == "momentum" else scale_ofi_matched
        main_rows.append(dict(rule=rule, condition="replay", seed=r["seed"],
                              frac_none=r["frac_none"], amp=r["amp"],
                              persistence=r["persistence"], scale=scale))
    out_csv = os.path.join(OUTDIR, "mechanism_matched_raw.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rule", "condition", "seed", "frac_none", "amp",
                                          "persistence", "scale"])
        w.writeheader()
        for row in main_rows:
            w.writerow(row)
    print(f"  wrote {out_csv} ({len(main_rows)} rows)", flush=True)

    # ----------------------------------------------------------------- Step 6: amplitude x persistence continuum (synthetic telegraph drive)
    print("=== Step 6: amplitude x persistence continuum grid (synthetic telegraph drive) ===",
          flush=True)
    amp_levels = [0.13, mom_amp_target, 0.40]          # low / matched-target / high
    persist_levels = [8.0, 30.0, 60.0, 110.0]          # momentum-like .. OFI-like
    n_seeds_grid = 4
    grid_jobs = []
    seed_ctr = 470001
    for a in amp_levels:
        for p in persist_levels:
            for _ in range(n_seeds_grid):
                grid_jobs.append((a, p, seed_ctr)); seed_ctr += 1
    with mp.Pool(processes=8) as pool:
        grid_res = pool.map(continuum_job, grid_jobs)
    out_csv2 = os.path.join(OUTDIR, "mechanism_continuum_raw.csv")
    with open(out_csv2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["amplitude", "persistence", "seed", "frac_none",
                                          "realized_amp", "realized_persistence"])
        w.writeheader()
        for r in grid_res:
            w.writerow(r)
    print(f"  wrote {out_csv2} ({len(grid_res)} rows)", flush=True)

    # ----------------------------------------------------------------- reflexive-component summary
    print("=== Reflexive-component summary (real - amplitude-matched shadow) ===", flush=True)
    summary_rows = []
    for rule in ("momentum", "ofi"):
        real_vals = [r["frac_none"] for r in main_rows if r["rule"] == rule and r["condition"] == "real"]
        shadow_vals = [r["frac_none"] for r in main_rows if r["rule"] == rule and r["condition"] == "shadow"]
        replay_vals = [r["frac_none"] for r in main_rows if r["rule"] == rule and r["condition"] == "replay"]
        m_r, s_r, n_r = mean_sem(real_vals)
        m_s, s_s, n_s = mean_sem(shadow_vals)
        m_p, s_p, n_p = mean_sem(replay_vals)
        reflexive = m_r - m_s
        reflexive_sem = (s_r ** 2 + s_s ** 2) ** 0.5
        z = reflexive / reflexive_sem if reflexive_sem > 0 else float("inf")
        print(f"  [{rule}] real={m_r:.4f}+/-{s_r:.4f} (n={n_r})  shadow={m_s:.4f}+/-{s_s:.4f} "
              f"(n={n_s})  replay={m_p:.4f}+/-{s_p:.4f} (n={n_p})", flush=True)
        print(f"           reflexive component = {reflexive:+.4f} +/- {reflexive_sem:.4f} "
              f"(z={z:.2f})", flush=True)
        summary_rows.append(dict(rule=rule, real_mean=m_r, real_sem=s_r, real_n=n_r,
                                 shadow_mean=m_s, shadow_sem=s_s, shadow_n=n_s,
                                 replay_mean=m_p, replay_sem=s_p, replay_n=n_p,
                                 reflexive_component=reflexive, reflexive_sem=reflexive_sem,
                                 z=z))
    with open(os.path.join(OUTDIR, "mechanism_reflexive_component.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)

    with open(os.path.join(OUTDIR, "mechanism_calibration_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["momentum_scale", "momentum_amp_target",
                                          "momentum_amp_target_sem", "ofi_scale_matched",
                                          "ofi_amp_final", "ofi_amp_final_sem",
                                          "persist_ofi_base0", "persist_mom_base0",
                                          "persist_ofi_base1", "persist_mom_base1",
                                          "persist_ofi_base2", "persist_mom_base2"])
        w.writeheader()
        w.writerow(dict(momentum_scale=MOM_SCALE, momentum_amp_target=mom_amp_target,
                        momentum_amp_target_sem=mom_amp_target_sem,
                        ofi_scale_matched=scale_ofi_matched, ofi_amp_final=ofi_amp_final,
                        ofi_amp_final_sem=ofi_amp_final_sem,
                        persist_ofi_base0=base_signals[0]["persist_ofi"],
                        persist_mom_base0=base_signals[0]["persist_mom"],
                        persist_ofi_base1=base_signals[1]["persist_ofi"],
                        persist_mom_base1=base_signals[1]["persist_mom"],
                        persist_ofi_base2=base_signals[2]["persist_ofi"],
                        persist_mom_base2=base_signals[2]["persist_mom"]))

    print(f"=== DONE in {time.time()-t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
