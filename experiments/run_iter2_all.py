"""Iteration-2 orchestrator: runs the four robustness sweeps SEQUENTIALLY (each uses its
own mp.Pool(8) internally, so running them one-after-another rather than concurrently
avoids oversubscribing the 8 cores). Single nohup'd process, single log file, so the
detached-job contract only requires watching one PID.

Order (cheapest/most-informative first, per calibration in scratchpad/calib.py):
  1. rule_robustness (ofi signal grid + null + shadow/replay control)   ~ a few min
  2. horizon_robustness (window & scale sweep at corner + onset)        ~ a couple min
  3. onset_boundary (fine phi scan x 3 kappa rows + null)               ~ a couple min
  4. liquidity_robustness_cut v2 (RMS-definition fix rerun, + phi=0.45) ~ a couple min
Calibration (10 single runs, `scratchpad/calib.py`): REAL runs with phi>0,kappa>0 are
fast (5-14s); scrambled / phi=0 runs are slow (30-34s, dense book). Grids below were
sized off this so the whole batch should land well under the 30-min sweep budget.
"""
import os
import sys
import time
import subprocess

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

EVID_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = "/private/tmp/claude-501/-Users-jannovotny-Documents-Work-ClaudeProjects-IsingMarkets/18fb7f48-99a5-4179-8536-c3962e32660a/scratchpad/run_iter2_all.log"

SCRIPTS = [
    "sweep_rule_robustness.py",
    "sweep_horizon_robustness.py",
    "sweep_onset_boundary.py",
    "liquidity_robustness_cut.py",
]


def main():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as logf:
        t0 = time.time()
        logf.write(f"=== run_iter2_all.py starting, {len(SCRIPTS)} stages ===\n")
        logf.flush()
        for script in SCRIPTS:
            ts = time.time()
            logf.write(f"--- stage start: {script} ---\n")
            logf.flush()
            path = os.path.join(EVID_DIR, script)
            r = subprocess.run([sys.executable, path], env=os.environ.copy(),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            logf.write(r.stdout.decode(errors="replace"))
            logf.write(f"--- stage end: {script}, returncode={r.returncode}, "
                       f"elapsed {time.time()-ts:.0f}s ---\n")
            logf.flush()
            if r.returncode != 0:
                logf.write(f"!!! STAGE FAILED: {script} -- continuing to next stage anyway !!!\n")
                logf.flush()
        logf.write(f"=== run_iter2_all.py DONE, total {time.time()-t0:.0f}s ===\n")


if __name__ == "__main__":
    main()
