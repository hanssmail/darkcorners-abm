"""Iteration-3 aggregation + figures for the definitive amplitude-matched mechanism
experiment (evidence/sweep_mechanism_matched.py).

Reads:
  evidence/data/mechanism_matched_raw.csv       (rule, condition, seed, frac_none, amp, ...)
  evidence/data/mechanism_continuum_raw.csv     (amplitude, persistence, seed, frac_none, ...)
  evidence/data/mechanism_calibration_summary.csv
  evidence/data/mechanism_reflexive_component.csv

Writes:
  evidence/data/mechanism_matched_aggregated.csv
  evidence/data/mechanism_continuum_aggregated.csv
  paper/figures/mechanism_matched_closed_shadow_replay.png
  paper/figures/mechanism_continuum_heatmap.png
"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "evidence", "data")
FIG = os.path.join(BASE, "paper", "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))


def mean_sem(xs):
    xs = list(xs)
    n = len(xs)
    m = float(np.mean(xs))
    s = float(np.std(xs, ddof=1) / n ** 0.5) if n > 1 else 0.0
    return m, s, n


# --------------------------------------------------------------- aggregate matched comparison
def aggregate_matched():
    rows = load("mechanism_matched_raw.csv")
    g = defaultdict(list)
    for r in rows:
        g[(r["rule"], r["condition"])].append(float(r["frac_none"]))
    out = []
    for (rule, cond), vals in g.items():
        m, s, n = mean_sem(vals)
        out.append(dict(rule=rule, condition=cond, mean_frac_none=m, sem=s, n=n))
    out_csv = os.path.join(DATA, "mechanism_matched_aggregated.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rule", "condition", "mean_frac_none", "sem", "n"])
        w.writeheader()
        for r in out:
            w.writerow(r)
    print(f"wrote {out_csv}")
    return out


def fig_matched_bars(agg):
    conds = ["real", "shadow", "replay"]
    rules = ["momentum", "ofi"]
    colors = {"real": "#1b1b1b", "shadow": "#d95f02", "replay": "#7570b3"}
    idx = {(r["rule"], r["condition"]): r for r in agg}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, rule in zip(axes, rules):
        means = [idx[(rule, c)]["mean_frac_none"] for c in conds]
        sems = [idx[(rule, c)]["sem"] for c in conds]
        bars = ax.bar(conds, means, yerr=sems, capsize=5,
                      color=[colors[c] for c in conds], alpha=0.85)
        for b, m, s in zip(bars, means, sems):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 0.01, f"{m:.3f}",
                   ha="center", va="bottom", fontsize=9)
        title = "price-momentum (scale=2.0, reference)" if rule == "momentum" \
            else "OFI (scale matched to momentum's amplitude)"
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(r"$\mathrm{frac\_none}$" if rule == "momentum" else "")
        ax.set_ylim(0, 0.5)
    fig.suptitle("Amplitude-matched: closed-loop (real) vs open-loop shadow vs replay, "
                 r"corner $(\phi,\kappa)=(0.9,1.0)$, mean$\pm$SEM, n=6/condition",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIG, "mechanism_matched_closed_shadow_replay.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------- continuum grid
def aggregate_continuum():
    rows = load("mechanism_continuum_raw.csv")
    g = defaultdict(list)
    for r in rows:
        g[(float(r["amplitude"]), float(r["persistence"]))].append(float(r["frac_none"]))
    out = []
    for (a, p), vals in g.items():
        m, s, n = mean_sem(vals)
        out.append(dict(amplitude=a, persistence=p, mean_frac_none=m, sem=s, n=n))
    out_csv = os.path.join(DATA, "mechanism_continuum_aggregated.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["amplitude", "persistence", "mean_frac_none", "sem", "n"])
        w.writeheader()
        for r in sorted(out, key=lambda r: (r["amplitude"], r["persistence"])):
            w.writerow(r)
    print(f"wrote {out_csv}")
    return out


def fig_continuum_heatmap(agg, calib_summary, matched_agg):
    amps = sorted(set(r["amplitude"] for r in agg))
    persists = sorted(set(r["persistence"] for r in agg))
    Z = np.full((len(persists), len(amps)), np.nan)
    for r in agg:
        Z[persists.index(r["persistence"]), amps.index(r["amplitude"])] = r["mean_frac_none"]

    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="inferno", vmin=0,
                  extent=[0, len(amps), 0, len(persists)])
    ax.set_xticks(np.arange(len(amps)) + 0.5)
    ax.set_xticklabels([f"{a:.2f}" for a in amps])
    ax.set_yticks(np.arange(len(persists)) + 0.5)
    ax.set_yticklabels([f"{p:.0f}" for p in persists])
    for i, p in enumerate(persists):
        for j, a in enumerate(amps):
            ax.text(j + 0.5, i + 0.5, f"{Z[i, j]:.3f}", ha="center", va="center",
                   color="white" if Z[i, j] < 0.5 * np.nanmax(Z) else "black", fontsize=8)
    ax.set_xlabel("open-loop drive amplitude  mean|pbuy-0.5|")
    ax.set_ylabel("open-loop drive persistence  (mean run length, events)")
    ax.set_title("Amplitude x persistence continuum (synthetic telegraph drive)\n"
                "frac_none, corner (phi,kappa)=(0.9,1.0), mean of n=4 seeds/cell", fontsize=10)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("frac_none")

    # overlay the natural operating points of momentum / matched-OFI (measured, not grid)
    mom_amp = calib_summary["momentum_amp_target"]
    ofi_amp = calib_summary["ofi_amp_final"]
    mom_persist = np.mean([calib_summary[f"persist_mom_base{i}"] for i in range(3)])
    ofi_persist = np.mean([calib_summary[f"persist_ofi_base{i}"] for i in range(3)])

    def coord(a, p):
        # linear position within the axis in grid units, interpolated between tick centers
        a_lo = max(x for x in amps if x <= a) if a >= amps[0] else amps[0]
        a_hi = min(x for x in amps if x >= a) if a <= amps[-1] else amps[-1]
        j = amps.index(a_lo) + (0 if a_hi == a_lo else (a - a_lo) / (a_hi - a_lo) * (amps.index(a_hi) - amps.index(a_lo)))
        p_lo = max(x for x in persists if x <= p) if p >= persists[0] else persists[0]
        p_hi = min(x for x in persists if x >= p) if p <= persists[-1] else persists[-1]
        i = persists.index(p_lo) + (0 if p_hi == p_lo else (p - p_lo) / (p_hi - p_lo) * (persists.index(p_hi) - persists.index(p_lo)))
        return j + 0.5, i + 0.5

    jx, iy = coord(mom_amp, mom_persist)
    ax.scatter([jx], [iy], marker="*", s=260, color="cyan", edgecolor="black", linewidth=1,
              label=f"momentum (real: {mom_amp:.2f}, {mom_persist:.0f} ev)", zorder=5)
    jx2, iy2 = coord(ofi_amp, ofi_persist)
    ax.scatter([jx2], [iy2], marker="P", s=220, color="lime", edgecolor="black", linewidth=1,
              label=f"OFI-matched (real: {ofi_amp:.2f}, {ofi_persist:.0f} ev)", zorder=5)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    out = os.path.join(FIG, "mechanism_continuum_heatmap.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    matched_agg = aggregate_matched()
    fig_matched_bars(matched_agg)
    continuum_agg = aggregate_continuum()
    calib_rows = load("mechanism_calibration_summary.csv")
    calib = {k: float(v) for k, v in calib_rows[0].items()}
    fig_continuum_heatmap(continuum_agg, calib, matched_agg)


if __name__ == "__main__":
    main()
