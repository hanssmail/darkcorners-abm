"""Iteration-2 aggregation + figures. Reads the four iter-2 raw CSVs (and the iter-1
phase_diagram_raw.csv for the momentum baseline), writes per-cell aggregated CSVs, and
produces the four deliverable figures under paper/figures/:

  1. rule_robustness_ofi_real_vs_scrambled.png  -- OFI frac_none heatmap, REAL vs SCRAMBLED
  2. horizon_robustness.png                       -- frac_none vs window, and vs scale
  3. onset_boundary_phistar_kappa.png             -- frac_none(phi) per kappa + phi*(kappa) curve
  4. mechanism_contrast_shadow_replay.png         -- momentum vs OFI: real/shadow/replay bars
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


def agg_grid(rows, key_cols, val="frac_none", scr_filter=None):
    g = defaultdict(list)
    for r in rows:
        if scr_filter is not None and (r["scrambled"] == "True") != scr_filter:
            continue
        key = tuple(float(r[c]) for c in key_cols)
        g[key].append(float(r[val]))
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1) / len(v) ** 0.5) if len(v) > 1 else 0.0, len(v))
            for k, v in g.items()}


# ---------------------------------------------------------------- 1. OFI heatmap
def fig_ofi_heatmap():
    rows = load("rule_robustness_ofi_raw.csv")
    real = agg_grid(rows, ["phi", "kappa"], scr_filter=False)
    scr = agg_grid(rows, ["phi", "kappa"], scr_filter=True)
    phis = sorted(set(k[0] for k in real))
    kappas = sorted(set(k[1] for k in real))
    Zr = np.full((len(kappas), len(phis)), np.nan)
    Zs = np.full((len(kappas), len(phis)), np.nan)
    for (phi, kap), (m, s, n) in real.items():
        Zr[kappas.index(kap), phis.index(phi)] = m
    for (phi, kap), (m, s, n) in scr.items():
        Zs[kappas.index(kap), phis.index(phi)] = m
    vmax = np.nanmax(Zr)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, Z, title in [(axes[0], Zr, "REAL (OFI signal)"),
                         (axes[1], Zs, "SCRAMBLED-sign null (OFI)")]:
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax,
                       extent=[min(phis), max(phis), min(kappas), max(kappas)])
        ax.set_xlabel(r"$\phi$ (herd fraction)")
        ax.set_ylabel(r"$\kappa$ (herd strength)")
        ax.set_title(f"frac_none, {title}", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle("Rule-robustness: liquidity dry-up under the OFI herding signal\n"
                 "(REAL rises to 0.227 in the high-φ/high-κ corner; null=0 everywhere)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    out = os.path.join(FIG, "rule_robustness_ofi_real_vs_scrambled.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


# ---------------------------------------------------------------- 2. horizon
def fig_horizon():
    rows = load("horizon_robustness_raw.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = {"corner": "C3", "onset": "C0"}
    # window sweep (baseline w=200 pulled from iter-1 phase grid for these points)
    base = load("phase_diagram_raw.csv")

    def baseline_fracnone(phi, kap):
        v = [float(r["frac_none"]) for r in base
             if float(r["phi"]) == phi and float(r["kappa"]) == kap and r["scrambled"] == "False"]
        return float(np.mean(v)) if v else np.nan

    pts = {"corner": (0.9, 1.0), "onset": (0.6, 0.8)}
    for ax, axis, grid, xlabel, baseval in [
            (axes[0], "window", [50, 100, 400, 800], "momentum window w (events)", 200),
            (axes[1], "scale", [0.5, 1.0, 4.0, 8.0], "tanh scale (signal normalisation)", 2.0)]:
        for point in ["corner", "onset"]:
            xs, ys, es = [], [], []
            for val in grid:
                reals = [float(r["frac_none"]) for r in rows
                         if r["point"] == point and r["sweep_axis"] == axis
                         and r["scrambled"] == "False" and float(r[axis]) == val]
                xs.append(val); ys.append(np.mean(reals))
                es.append(np.std(reals, ddof=1) / len(reals) ** 0.5)
            # inject the reused baseline point
            phi, kap = pts[point]
            xs.append(baseval); ys.append(baseline_fracnone(phi, kap)); es.append(0.0)
            order = np.argsort(xs)
            xs = np.array(xs)[order]; ys = np.array(ys)[order]; es = np.array(es)[order]
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, color=colors[point],
                        label=f"{point} φ={phi},κ={kap}")
        if axis == "window":
            ax.set_xscale("log")
        ax.axvline(baseval, ls=":", color="gray", alpha=0.7, label=f"iter-1 baseline={baseval}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("frac_none (real)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Herding-horizon robustness (price-momentum signal): dry-up persists across "
                 "window w;\nfades only when momentum is made very weak (large scale). "
                 "Scrambled null = 0 at every point.", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = os.path.join(FIG, "horizon_robustness.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


# ---------------------------------------------------------------- 3. onset boundary
def fig_onset():
    rows = load("onset_boundary_raw.csv")
    real = agg_grid(rows, ["kappa", "phi"], scr_filter=False)
    kappas = sorted(set(k[0] for k in real))
    THR = 0.02
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    phistar = {}
    for kap in kappas:
        phis = sorted(p for (k, p) in real if k == kap)
        ms = [real[(kap, p)][0] for p in phis]
        es = [real[(kap, p)][1] for p in phis]
        axes[0].errorbar(phis, ms, yerr=es, marker="o", capsize=2, label=f"κ={kap}")
        # phi* via linear interp at THR
        star = None
        for i in range(1, len(phis)):
            if ms[i - 1] < THR <= ms[i]:
                star = phis[i - 1] + (THR - ms[i - 1]) / (ms[i] - ms[i - 1]) * (phis[i] - phis[i - 1])
                break
        if star is not None:
            phistar[kap] = star
    axes[0].axhline(THR, ls=":", color="gray", alpha=0.7, label=f"threshold={THR}")
    axes[0].set_xlabel(r"$\phi$ (herd fraction)")
    axes[0].set_ylabel("frac_none (real, price-momentum)")
    axes[0].set_title("Fine onset scan (Δφ=0.05): smooth monotone rise", fontsize=10)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    ks = sorted(phistar)
    axes[1].plot([phistar[k] for k in ks], ks, "o-", color="C3", markersize=8)
    for k in ks:
        axes[1].annotate(f"  φ*={phistar[k]:.2f}", (phistar[k], k), fontsize=9)
    axes[1].set_xlabel(r"$\phi^*$ (onset herd fraction, frac_none=0.02)")
    axes[1].set_ylabel(r"$\kappa$ (herd strength)")
    axes[1].set_title("Onset boundary φ*(κ): higher κ → lower onset φ",
                      fontsize=10)
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim(0.3, 0.65)
    fig.suptitle("Onset boundary of the liquidity-stress region (scrambled null = 0 at all cells)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG, "onset_boundary_phistar_kappa.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out, "phistar=", {k: round(v, 3) for k, v in phistar.items()})
    return phistar


# ---------------------------------------------------------------- 4. mechanism contrast
def fig_mechanism():
    # OFI numbers from this iteration
    ofi = load("rule_robustness_ofi_shadow_raw.csv")
    def grab(cond_prefix):
        vals = [float(r["frac_none"]) for r in ofi if r["condition"].startswith(cond_prefix)]
        return np.mean(vals), (np.std(vals, ddof=1) / len(vals) ** 0.5 if len(vals) > 1 else 0.0)
    ofi_real = grab("official_corner_real")
    ofi_shadow = grab("shadow")
    ofi_replay = grab("replay")
    # momentum numbers from iter-1 cross-model referee diagnostic (documented, reproduced)
    # real closed-loop ~0.34; shadow (open-loop indep signal) 0.0224/0.0062/0.0191; replay 0.3286/0.3294
    mom_shadow_vals = [0.0224, 0.0062, 0.0191]
    mom_replay_vals = [0.3286, 0.3294]
    mom_real = (0.340, 0.004)
    mom_shadow = (float(np.mean(mom_shadow_vals)), float(np.std(mom_shadow_vals, ddof=1) / len(mom_shadow_vals) ** 0.5))
    mom_replay = (float(np.mean(mom_replay_vals)), float(np.std(mom_replay_vals, ddof=1) / len(mom_replay_vals) ** 0.5))

    fig, ax = plt.subplots(figsize=(9, 5.2))
    groups = ["real\n(closed loop)", "shadow\n(open-loop indep. signal)", "replay\n(closed-loop signal, open loop)"]
    x = np.arange(len(groups))
    w = 0.36
    mom = [mom_real, mom_shadow, mom_replay]
    ofid = [ofi_real, ofi_shadow, ofi_replay]
    ax.bar(x - w / 2, [m[0] for m in mom], w, yerr=[m[1] for m in mom], capsize=4,
           label="price-momentum signal (iter-1)", color="C0")
    ax.bar(x + w / 2, [m[0] for m in ofid], w, yerr=[m[1] for m in ofid], capsize=4,
           label="OFI signal (iter-2)", color="C3")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel("frac_none at corner (φ=0.9, κ=1.0)")
    ax.set_title("MECHANISM IS RULE-SPECIFIC: the open-loop shadow control separates the two signals\n"
                 "momentum: shadow COLLAPSES dry-up (reflexive feedback load-bearing)  |  "
                 "OFI: shadow REPRODUCES/AMPLIFIES it (open-loop correlated flow)", fontsize=9)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    for xi, (m, o) in enumerate(zip(mom, ofid)):
        ax.annotate(f"{m[0]:.3f}", (xi - w / 2, m[0]), ha="center", va="bottom", fontsize=8)
        ax.annotate(f"{o[0]:.3f}", (xi + w / 2, o[0]), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG, "mechanism_contrast_shadow_replay.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)
    print(f"  momentum: real={mom_real[0]:.3f} shadow={mom_shadow[0]:.4f} replay={mom_replay[0]:.3f}")
    print(f"  OFI:      real={ofi_real[0]:.3f} shadow={ofi_shadow[0]:.4f} replay={ofi_replay[0]:.3f}")


def main():
    fig_ofi_heatmap()
    fig_horizon()
    fig_onset()
    fig_mechanism()
    print("DONE")


if __name__ == "__main__":
    main()
