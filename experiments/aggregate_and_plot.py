"""Aggregate the raw phase-diagram sweep (phase_diagram_raw.csv) into per-cell
mean+-SEM (real vs scrambled), write the aggregated CSV, and produce:
  - 2D heatmaps (order parameters over the phi x kappa grid), REAL condition
  - a "genuine channel" heatmap: REAL - SCRAMBLED (imitation channel only)
  - a 1D cut across the located Dark Corner (fixed kappa, phi swept), real vs scrambled

Headless matplotlib (Agg backend), consistent with the sibling `research/` workspace
figure convention.
"""
import csv
import os
import math
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(BASE, "evidence", "data", "phase_diagram_raw.csv")
AGG_CSV = os.path.join(BASE, "evidence", "data", "phase_diagram_aggregated.csv")
FIG_DIR = os.path.join(BASE, "paper", "figures")

METRICS = ["rms_mispricing", "vol25", "max_abs_dev", "max_drawdown", "frac_none", "mean_dev"]


def load_raw():
    rows = []
    with open(RAW_CSV) as f:
        r = csv.DictReader(f)
        for row in r:
            row["phi"] = float(row["phi"])
            row["kappa"] = float(row["kappa"])
            row["scrambled"] = row["scrambled"] in ("True", "true", "1")
            for m in METRICS:
                row[m] = float(row[m])
            rows.append(row)
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["phi"], row["kappa"], row["scrambled"])].append(row)
    agg_rows = []
    for (phi, kappa, scr), grp in groups.items():
        out = dict(phi=phi, kappa=kappa, scrambled=scr, n=len(grp))
        for m in METRICS:
            vals = np.array([g[m] for g in grp], dtype=float)
            out[f"{m}_mean"] = float(np.mean(vals))
            out[f"{m}_sem"] = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else float("nan")
        agg_rows.append(out)
    return agg_rows


def write_agg_csv(agg_rows):
    fieldnames = ["phi", "kappa", "scrambled", "n"] + [f"{m}_mean" for m in METRICS] + [f"{m}_sem" for m in METRICS]
    os.makedirs(os.path.dirname(AGG_CSV), exist_ok=True)
    with open(AGG_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in agg_rows:
            w.writerow(r)
    print(f"Wrote aggregated CSV: {AGG_CSV} ({len(agg_rows)} rows)")


def grid_arrays(agg_rows, metric, scrambled):
    phis = sorted(set(r["phi"] for r in agg_rows))
    kappas = sorted(set(r["kappa"] for r in agg_rows))
    Z = np.full((len(kappas), len(phis)), np.nan)
    for r in agg_rows:
        if r["scrambled"] != scrambled:
            continue
        i = kappas.index(r["kappa"])
        j = phis.index(r["phi"])
        Z[i, j] = r[f"{metric}_mean"]
    return phis, kappas, Z


def plot_heatmaps(agg_rows):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    titles = {
        "rms_mispricing": "RMS |mid - fundamental| (REAL)",
        "vol25": "Return volatility, dt=25 (REAL)",
        "max_abs_dev": "Peak |mid - fundamental| excursion (REAL)",
        "max_drawdown": "Max drawdown / 1000-event window (REAL)",
        "frac_none": "Fraction of events with no two-sided mid (REAL)",
        "mean_dev": "Mean signed (mid - fundamental) (REAL)",
    }
    for ax, metric in zip(axes.flat, METRICS):
        phis, kappas, Z = grid_arrays(agg_rows, metric, scrambled=False)
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap="inferno",
                        extent=[min(phis), max(phis), min(kappas), max(kappas)])
        ax.set_xlabel("phi (herd fraction)")
        ax.set_ylabel("kappa (herd strength)")
        ax.set_title(titles[metric], fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Phase diagram: micromarket CDA+ZI+chartist herding "
                  "(phi x kappa grid, 5 seeds/cell, REAL condition)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "phase_diagram_heatmaps.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote figure: {out}")


def plot_real_vs_scrambled(agg_rows):
    """The key contrast figure: rms_mispricing, frac_none, max_drawdown as REAL (top row)
    vs SCRAMBLED-null (bottom row), shared colour scale per column so imitation-specific
    structure is visually separable from the mechanical/composition null."""
    cols = [("rms_mispricing", "RMS |mid - fundamental|"),
            ("frac_none", "Frac. events, no two-sided mid (liquidity dry-up)"),
            ("max_drawdown", "Max drawdown / 1000-event window")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for c, (metric, title) in enumerate(cols):
        phis, kappas, Zr = grid_arrays(agg_rows, metric, scrambled=False)
        _, _, Zs = grid_arrays(agg_rows, metric, scrambled=True)
        vmin = float(np.nanmin([Zr, Zs]))
        vmax = float(np.nanmax([Zr, Zs]))
        for r, (Z, cond) in enumerate([(Zr, "REAL"), (Zs, "SCRAMBLED null")]):
            ax = axes[r, c]
            im = ax.imshow(Z, origin="lower", aspect="auto", cmap="inferno",
                            vmin=vmin, vmax=vmax,
                            extent=[min(phis), max(phis), min(kappas), max(kappas)])
            ax.set_xlabel("phi (herd fraction)")
            ax.set_ylabel("kappa (herd strength)")
            ax.set_title(f"{title}\n[{cond}]", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Order parameters: REAL herding (top) vs SCRAMBLED-sign null (bottom), "
                  "shared colour scale per column", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "phase_diagram_real_vs_scrambled.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote figure: {out}")


def plot_channel_heatmap(agg_rows):
    """REAL - SCRAMBLED for rms_mispricing: isolates the genuine imitation channel
    from the mechanical composition/liquidity-dilution channel (present in both)."""
    phis, kappas, Zr = grid_arrays(agg_rows, "rms_mispricing", scrambled=False)
    _, _, Zs = grid_arrays(agg_rows, "rms_mispricing", scrambled=True)
    D = Zr - Zs
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    vmax = np.nanmax(np.abs(D))
    im = ax.imshow(D, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                    extent=[min(phis), max(phis), min(kappas), max(kappas)])
    ax.set_xlabel("phi (herd fraction)")
    ax.set_ylabel("kappa (herd strength)")
    ax.set_title("Genuine imitation channel: RMS|mid-fund| REAL - SCRAMBLED\n"
                  "(severs mechanical ZI-dilution channel, shared by both)", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.85, label="REAL - SCRAMBLED (ticks)")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "phase_diagram_channel_decomposition.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote figure: {out}")
    return D, phis, kappas


def plot_cut(agg_rows, kappa_fixed):
    """1D cut across the phi axis at fixed kappa: real vs scrambled, with SEM,
    for rms_mispricing and frac_none -- to characterise sharp vs smooth transition."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, ylabel in zip(axes, ["rms_mispricing", "frac_none"],
                                  ["RMS |mid - fundamental|", "frac. events, no two-sided mid"]):
        for scr, label, style in [(False, "real", "o-"), (True, "scrambled", "s--")]:
            rows = sorted([r for r in agg_rows if r["kappa"] == kappa_fixed and r["scrambled"] == scr],
                          key=lambda r: r["phi"])
            xs = [r["phi"] for r in rows]
            ys = [r[f"{metric}_mean"] for r in rows]
            es = [r[f"{metric}_sem"] for r in rows]
            ax.errorbar(xs, ys, yerr=es, fmt=style, label=label, capsize=3)
        ax.set_xlabel("phi (herd fraction)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"Cut across the Dark-Corner candidate at kappa={kappa_fixed}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, f"phase_diagram_cut_kappa{kappa_fixed}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote figure: {out}")


def main():
    rows = load_raw()
    agg_rows = aggregate(rows)
    write_agg_csv(agg_rows)
    plot_heatmaps(agg_rows)
    plot_real_vs_scrambled(agg_rows)
    D, phis, kappas = plot_channel_heatmap(agg_rows)

    # report where the sharpest cell-to-cell jump in REAL rms_mispricing occurs (candidate Dark Corner)
    _, _, Zr = grid_arrays(agg_rows, "rms_mispricing", scrambled=False)
    print("\nREAL rms_mispricing grid (rows=kappa low->high, cols=phi low->high):")
    print("phi: ", phis)
    for i, k in enumerate(kappas):
        print(f"kappa={k}: ", np.round(Zr[i], 2))

    # largest jump along phi at each kappa row
    print("\nLargest phi-to-phi jump per kappa row (candidate transition location):")
    for i, k in enumerate(kappas):
        row = Zr[i]
        diffs = np.diff(row)
        j = int(np.nanargmax(diffs)) if not np.all(np.isnan(diffs)) else None
        if j is not None:
            print(f"  kappa={k}: biggest jump between phi={phis[j]} and phi={phis[j+1]} "
                  f"(delta={diffs[j]:.2f})")

    # cut at the kappa row with the largest max jump
    max_jump_by_row = []
    for i, k in enumerate(kappas):
        diffs = np.diff(Zr[i])
        max_jump_by_row.append(np.nanmax(diffs) if not np.all(np.isnan(diffs)) else -np.inf)
    best_i = int(np.argmax(max_jump_by_row))
    plot_cut(agg_rows, kappas[best_i])
    # also always cut at kappa=1.0 (strongest herding, most likely Dark Corner) for comparison
    if 1.0 in kappas and kappas[best_i] != 1.0:
        plot_cut(agg_rows, 1.0)

    print("DONE")


if __name__ == "__main__":
    main()
