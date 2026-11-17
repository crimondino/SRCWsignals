"""
N_events at zero coupling vs boson mass, and the N_events > N_SHADE region in the
(boson mass, 1/f) plane, from one or more CSVs with one row per (mass, f):

    <out>_N_vs_mass.png     N_events uncut vs boson mass, one curve per CSV,
                            dashed line at N = --n-shade
    <out>_N_exclusion.png   N_events (cut) = --n-shade contour in (mass, 1/f),
                            one outline per CSV

Default columns are those of make_N_vs_f_mass.py / N_vs_f_mass_estimated.py
(m_eV, f_GeV, N_events, N_uncut); others can be given with --*-col.
Based on hpc_data/spin0/01_spin_bins/finite_coupling/plot_spin_bins.py.

Each mass has its own f grid, so N(f) is interpolated in log N vs log f onto one
common f grid (N clipped at 1e-30 so zeros survive the log). Outside a mass's f range:
  - f above its grid: no self-interaction cut, so N = N_uncut;
  - f below its grid: N = N(f_min) if that is already below --n-shade, otherwise
    unknown (left blank).
Each CSV is drawn only at the masses it contains (absent masses are not N = 0).

Usage
-----
    python plot_N_and_exclusion_vs_mass.py path/to/N_vs_f_mass.csv
    python plot_N_and_exclusion_vs_mass.py a.csv b.csv --labels "chi<0.5" "chi<1" \\
        --n-shade 3 --out figs/compare --title "Spin 0, m=1"
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO_ROOT)
import plot_settings  # noqa: F401  (repo-wide matplotlib style)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from dn_dhdf_compute import hbar_eV_s

N_F = 200
N_FLOOR = 1e-30
SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#1f1f1e", "#8a897f", "#e6e5e0"
MASS_TICKS = [1e-14, 2e-14, 5e-14, 1e-13, 2e-13, 5e-13, 1e-12, 2e-12, 4e-12, 1e-11]
FREQ_TICKS = [10, 20, 50, 100, 200, 500, 1000, 2000]
eV_to_Hz = 1.0 / (np.pi * hbar_eV_s)


def N_on_grid(f, N_cut, N_uncut, log_f_grid, n_shade):
    """N_cut(f) of one mass on the common log f grid (see module docstring)."""
    order = np.argsort(f)
    log_f = np.log10(f[order])
    log_N = np.log10(np.maximum(N_cut[order], N_FLOOR))
    N = 10 ** np.interp(log_f_grid, log_f, log_N)
    N[log_f_grid > log_f[-1]] = N_uncut
    below = log_f_grid < log_f[0]
    N[below] = N[~below][0] if N[~below][0] < n_shade else np.nan
    return N


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.tick_params(which="both", colors=INK_MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"boson mass $\mu$ [eV]", color=INK)


def mass_axes(ax):
    top = ax.secondary_xaxis("top", functions=(lambda m: m * eV_to_Hz, lambda f: f / eV_to_Hz))
    top.set_xlabel(r"$f_{\rm gw}$ [Hz]", color=INK, labelpad=8)
    top.tick_params(which="both", colors=INK_MUTED)
    lo, hi = ax.get_xlim()
    ax.xaxis.set_major_locator(FixedLocator([t for t in MASS_TICKS if lo <= t <= hi]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: (
        rf"$10^{{{int(np.floor(np.log10(x)))}}}$" if np.isclose(x / 10 ** np.floor(np.log10(x)), 1)
        else rf"${x / 10 ** np.floor(np.log10(x)):g}\times 10^{{{int(np.floor(np.log10(x)))}}}$")))
    ax.xaxis.set_minor_formatter(NullFormatter())
    top.xaxis.set_major_locator(FixedLocator(FREQ_TICKS))
    top.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    top.xaxis.set_minor_formatter(NullFormatter())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("csv", nargs="+", help="CSV file(s), one row per (mass, f)")
    p.add_argument("--labels", nargs="+", default=None,
                   help="legend label per CSV (default: parent folder name)")
    p.add_argument("--mass-col", default="m_eV", help="boson mass column [eV] (default m_eV)")
    p.add_argument("--coupling-col", default="f_GeV", help="decay constant f column [GeV] (default f_GeV)")
    p.add_argument("--cut-col", default="N_events", help="N_events with self-interactions (default N_events)")
    p.add_argument("--uncut-col", default="N_uncut", help="N_events at zero coupling (default N_uncut)")
    p.add_argument("--n-shade", type=float, default=3.0, help="N_events threshold (default 3)")
    p.add_argument("--title", default=None, help="title prefix for both plots")
    p.add_argument("--out", default=None,
                   help="output path prefix (default: <first CSV without .csv>); "
                        "writes <out>_N_vs_mass.png and <out>_N_exclusion.png")
    args = p.parse_args()

    paths = [os.path.abspath(c) for c in args.csv]
    labels = args.labels or [os.path.basename(os.path.dirname(c)) or os.path.basename(c) for c in paths]
    if len(labels) != len(paths):
        p.error(f"{len(paths)} CSVs but {len(labels)} labels")
    cols = [args.mass_col, args.coupling_col, args.cut_col, args.uncut_col]
    dfs = []
    for c in paths:
        d = pd.read_csv(c)
        miss = [k for k in cols if k not in d.columns]
        if miss:
            p.error(f"'{c}' has no column(s) {miss}; columns are {list(d.columns)}")
        dfs.append(d)
    out = args.out or os.path.splitext(paths[0])[0]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    title = f"{args.title}, " if args.title else ""
    n_shade = args.n_shade
    colors = ([INK] if len(dfs) == 1 else
              [plt.get_cmap("turbo")(x) for x in np.linspace(0.08, 0.92, len(dfs))])

    f_all = pd.concat([d[args.coupling_col] for d in dfs])
    f_all = f_all[f_all > 0]
    log_f_grid = np.linspace(np.log10(f_all.min()), np.log10(f_all.max()), N_F)
    inv_f = 10 ** -log_f_grid

    # --- N_events (zero coupling) vs boson mass
    fig, ax = plt.subplots(figsize=(9, 6.5), facecolor=SURFACE)
    style(ax)
    m_min, m_max, N_pos = np.inf, 0.0, []
    for d, lab, c in zip(dfs, labels, colors):
        u = d.groupby(args.mass_col)[args.uncut_col].first().sort_index()
        ax.plot(u.index, u.values, color=c, lw=1.8, label=lab)
        m_min, m_max = min(m_min, u.index.min()), max(m_max, u.index.max())
        N_pos.extend(u.values[u.values > 0])
        print(f"{lab}: {len(u)} masses; max N_uncut {u.max():.3g}; "
              f"masses with N > {n_shade:g}: {int((u > n_shade).sum())}")
    ax.axhline(n_shade, color=INK, ls="--", lw=1.2, label=rf"$N_{{\rm events}} = {n_shade:g}$")
    ax.set_xlim(m_min, m_max)
    y_lo = min(1e-2, 0.3 * min(N_pos)) if N_pos else 1e-2
    y_hi = 30 * max(max(N_pos) if N_pos else 1, n_shade)
    ax.set_ylim(max(y_lo, 1e-6), y_hi)
    ax.set_ylabel(r"$N_{\rm events}$ (no self-interactions)", color=INK)
    mass_axes(ax)
    ax.legend(frameon=False, labelcolor=INK, loc="upper left", fontsize=11, ncol=2 if len(dfs) > 5 else 1)
    ax.set_title(title + r"$N_{\rm events}$ at zero coupling", color=INK, pad=14)
    fig.tight_layout()
    path = out + "_N_vs_mass.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved -> '{path}'")

    # --- N_events (cut) = n_shade contour in (mass, 1/f)
    fig, ax = plt.subplots(figsize=(9, 6.5), facecolor=SURFACE)
    style(ax)
    handles, inv_f_top, m_lo, m_hi = [], [], [], []
    for d, lab, c in zip(dfs, labels, colors):
        groups = sorted(d.groupby(args.mass_col), key=lambda g: g[0])
        m = np.array([g[0] for g in groups])
        N = np.column_stack([N_on_grid(g[args.coupling_col].to_numpy(), g[args.cut_col].to_numpy(),
                                       g[args.uncut_col].iloc[0], log_f_grid, n_shade)
                             for _, g in groups])
        above = N > n_shade
        if above.any() and len(m) > 1:
            ax.contour(m, inv_f, N, levels=[n_shade], colors=[c], linewidths=2)
            inv_f_top.append(inv_f[above.any(axis=1)].max())
            m_lo.append(m[above.any(axis=0)].min())
            m_hi.append(m[above.any(axis=0)].max())
            handles.append(Line2D([], [], color=c, lw=2, label=lab))
        else:
            handles.append(Line2D([], [], color=c, lw=2, ls=":",
                                  label=lab + rf": $N \leq {n_shade:g}$ everywhere"))
    if inv_f_top:
        ax.set_ylim(inv_f.min(), 8 * max(inv_f_top))
        ax.set_xlim(min(m_lo) / 1.15, max(m_hi) * 1.15)
    else:
        ax.set_ylim(inv_f.min(), inv_f.max())
        ax.set_xlim(m_min, m_max)
    ax.set_ylabel("$1/f$ [GeV$^{-1}$]", color=INK)
    mass_axes(ax)
    ax.legend(handles=handles, frameon=False, labelcolor=INK, loc="upper left", fontsize=11,
              ncol=2 if len(dfs) > 5 else 1)
    ax.set_title(title + rf"$N_{{\rm events}} > {n_shade:g}$", color=INK, pad=14)
    fig.tight_layout()
    path = out + "_N_exclusion.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved -> '{path}'")


if __name__ == "__main__":
    main()
