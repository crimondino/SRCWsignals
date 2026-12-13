"""
N_events(boson mass, self-interaction f) CSVs from any number of 2d dn/(d log h0 d nu)
distributions, counted against any number of strain upper-limit tables.

General version of hpc_data/spin0/01_spin_bins/finite_coupling/N_vs_f_mass_estimated.py
(same counting as test_spin0_self-interactions/pipeline_scripts/make_N_vs_f_mass.py).

Inputs
------
DIST_DIR (positional, one or more)
    A folder of per-mass 2d distributions: every .npz file anywhere below it is used,
    whatever its name (--pattern narrows this). Each npz needs freq, h0, f_GeV, m_eV,
    dndlogh_dnu (n_f, N_FREQ, N_H0) and dndlogh_dnu_uncut (N_FREQ, N_H0); npz files
    without them are skipped and listed. spin, f_gw_delta, fdot_max_1d and fdot_max
    are copied to the CSV if present (NaN otherwise). Files are grouped by their
    azimuthal number (the "azi" key; files without it count as m=1), and one CSV is
    written per DIST_DIR and m: N_vs_f_mass.csv for m=1, N_vs_f_mass_m2.csv for m=2,
    etc. (the make_N_vs_f_mass.py convention). Two files with the same mass and m
    stop that group, since their rows would be mixed.

--ul FILE COL WIDTH [FMIN FMAX]   (repeat once per table)
    A strain upper-limit table: whitespace-separated, first column the bin's lower
    frequency edge [Hz], '%' / '#' comments (as dn_dhdf_binned.load_h0_min_table).
    COL is the 1-indexed data column after the frequency to use as h0_min. WIDTH is
    the bin width [Hz] (a number, "auto", or "lo:threshold:hi", as
    dn_dhdf_binned.resolve_bin_widths). Optional FMIN FMAX keep only rows whose bin
    start is in [FMIN, FMAX) ("none" for an open side, e.g. 800 none).

Combining tables: every bin edge of every table splits the frequency axis into
sub-intervals; each sub-interval gets the LOWEST h0_min among the table bins covering
it. Sub-intervals no table covers are gaps (no sensitivity, contribute nothing), as
in the single-table counting.

Counting, per mass and f: dN/dnu(nu) = int_{h0_min(nu)}^{h0_max} dndlogh_dnu d log h0,
summed (trapezoid) over the covered frequency bins.

Output CSV columns (same as make_N_vs_f_mass.py):
    m_eV, spin, f_gw_Hz, f_GeV, N_events, N_uncut, fdot_max_1d, fdot_max_2d
N_uncut is the count of dndlogh_dnu_uncut; fdot_max_2d is the median of fdot_max.

Usage
-----
    # EAH below 800 Hz; strongest of EAH high-frequency and FH at and above 800 Hz:
    python dev/N_vs_f_mass_from_2d.py \\
        hpc_data/spin0/01_spin_bins/2d_spin0_chi05-06 hpc_data/spin0/01_spin_bins/2d_spin0_chi09-10 \\
        --ul data/ULTable_EAH_O3AS1_subBins_noDistSubBins.txt 5 0.05 none 800 \\
        --ul data/ULTable_EAH_O3ASHi_subBins_noDistSubBins.txt 5 0.05 800 none \\
        --ul data/hf_2201.00697_fig15_FH.txt 1 1.0 800 none \\
        --out-dir some/folder

    # lowest limit of the three tables everywhere they overlap:
    python dev/N_vs_f_mass_from_2d.py DIST_DIR \\
        --ul data/ULTable_EAH_O3AS1_subBins_noDistSubBins.txt 5 0.05 \\
        --ul data/ULTable_EAH_O3ASHi_subBins_noDistSubBins.txt 5 0.05 \\
        --ul data/hf_2201.00697_fig15_FH.txt 1 1.0
"""

import argparse
import csv
import glob
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO_ROOT)
import dn_dhdf_binned as dhb

DEFAULT_PATTERN = os.path.join("**", "*.npz")
REQUIRED_KEYS = ("freq", "h0", "f_GeV", "m_eV", "dndlogh_dnu", "dndlogh_dnu_uncut")
EDGE_DECIMALS = 6          # bin edges closer than 1e-6 Hz are the same edge
COLUMNS = ["m_eV", "spin", "f_gw_Hz", "f_GeV", "N_events", "N_uncut", "fdot_max_1d", "fdot_max_2d"]


def parse_ul(tokens):
    """--ul tokens -> (path, col, width_arg, fmin, fmax)."""
    if len(tokens) not in (3, 5):
        raise SystemExit(f"--ul takes FILE COL WIDTH [FMIN FMAX], got {tokens}")
    path, col, width = tokens[0], int(tokens[1]), tokens[2]
    bound = lambda t, open_val: open_val if t.lower() in ("none", "inf", "-inf") else float(t)
    fmin, fmax = (bound(tokens[3], -np.inf), bound(tokens[4], np.inf)) if len(tokens) == 5 else (-np.inf, np.inf)
    if not os.path.exists(path):
        raise SystemExit(f"UL table '{path}' not found")
    return path, col, width, fmin, fmax


def load_ul(path, col, width, fmin, fmax):
    """(bin starts, h0_min, widths) of one table, restricted to starts in [fmin, fmax)."""
    freq, h0 = dhb.load_h0_min_table(path, col=col)
    widths = dhb.resolve_bin_widths(freq, width)
    keep = (freq >= fmin) & (freq < fmax)
    return freq[keep], h0[keep], widths[keep]


def combine_ul(tables):
    """One (starts, h0_min, widths) table: lowest h0_min of all tables on every sub-interval."""
    edges = np.unique(np.round(np.concatenate([np.concatenate((s, s + w)) for s, _, w in tables]),
                           EDGE_DECIMALS))
    mids = 0.5 * (edges[:-1] + edges[1:])
    h0 = np.full(len(mids), np.inf)
    for s, h, w in tables:
        h_t = dhb.lookup_h0_min(mids, s, h, w)
        h0 = np.where(np.isfinite(h_t), np.minimum(h0, h_t), h0)
    covered = np.isfinite(h0)
    return edges[:-1][covered], h0[covered], np.diff(edges)[covered]


def count_events(freq, h0, dist, h0_min, starts, widths, n_pad):
    """make_N_vs_f_mass.count_events: N for one (N_FREQ, N_H0) distribution."""
    dNdnu = dhb.integrate_over_h0_variable(freq, h0, dist, h0_min, h0.max())
    idx = dhb.select_bins(starts, freq[0], freq[-1], n_pad, widths)
    return float(sum(dhb.integrate_curve(freq, dNdnu, starts[j], starts[j] + widths[j]) for j in idx))


_TABLE = None
_N_PAD = None


def _init(table, n_pad):
    global _TABLE, _N_PAD
    _TABLE, _N_PAD = table, n_pad


def rows_for(path):
    """CSV rows of one mass."""
    d = np.load(path)
    get = lambda k: float(d[k]) if k in d.files else float("nan")
    freq, h0 = d["freq"], d["h0"]
    starts, h0_tab, widths = _TABLE
    h0_min = dhb.lookup_h0_min(freq, starts, h0_tab, widths)
    count = lambda dist: count_events(freq, h0, dist, h0_min, starts, widths, _N_PAD)
    N_uncut = count(d["dndlogh_dnu_uncut"])
    fdot_2d = float(np.median(d["fdot_max"])) if "fdot_max" in d.files else float("nan")
    spin = int(d["spin"]) if "spin" in d.files else -1
    return [(float(d["m_eV"]), spin, get("f_gw_delta"), float(f), count(dist), N_uncut,
             get("fdot_max_1d"), fdot_2d) for f, dist in zip(d["f_GeV"], d["dndlogh_dnu"])]


def scan_files(dist_dir, pattern):
    """({azi: [(m_eV, path), ...]}, skipped paths) for the npz files below dist_dir."""
    groups, skipped = {}, []
    for path in sorted(glob.glob(os.path.join(dist_dir, pattern), recursive=True)):
        try:
            with np.load(path) as d:
                if not all(k in d.files for k in REQUIRED_KEYS):
                    skipped.append(path)
                    continue
                azi = int(d["azi"]) if "azi" in d.files else 1
                groups.setdefault(azi, []).append((float(d["m_eV"]), path))
        except (OSError, ValueError):
            skipped.append(path)
    return groups, skipped


def output_path(dist_dir, i, azi, args):
    """m=1: <base>.csv, other m: <base>_m<azi>.csv."""
    if args.outputs:
        base = os.path.splitext(args.outputs[i])[0]
    elif args.out_dir:
        base = os.path.join(args.out_dir, f"{os.path.basename(os.path.normpath(dist_dir))}_N_vs_f_mass")
    else:
        base = os.path.join(dist_dir, "N_vs_f_mass")
    return base + ("" if azi == 1 else f"_m{azi}") + ".csv"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dist_dirs", nargs="+", metavar="DIST_DIR", help="folders of per-mass 2d distributions")
    p.add_argument("--ul", nargs="+", action="append", required=True, metavar="ARG",
                   help="FILE COL WIDTH [FMIN FMAX]; repeat for each strain upper-limit table")
    p.add_argument("--pattern", default=DEFAULT_PATTERN,
                   help=f"glob of the npz files inside each DIST_DIR, ** = any depth (default: {DEFAULT_PATTERN})")
    p.add_argument("--out-dir", default=None,
                   help="write <out-dir>/<DIST_DIR name>_N_vs_f_mass[_m<azi>].csv "
                        "(default: DIST_DIR/N_vs_f_mass[_m<azi>].csv)")
    p.add_argument("--outputs", nargs="+", default=None,
                   help="explicit output CSV per DIST_DIR, used for m=1; other m get _m<azi> "
                        "before .csv (overrides --out-dir)")
    p.add_argument("--n-pad", type=int, default=2, help="extra bins either side of the overlap (default 2)")
    p.add_argument("--overwrite", action="store_true", help="recount even if the output CSV exists")
    p.add_argument("--workers", type=int, default=None, help="parallel workers (default: all CPUs)")
    args = p.parse_args()
    if args.outputs and len(args.outputs) != len(args.dist_dirs):
        p.error(f"{len(args.dist_dirs)} DIST_DIRs but {len(args.outputs)} --outputs")

    tables = []
    for tokens in args.ul:
        path, col, width, fmin, fmax = parse_ul(tokens)
        t = load_ul(path, col, width, fmin, fmax)
        print(f"UL '{path}' col {col}, width {width}, starts in [{fmin:g}, {fmax:g}): "
              f"{len(t[0])} bins, {t[0].min():g}-{(t[0] + t[2]).max():g} Hz")
        tables.append(t)
    table = combine_ul(tables)
    print(f"Combined: {len(table[0])} bins, {table[0].min():g}-{(table[0] + table[2]).max():g} Hz")

    with mp.Pool(args.workers, initializer=_init, initargs=(table, args.n_pad)) as pool:
        for i, dist_dir in enumerate(args.dist_dirs):
            groups, skipped = scan_files(dist_dir, args.pattern)
            if skipped:
                print(f"{dist_dir}: skipping {len(skipped)} npz without the 2d keys, e.g. '{skipped[0]}'")
            if not groups:
                print(f"{dist_dir}: no usable npz files matching '{args.pattern}', skipping")
                continue
            for azi in sorted(groups):
                out = output_path(dist_dir, i, azi, args)
                if os.path.exists(out) and not args.overwrite:
                    print(f"{dist_dir} m={azi}: '{out}' exists, skipping (use --overwrite)")
                    continue
                masses = [m for m, _ in groups[azi]]
                dup = sorted({m for m in masses if masses.count(m) > 1})
                if dup:
                    same = [p for m, p in groups[azi] if m == dup[0]]
                    print(f"{dist_dir} m={azi}: {len(dup)} masses have more than one file, e.g. {same}; "
                          f"skipping (remove the extra files or narrow --pattern)")
                    continue
                files = [p for _, p in groups[azi]]
                print(f"{dist_dir} m={azi}: counting {len(files)} masses", flush=True)
                rows = sorted((r for mass in pool.map(rows_for, files, chunksize=8) for r in mass),
                              key=lambda r: (r[0], r[3]))
                os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
                tmp = out + ".partial"
                with open(tmp, "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(COLUMNS)
                    w.writerows(rows)
                os.replace(tmp, out)
                print(f"  Saved -> '{out}'  ({len(rows)} rows, max N {max(r[4] for r in rows):.3g})")


if __name__ == "__main__":
    main()
