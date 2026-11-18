"""
Cluster job: 2D strain-frequency distribution dn/(dlog h dnu) of a vector (dark photon) boson, for both superradiant
levels m = 1 and m = 2, at zero kinetic-mixing coupling, with the reference BH population.

The full scan covers N_MASS boson masses mu_eV, evenly spaced over [MU_MIN, MU_MAX] eV (chosen so that the bare GW
frequency mu / (pi hbar) spans the [10, 2048] Hz band of the CW searches). One job runs a contiguous slice of this
grid, given by the two positional indices START and END (END exclusive, as a Python slice): splitting the scan into
many such jobs is how the full grid gets covered on a cluster.

Every mass in the slice and each level is computed one at a time, in this single process (no multiprocessing: each
job is meant to use exactly one CPU, matching one HTCondor/SLURM slot). Each (level, mass) result is saved as its
own .npz (save_distribution) under <outdir>/vector_m<level>/; a mass already saved there is skipped, so a job that
is killed before finishing (e.g. by the cluster's time limit) can simply be resubmitted.

This folder (cluster/) is self-contained: sync_from_dev.sh vendors the dev/ modules and data/ files this script
needs, so copying cluster/ alone to a cluster (no other part of the repo) is enough to run it there; see README.md.

Usage
-----
    python run_strain_freq_scan.py 0 50 --outdir scan_output_2d
    python run_strain_freq_scan.py 50 100 --outdir scan_output_2d
"""

# %% Setup
import sys
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = Path.cwd() / "dev" / "cluster" if (Path.cwd() / "dev" / "cluster").is_dir() else Path.cwd()
_DEV = _HERE.parent
if str(_DEV) not in sys.path:
    sys.path.insert(0, str(_DEV))          # fallback: dev/ itself, when running from inside the repo unsynced
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))         # takes priority: the modules vendored here by sync_from_dev.sh, if present

import argparse
import time

import numpy as np

from bh_population import DiskBHPopulation
from strain_freq_distribution import save_distribution, strain_freq_distribution
from superrad_cloud_pop import SuperRadCloudPop

MU_MIN, MU_MAX, N_MASS = 1e-14, 5e-12, 2500     # full boson-mass grid [eV]: f = mu / (pi hbar) spans ~[4.8, 2418] Hz
SPIN = 1                                        # vector boson
LEVELS = (1, 2)
N_M_EDGES, N_CHI_EDGES = 41, 37                 # (M, chi) grid
H = np.logspace(-26, -22, 40)                   # strains
FDOT_MAX = 1e-12                                # maximum spin-up rate of the search [Hz/s]


def mass_grid():
    """The full, fixed grid of N_MASS boson masses [eV] that a cluster run covers, split across jobs by index."""
    return np.linspace(MU_MIN, MU_MAX, N_MASS)


def mass_tag(idx, mu_eV):
    """Output file stem for mass index idx (into mass_grid()) and value mu_eV, unique and sorted by idx."""
    return f"idx{idx:04d}_mu{mu_eV:.6e}eV"


def run_scan(start, end, outdir):
    """Compute and save the m = 1 and m = 2 distributions of mass_grid()[start:end] (END exclusive) in outdir,
    one mass at a time in this process (no multiprocessing: one job, one CPU)."""
    mu_values = mass_grid()[start:end]
    idx_values = np.arange(start, end)
    if len(mu_values) == 0:
        print(f"indices [{start}, {end}): nothing to do")
        return

    pop = DiskBHPopulation()
    M_edges = np.geomspace(pop.m_min, pop.m_max, N_M_EDGES)
    chi_edges = np.linspace(pop.chi_min, pop.chi_max, N_CHI_EDGES)

    for m_level in LEVELS:
        level_dir = outdir / f"vector_m{m_level}"
        pending = [(idx, mu) for idx, mu in zip(idx_values, mu_values)
                   if not (level_dir / (mass_tag(idx, mu) + ".npz")).exists()]
        if not pending:
            print(f"m = {m_level}: all {len(mu_values)} masses already done, skipping")
            continue

        print(f"m = {m_level}: {len(pending)}/{len(mu_values)} masses to do (indices [{start}, {end}))", flush=True)
        t0 = time.time()
        for idx, mu in pending:
            clouds = SuperRadCloudPop(m_level, mu, SPIN, M_edges, chi_edges).populate()
            dn_dlogh_dnu, freq = strain_freq_distribution(pop, clouds, H, fgw_dot_max=FDOT_MAX)
            path = level_dir / (mass_tag(idx, mu) + ".npz")
            save_distribution(path, dn_dlogh_dnu, freq, pop, m_level, SPIN, mu, M_edges, chi_edges, H, FDOT_MAX)
        print(f"m = {m_level}: done in {(time.time() - t0) / 60.0:.1f} min -> '{level_dir}'", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", type=int, help=f"first index (into the {N_MASS}-mass grid) to run")
    p.add_argument("end", type=int, help="index after the last one to run (Python slice convention)")
    p.add_argument("--outdir", type=Path, default=_HERE / "scan_output_2d",
                    help="directory with the existing vector_m1/ and vector_m2/ subdirectories (default: ./scan_output_2d)")
    args = p.parse_args()
    if not (0 <= args.start < args.end <= N_MASS):
        p.error(f"need 0 <= start < end <= {N_MASS}, got start={args.start}, end={args.end}")

    run_scan(args.start, args.end, args.outdir)


if __name__ == "__main__":
    main()
