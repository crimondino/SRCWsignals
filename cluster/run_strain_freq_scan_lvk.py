"""
Cluster job: 2D strain-frequency distribution dn/(dlog h dnu) of a vector (dark photon) boson, for the superradiant
level m = 1, at zero kinetic-mixing coupling, with the LVK BH population (the GWTC-5.0 default BBH distribution of
masses and spins).

Same as run_strain_freq_scan.py (the reference population): same boson masses, strains, numbers of (M, chi) cells and
maximum spin-up rate, and same file names, but 201 frequencies per mass instead of 50: the signals of this population
spread over a wider frequency range, which 50 points do not resolve (up to ~25% of the events missed). One job runs the slice [START, END) of the mass grid (END exclusive) in a
single process and saves one .npz per mass (save_distribution) in <outdir>/vector_m1_lvk/; a mass already saved there is
skipped, so a killed job can simply be resubmitted.

Usage
-----
    python run_strain_freq_scan_lvk.py 0 50 --outdir scan_output_2d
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
import os
import time

import numpy as np

import strain_freq_distribution as sfd
from bh_population import DiskBHPopulation
from run_strain_freq_scan import FDOT_MAX, H, N_CHI_EDGES, N_M_EDGES, N_MASS, SPIN, mass_grid, mass_tag
from strain_freq_distribution import save_distribution, strain_freq_distribution
from superrad_cloud_pop import SuperRadCloudPop

BH_TYPE = "Default BBH, GWTC-5.0"
LEVEL = 1
sfd.N_FREQ = 201     # number of frequencies of the grid (the module's default is 50)


def run_scan(start, end, outdir):
    """Compute and save the distributions of mass_grid()[start:end] (END exclusive) in outdir/vector_m<LEVEL>_lvk/."""
    level_dir = outdir / f"vector_m{LEVEL}_lvk"
    level_dir.mkdir(parents=True, exist_ok=True)

    pop = DiskBHPopulation(bh_type=BH_TYPE)
    M_edges = np.geomspace(pop.m_min, pop.m_max, N_M_EDGES)
    chi_edges = np.linspace(pop.chi_min, pop.chi_max, N_CHI_EDGES)
    mu_grid = mass_grid()

    t0 = time.time()
    for idx in range(start, end):
        mu = mu_grid[idx]
        path = level_dir / (mass_tag(idx, mu) + ".npz")
        if path.exists():
            continue
        clouds = SuperRadCloudPop(LEVEL, mu, SPIN, M_edges, chi_edges).populate()
        dn_dlogh_dnu, freq = strain_freq_distribution(pop, clouds, H, fgw_dot_max=FDOT_MAX)
        tmp = level_dir / (mass_tag(idx, mu) + ".tmp.npz")   # renamed once complete: a killed job leaves no partial file
        save_distribution(tmp, dn_dlogh_dnu, freq, pop, LEVEL, SPIN, mu, M_edges, chi_edges, H, FDOT_MAX)
        os.replace(tmp, path)
        print(f"idx {idx} done ({(time.time() - t0) / 60.0:.1f} min since the start)", flush=True)
    print(f"indices [{start}, {end}) done -> '{level_dir}'")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", type=int, help=f"first index (into the {N_MASS}-mass grid) to run")
    p.add_argument("end", type=int, help="index after the last one to run (Python slice convention)")
    p.add_argument("--outdir", type=Path, default=_HERE / "scan_output_2d",
                   help="output directory (default: ./scan_output_2d)")
    args = p.parse_args()
    if not (0 <= args.start < args.end <= N_MASS):
        p.error(f"need 0 <= start < end <= {N_MASS}, got start={args.start}, end={args.end}")

    run_scan(args.start, args.end, args.outdir)


if __name__ == "__main__":
    main()
