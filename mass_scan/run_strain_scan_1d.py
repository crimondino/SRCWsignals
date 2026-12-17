"""
Mass scan: 1D strain distribution dn/dlog h of a vector (dark photon) boson, for the superradiant level m = 1, at zero
kinetic-mixing coupling, for several BH populations (BH_TYPES).

The full scan covers the same N_MASS logarithmically spaced boson masses as run_strain_freq_scan.py. One job runs the
masses with indices START <= idx < END. For each mass all the populations are computed and saved together in one .npz
in <outdir>/; a mass already saved there is skipped, so a killed job can simply be resubmitted.

Content of each .npz (n_pop = len(BH_TYPES), n_h = len(H)):
    bh_types              (n_pop,) names of the populations, the order of the first axis below
    h                     (n_h,) strains
    dn_dlogh              (n_pop, n_h)
    N_events              (n_pop, n_h - 1) number of signals above h[:-1], up to h[-1]
    mu_eV, nu0, spin, m   boson mass [eV], bare GW frequency [Hz], boson spin, level
    fgw_dot_max           maximum spin-up rate [Hz/s]
    m_range, chi_range    (n_pop, 2) BH mass [Msun] and spin ranges of the populations
    n_M_edges, n_chi_edges, n_total, age_min, age_max, r_d_kpc

Usage
-----
    python run_strain_scan_1d.py 0 100 --outdir scan_output_1d/vector_m1_pop/spin_low
"""

# %% Setup
import sys
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = Path.cwd() / "mass_scan" if (Path.cwd() / "mass_scan").is_dir() else Path.cwd()
_REPO = _HERE.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))         # the modules of the repository
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))         # the other scripts of this folder

import argparse
import os
import time

import numpy as np

from bh_population import DiskBHPopulation
from strain_distribution import strain_distribution
from superrad_cloud_pop import SuperRadCloudPop

MU_MIN, MU_MAX, N_MASS = 1e-14, 5e-12, 2500     # full boson-mass grid [eV], as in run_strain_freq_scan.py
SPIN = 1                                        # vector boson
LEVEL = 1
BH_TYPES = ("spin002", "spin003", "spin005")               # use a new --outdir when changing them: saved masses are skipped
N_M_EDGES, N_CHI_EDGES = 41, 37                 # (M, chi) grid, covering the ranges of each population
H = np.logspace(-26, -22, 40)                   # strains
FDOT_MAX = 1e-12                                # maximum spin-up rate of the search [Hz/s]


def mass_grid():
    """The full, fixed grid of N_MASS boson masses [eV] that a cluster run covers, split across jobs by index."""
    return np.geomspace(MU_MIN, MU_MAX, N_MASS)


def mass_tag(idx, mu_eV):
    """Output file stem for mass index idx (into mass_grid()) and value mu_eV, unique and sorted by idx."""
    return f"idx{idx:04d}_mu{mu_eV:.6e}eV"


def compute_mass(pops, mu_eV):
    """The arrays saved for the boson mass mu_eV: the distributions of all the populations in pops."""
    dn_dlogh, n_events = [], []
    for pop in pops:
        M_edges = np.geomspace(pop.m_min, pop.m_max, N_M_EDGES)
        chi_edges = np.linspace(pop.chi_min, pop.chi_max, N_CHI_EDGES)
        clouds = SuperRadCloudPop(LEVEL, mu_eV, SPIN, M_edges, chi_edges).populate()
        dn, n, nu0 = strain_distribution(pop, clouds, H, fgw_dot_max=FDOT_MAX, cumulative="both")
        dn_dlogh.append(dn)
        n_events.append(n)

    # ages and disk scale length are the same for all the populations; n_total is one number, or one per population when they differ
    n_total = np.array([p.n_total for p in pops])
    n_total = n_total[0] if np.all(n_total == n_total[0]) else n_total
    return dict(bh_types=np.array(BH_TYPES), h=H, dn_dlogh=np.array(dn_dlogh), N_events=np.array(n_events),
                mu_eV=mu_eV, nu0=nu0, spin=SPIN, m=LEVEL, fgw_dot_max=FDOT_MAX,
                m_range=np.array([(p.m_min, p.m_max) for p in pops]),
                chi_range=np.array([(p.chi_min, p.chi_max) for p in pops]),
                n_M_edges=N_M_EDGES, n_chi_edges=N_CHI_EDGES,
                n_total=n_total, age_min=pops[0].age_min, age_max=pops[0].age_max, r_d_kpc=pops[0].r_d_kpc)


def run_scan(start, end, outdir):
    """Compute and save the distributions of mass_grid()[start:end] (END exclusive) in outdir."""
    level_dir = outdir
    level_dir.mkdir(parents=True, exist_ok=True)
    pops = [DiskBHPopulation(bh_type=name) for name in BH_TYPES]
    mu_grid = mass_grid()

    t0 = time.time()
    for idx in range(start, end):
        path = level_dir / (mass_tag(idx, mu_grid[idx]) + ".npz")
        if path.exists():
            continue
        data = compute_mass(pops, mu_grid[idx])
        tmp = path.with_suffix(".tmp")          # renamed once complete, so that a killed job leaves no partial .npz
        with open(tmp, "wb") as f:
            np.savez(f, **data)
        os.replace(tmp, path)
        print(f"idx {idx} done ({(time.time() - t0) / 60.0:.1f} min since the start)", flush=True)
    print(f"indices [{start}, {end}) done -> '{level_dir}'")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", type=int, help=f"first index (into the {N_MASS}-mass grid) to run")
    p.add_argument("end", type=int, help="index after the last one to run (Python slice convention)")
    p.add_argument("--outdir", type=Path, default=_HERE / "scan_output_1d" / "vector_m1_pop" / "spin_low",
                    help="output directory (default: ./scan_output_1d/vector_m1_pop/spin_low)")
    args = p.parse_args()
    if not (0 <= args.start < args.end <= N_MASS):
        p.error(f"need 0 <= start < end <= {N_MASS}, got start={args.start}, end={args.end}")

    run_scan(args.start, args.end, args.outdir)


if __name__ == "__main__":
    main()
