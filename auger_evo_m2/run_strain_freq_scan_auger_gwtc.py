"""
Cluster job: 2D strain-frequency distribution dn/(dlog h dnu) of a vector boson in the m = 2 (2122) level in its
Auger-balanced phase with 3233 (strain_freq_distribution_auger), with the 2122 cloud grown from the BH after 1011
saturation (SuperRadCloudPopM1First), for the Default BBH population of GWTC-5.0: the LVK central-value mass
distribution, tabulated on [3, 100] Msun, and spin distribution on [0, 1], independent of each other
(DiskBHPopulation(bh_type="Default BBH, GWTC-5.0")).

This is the GWTC-5.0 version of run_strain_freq_scan_auger.py (the reference population), which it copies except for
the population, the mass grid [4e-14, 3e-12] eV and the output subdirectory. It computes the GWTC-5.0 distribution
directly instead of rescaling the reference one (rescale_Nev.py): the reference has no BHs above 20 Msun, so the
rescaling vanishes below ~2.4e-13 eV, where only heavier BHs grow the 2122 cloud.

The full scan covers N_MASS boson masses mu_eV, logarithmically spaced over [MU_MIN, MU_MAX] eV. One job runs a
contiguous slice of this grid, given by the two positional indices START and END (END exclusive, as a Python slice):
splitting the scan into many such jobs (a SLURM job array, see run_strain_freq_scan_auger_gwtc.slurm) covers the full grid.

Every mass in the slice is computed one at a time, in this single process (no multiprocessing: one job, one CPU).
Each result is saved as its own .npz under <outdir>/vector_m2_auger_gwtc5/, with the keys of save_distribution
(strain_freq_distribution.py, readable with load_distribution) plus a few Auger-specific ones (setup, n_valid,
n_balanced). A mass already saved there is skipped, so a job that is killed before finishing (e.g. by the time limit)
can simply be resubmitted. A mass that fails is reported with its traceback and not saved (so a resubmission retries
it); the job goes on with the next mass and exits nonzero at the end if any mass failed.

This folder (auger_evo_m2/) is self-contained (sync_from_dev.sh vendors the dev/ modules and data/ files), so copying
it alone to the cluster is enough; see README.md.

Usage
-----
    python run_strain_freq_scan_auger_gwtc.py 0 10 --outdir scan_output_2d
    python run_strain_freq_scan_auger_gwtc.py --status --outdir scan_output_2d      # how many masses are done, which are missing
"""

# %% Setup
import sys
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = next((p for p in (Path.cwd(), Path.cwd() / "auger_evo_m2", Path.cwd() / "dev" / "auger_evo_m2")
                  if (p / "strain_distribution_auger.py").exists()), Path.cwd())
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import argparse
import time
import traceback

import numpy as np

MU_MIN, MU_MAX, N_MASS = 4e-14, 3e-12, 2000     # full boson-mass grid [eV]: f = mu / (pi hbar) spans ~[19, 1451] Hz
SPIN, LEVEL = 1, 2                              # vector boson, 2122 level
BH_TYPE = "Default BBH, GWTC-5.0"               # LVK central values: tabulated mass pdf on [3, 100] Msun, spin pdf on [0, 1]
N_M_EDGES, N_CHI_EDGES = 41, 37                 # (M, chi) grid, as the reference scan (81 M edges changed N by <0.1% at 1.5e-13 eV)
H = np.logspace(-26, -22, 40)                   # strains
FDOT_MAX = 1e-12                                # maximum spin-up rate of the search [Hz/s], at all masses (as in cluster/)
SUBDIR = "vector_m2_auger_gwtc5"                # output subdirectory of --outdir

# the data tables the modules load; checked before starting, so that a broken copy fails loudly instead of silently
REQUIRED_DATA = ("disk_spatial_integral_collapsed.npz", "growth_time_m3_vector.npz",
                 "LVK_BH_population/gwtc5_default_bbh_mass_spin.npz")


def mass_grid():
    """The full, fixed grid of N_MASS boson masses [eV] that a cluster run covers, split across jobs by index."""
    return np.geomspace(MU_MIN, MU_MAX, N_MASS)


def mass_tag(idx, mu_eV):
    """Output file stem for mass index idx (into mass_grid()) and value mu_eV, unique and sorted by idx."""
    return f"idx{idx:04d}_mu{mu_eV:.6e}eV"


def check_data():
    missing = [f for f in REQUIRED_DATA if not (_HERE / "data" / f).exists()]
    if missing:
        raise FileNotFoundError(f"missing data files in '{_HERE / 'data'}': {missing}; run sync_from_dev.sh in the repo "
                                f"and copy the whole auger_evo_m2/ folder")


def save_result(path, dn_dlogh_dnu, freq, pop, mu, M_edges, chi_edges, fdot_max, n_valid, n_balanced):
    """The keys of strain_freq_distribution.save_distribution, plus the Auger setup and cloud counts."""
    tmp = path.with_suffix(".tmp.npz")             # write then rename: a job killed mid-write leaves no partial .npz
    np.savez(tmp, dn_dlogh_dnu=dn_dlogh_dnu, freq=freq, h=H, mu_eV=mu, spin=SPIN, m=LEVEL, M_edges=M_edges,
             chi_edges=chi_edges, fgw_dot_max=fdot_max, setup="auger_m2_after_m1", n_valid=n_valid, n_balanced=n_balanced,
             **{f"pop_{k}": v for k, v in pop.parameters.items()})
    tmp.replace(path)


def run_scan(start, end, outdir):
    """Compute and save the distributions for mass_grid()[start:end] (END exclusive) in outdir/SUBDIR, one mass at a
    time. Returns the number of masses that failed."""
    from bh_population import DiskBHPopulation
    from strain_distribution_auger import SuperRadCloudPopM1First, compute_auger_m2, strain_freq_distribution_auger

    check_data()
    out = outdir / SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    pending = [(idx, mu) for idx, mu in zip(range(start, end), mass_grid()[start:end])
               if not (out / (mass_tag(idx, mu) + ".npz")).exists()]
    print(f"indices [{start}, {end}): {len(pending)}/{end - start} masses to do -> '{out}'", flush=True)
    if not pending:
        return 0

    pop = DiskBHPopulation(bh_type=BH_TYPE)
    M_edges = np.geomspace(pop.m_min, pop.m_max, N_M_EDGES)
    chi_edges = np.linspace(pop.chi_min, pop.chi_max, N_CHI_EDGES)

    n_fail = 0
    t_start = time.time()
    for idx, mu in pending:
        t0 = time.time()
        try:
            clouds = SuperRadCloudPopM1First(mu, M_edges, chi_edges).populate()
            aug = compute_auger_m2(clouds)
            dn_dlogh_dnu, freq = strain_freq_distribution_auger(pop, clouds, H, aug=aug, fgw_dot_max=FDOT_MAX)
            n_valid, n_balanced = int(clouds.valid.sum()), int(aug["valid"].sum())
            save_result(out / (mass_tag(idx, mu) + ".npz"), dn_dlogh_dnu, freq, pop, mu, M_edges, chi_edges, FDOT_MAX,
                        n_valid, n_balanced)
            print(f"  {mass_tag(idx, mu)}: {n_balanced}/{n_valid} balanced/valid clouds, "
                  f"max dn/(dlog h dnu) {np.max(dn_dlogh_dnu):.3e} /Hz, {time.time() - t0:.0f} s", flush=True)
        except Exception:
            n_fail += 1
            print(f"  {mass_tag(idx, mu)}: FAILED after {time.time() - t0:.0f} s\n{traceback.format_exc()}", flush=True)
    print(f"indices [{start}, {end}): {len(pending) - n_fail} done, {n_fail} failed, in {(time.time() - t_start) / 60:.1f} min",
          flush=True)
    return n_fail


def status(outdir):
    """Print how many masses of the full grid are saved in outdir/SUBDIR, and the missing indices."""
    out = outdir / SUBDIR
    missing = [idx for idx, mu in enumerate(mass_grid()) if not (out / (mass_tag(idx, mu) + ".npz")).exists()]
    print(f"'{out}': {N_MASS - len(missing)}/{N_MASS} masses done")
    if missing:
        runs, s = [], missing[0]                     # missing indices as compact [a, b] runs
        for prev, cur in zip(missing, missing[1:] + [None]):
            if cur != prev + 1:
                runs.append(f"{s}" if s == prev else f"{s}-{prev}")
                s = cur
        print("missing indices: " + ", ".join(runs))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", type=int, nargs="?", help=f"first index (into the {N_MASS}-mass grid) to run")
    p.add_argument("end", type=int, nargs="?", help="index after the last one to run (Python slice convention)")
    p.add_argument("--outdir", type=Path, default=_HERE / "scan_output_2d",
                   help=f"output directory; results go to its {SUBDIR}/ subdirectory (default: ./scan_output_2d)")
    p.add_argument("--status", action="store_true", help="only report which masses are done")
    args = p.parse_args()
    if args.status:
        status(args.outdir)
        return
    if args.start is None or args.end is None or not (0 <= args.start < args.end <= N_MASS):
        p.error(f"need 0 <= start < end <= {N_MASS}, got start={args.start}, end={args.end}")
    sys.exit(1 if run_scan(args.start, args.end, args.outdir) else 0)


if __name__ == "__main__":
    main()
