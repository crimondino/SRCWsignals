"""
Cluster job: 1D strain distribution dn/dlog h of a vector boson in the m = 2 (2122) level in its Auger-balanced phase
with 3233, with the 2122 cloud grown from the BH after 1011 saturation (SuperRadCloudPopM1First), at finite
kinetic-mixing coupling eps, for several BH populations (BH_TYPES) and the couplings EPS
(strain_distribution_auger_kinetic_mixing).

The coupling enters only through the e+e- pair-production condition at saturation (pair_disrupted_m2): a 2122 cloud
whose photon-assisted Schwinger pair-production rate exceeds alpha mu is disrupted and gives no signals, with alpha
that of the BH after the 2122 cloud has grown; the other clouds are those of the zero-coupling scan, unchanged. There
is no time dependence.

It is the m = 2 counterpart of run_strain_scan_1d_kinetic_mixing.py (m = 1, the same populations), on the grid of
run_strain_freq_scan_auger.py (masses, strains, (M, chi) grid size, fdot_max and file names, imported from there so the
scans cannot drift apart). rescale_Nev.n_events_scan turns it into N_events with the 2d reference scan
(scan_output_2d/vector_m2_auger/) and the zero-coupling 1d reference scan (scan_output_1d/vector_m2_pop/reference/,
from run_strain_scan_1d_auger.py --pop reference), as for m = 1.

One job runs the contiguous slice START <= idx < END of the N_MASS-mass grid, one mass at a time on one CPU. For each
mass all the populations and couplings are computed and saved together in one .npz under <outdir>/vector_m2_kinetic_mixing/
(default outdir: scan_output_1d). A mass already saved is skipped, so a killed job can simply be
resubmitted; a mass that fails is reported with its traceback and not saved, the job goes on and exits nonzero at the end.

Content of each .npz (n_pop = len(BH_TYPES), n_eps = len(EPS), n_h = len(H)), the keys of
run_strain_scan_1d_kinetic_mixing.py, which rescale_Nev.load_1d reads, plus the Auger and pair-production counts:
    bh_types              (n_pop,) names of the populations, the order of the first axis below
    coupling              (n_eps,) kinetic-mixing couplings
    h                     (n_h,) strains
    dn_dlogh              (n_pop, n_eps, n_h)
    N_events              (n_pop, n_eps, n_h - 1) number of signals above h[:-1], up to h[-1]
    mu_eV, nu0, spin, m   boson mass [eV], bare GW frequency [Hz], boson spin, level
    fgw_dot_max           maximum spin-up rate [Hz/s]
    m_range, chi_range    (n_pop, 2) BH mass [Msun] and spin ranges of the populations
    n_M_edges, n_chi_edges, n_total, age_min, age_max, r_d_kpc
    setup                 "auger_m2_after_m1"
    n_valid, n_balanced   (n_pop,) numbers of 2122 clouds and of those with a balanced phase
    n_disrupted           (n_pop, n_eps) number of balanced clouds disrupted by pair production
    pair_alpha            "after_2122": the alpha of the pair-production condition

Usage
-----
    python run_strain_scan_1d_auger_kinetic_mixing.py 0 10
    python run_strain_scan_1d_auger_kinetic_mixing.py --status      # how many masses are done, which are missing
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
import time
import traceback

import numpy as np

# the grid and settings of the 2d scan, imported so that the scans cannot drift apart
from run_strain_freq_scan_auger import (FDOT_MAX, H, LEVEL, N_CHI_EDGES, N_M_EDGES, N_MASS, SPIN, check_data,
                                        mass_grid, mass_tag, status)

OUT_SUBDIR = "vector_m2_kinetic_mixing"         # output subdirectory of --outdir
# the populations of the m = 1 finite-coupling scan (run_strain_scan_1d_kinetic_mixing.py)
BH_TYPES = ("reference", "medium spin", "low spin", "Default BBH, GWTC-5.0", "spin01", "spin02")
# kinetic-mixing couplings, 8 per decade: the pair-production condition disrupts the first clouds at eps ~ 5e-13
# (mu = 5e-12 eV) to ~ 1e-7 (mu = 1e-13 eV, reference population); none is disrupted at 1e-13 at any mass
EPS = np.geomspace(1e-13, 1e-5, 65)


def compute_mass(pops, mu):
    """The arrays saved for the boson mass mu [eV]: the distributions of all the populations in pops at all the couplings."""
    from strain_distribution_auger import (SuperRadCloudPopM1First, compute_auger_m2, pair_disrupted_m2,
                                           strain_distribution_auger_kinetic_mixing)

    dn_dlogh, n_events, n_valid, n_balanced, n_disrupted = [], [], [], [], []
    for pop in pops:
        M_edges = np.geomspace(pop.m_min, pop.m_max, N_M_EDGES)
        chi_edges = np.linspace(pop.chi_min, pop.chi_max, N_CHI_EDGES)
        clouds = SuperRadCloudPopM1First(mu, M_edges, chi_edges).populate()
        aug = compute_auger_m2(clouds)
        dn, n, nu0 = strain_distribution_auger_kinetic_mixing(pop, clouds, H, EPS, aug=aug, fgw_dot_max=FDOT_MAX,
                                                              cumulative="both")
        dn_dlogh.append(dn)
        n_events.append(n)
        n_valid.append(int(clouds.valid.sum()))
        n_balanced.append(int(aug["valid"].sum()))
        n_disrupted.append((pair_disrupted_m2(clouds, aug, EPS) & aug["valid"]).sum(axis=(1, 2)))

    # n_total, ages and disk scale length are the same for all the populations
    return dict(bh_types=np.array(BH_TYPES), coupling=EPS, h=H, dn_dlogh=np.array(dn_dlogh), N_events=np.array(n_events),
                mu_eV=mu, nu0=nu0, spin=SPIN, m=LEVEL, fgw_dot_max=FDOT_MAX,
                m_range=np.array([(p.m_min, p.m_max) for p in pops]),
                chi_range=np.array([(p.chi_min, p.chi_max) for p in pops]),
                n_M_edges=N_M_EDGES, n_chi_edges=N_CHI_EDGES,
                n_total=pops[0].n_total, age_min=pops[0].age_min, age_max=pops[0].age_max, r_d_kpc=pops[0].r_d_kpc,
                setup="auger_m2_after_m1", n_valid=np.array(n_valid), n_balanced=np.array(n_balanced),
                n_disrupted=np.array(n_disrupted), pair_alpha="after_2122")


def run_scan(start, end, outdir):
    """Compute and save the distributions for mass_grid()[start:end] (END exclusive) in outdir/OUT_SUBDIR, one mass at a
    time. Returns the number of masses that failed."""
    from bh_population import DiskBHPopulation

    check_data()
    out = outdir / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    pending = [(idx, mu) for idx, mu in zip(range(start, end), mass_grid()[start:end])
               if not (out / (mass_tag(idx, mu) + ".npz")).exists()]
    print(f"indices [{start}, {end}): {len(pending)}/{end - start} masses to do -> '{out}'", flush=True)
    if not pending:
        return 0

    pops = [DiskBHPopulation(bh_type=name) for name in BH_TYPES]
    n_fail = 0
    t_start = time.time()
    for idx, mu in pending:
        t0 = time.time()
        try:
            data = compute_mass(pops, mu)
            path = out / (mass_tag(idx, mu) + ".npz")
            tmp = path.with_suffix(".tmp.npz")     # write then rename: a job killed mid-write leaves no partial .npz
            np.savez_compressed(tmp, **data)       # compressed: most entries vanish at the larger couplings
            tmp.replace(path)
            i_ref = BH_TYPES.index("reference")
            print(f"  {mass_tag(idx, mu)}: reference {data['n_balanced'][i_ref]}/{data['n_valid'][i_ref]} balanced/valid "
                  f"clouds, N(>h_min) = {data['N_events'][i_ref, 0, 0]:.3e} at eps = {EPS[0]:.0e}, "
                  f"{data['N_events'][i_ref, -1, 0]:.3e} at eps = {EPS[-1]:.0e}, {time.time() - t0:.0f} s", flush=True)
        except Exception:
            n_fail += 1
            print(f"  {mass_tag(idx, mu)}: FAILED after {time.time() - t0:.0f} s\n{traceback.format_exc()}", flush=True)
    print(f"indices [{start}, {end}): {len(pending) - n_fail} done, {n_fail} failed, "
          f"in {(time.time() - t_start) / 60:.1f} min", flush=True)
    return n_fail


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", type=int, nargs="?", help=f"first index (into the {N_MASS}-mass grid) to run")
    p.add_argument("end", type=int, nargs="?", help="index after the last one to run (Python slice convention)")
    p.add_argument("--outdir", type=Path, default=_HERE / "scan_output_1d",
                   help=f"output directory; results go to its {OUT_SUBDIR}/ subdirectory "
                        f"(default: ./scan_output_1d)")
    p.add_argument("--status", action="store_true", help="only report which masses are done")
    args = p.parse_args()
    if args.status:
        status(args.outdir, subdir=OUT_SUBDIR)
        return
    if args.start is None or args.end is None or not (0 <= args.start < args.end <= N_MASS):
        p.error(f"need 0 <= start < end <= {N_MASS}, got start={args.start}, end={args.end}")
    sys.exit(1 if run_scan(args.start, args.end, args.outdir) else 0)


if __name__ == "__main__":
    main()
