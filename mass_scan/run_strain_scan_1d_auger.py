"""
Cluster job: 1D strain distribution dn/dlog h of a vector boson in the m = 2 (2122) level in its Auger-balanced phase
with 3233 (strain_distribution_auger), with the 2122 cloud grown from the BH after 1011 saturation
(SuperRadCloudPopM1First), for ONE BH population, chosen with --pop (a key of POPULATIONS).

It is the 1d counterpart of run_strain_freq_scan_auger.py: the same boson-mass grid, strains, (M, chi) grid size,
fdot_max and file names, so that rescale_Nev.py can rescale the 2d reference distribution of that scan to each
population mass by mass (N_events of the other BH populations, as in plot_Nev_vs_mass.ipynb for m = 1). The populations
are those of the m = 1 plot there; the reference itself is one of them, since the rescaling divides by its 1d
distribution.

One job runs the contiguous slice START <= idx < END of the N_MASS-mass grid, one mass at a time on one CPU. Each mass is
saved as its own .npz in <outdir>/ (default outdir: scan_output_1d/vector_m2_pop/<pop>). A mass already saved is
skipped, so a killed job can simply be resubmitted; a mass that fails is reported with its traceback and not saved, the
job goes on and exits nonzero at the end.

Content of each .npz: the keys of run_strain_scan_1d.py, with a single population (n_pop = 1, n_h = len(H)),
the format rescale_Nev.load_1d reads, plus the Auger cloud counts:
    bh_types              (1,) name of the population (a DiskBHPopulation bh_type)
    h                     (n_h,) strains
    dn_dlogh              (1, n_h)
    N_events              (1, n_h - 1) number of signals above h[:-1], up to h[-1]
    mu_eV, nu0, spin, m   boson mass [eV], bare GW frequency [Hz], boson spin, level
    fgw_dot_max           maximum spin-up rate [Hz/s]
    m_range, chi_range    (1, 2) BH mass [Msun] and spin ranges of the population
    n_M_edges, n_chi_edges, n_total, age_min, age_max, r_d_kpc
    setup, n_valid, n_balanced   "auger_m2_after_m1", the numbers of 2122 clouds and of those with a balanced phase
    abs_factor, auger_abs   the factor multiplying the Auger absorption coefficient (--abs-factor) and the coefficient used
    alpha_max, n_alpha_cut  the cut on alpha_f (--alpha-max; inf for none) and the number of balanced clouds it removed
                          (n_balanced counts the clouds kept)

--abs-factor F multiplies the Auger absorption coefficient AUGER_ABS_2122_3233 of strain_distribution_auger (the only place
it enters is gamma_auger_abs, so tau_SG, tau_b and y_end all follow); the emission coefficient and the 3233 superradiance
rate are unchanged. With F != 1 the default outdir is scan_output_1d/vector_m2_pop/<pop>_abs<F>, so that the run never lands in (and,
since saved masses are skipped, never silently "finishes" on) the folder of the F = 1 scan.

--alpha-max A keeps only the clouds with alpha_f < A, alpha_f = mu M_f of the BH after 2122 saturation (the alpha at which
the Auger rates are evaluated): the others are dropped from the signal, as pair_disrupted_m2 drops the clouds disrupted at
finite kinetic mixing. With a cut the default outdir gets _alphamax<A> appended (e.g. scan_output_1d/vector_m2_pop/reference_alphamax0.2).

Usage
-----
    python run_strain_scan_1d_auger.py 0 10 --pop reference
    python run_strain_scan_1d_auger.py 0 10 --pop reference --abs-factor 2      # -> scan_output_1d/vector_m2_pop/reference_abs2/
    python run_strain_scan_1d_auger.py 0 10 --pop reference --alpha-max 0.2     # -> scan_output_1d/vector_m2_pop/reference_alphamax0.2/
    python run_strain_scan_1d_auger.py --status --pop reference      # how many masses are done, which are missing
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

# the grid and settings of the 2d scan, imported so that the two scans cannot drift apart
from run_strain_freq_scan_auger import (FDOT_MAX, H, LEVEL, N_CHI_EDGES, N_M_EDGES, N_MASS, SPIN, check_data,
                                        mass_grid, mass_tag, status)

# --pop key -> DiskBHPopulation bh_type: the populations of the m = 1 N_events plot of plot_Nev_vs_mass.ipynb
POPULATIONS = {
    "reference":       "reference",              # Salpeter on [5, 20] Msun, flat spin on [0, 1]
    "medium_spin":     "medium spin",
    "low_spin":        "low spin",
    "gwtc5_default":   "Default BBH, GWTC-5.0",
    "spin002":         "spin002",
    "spin003":         "spin003",
    "spin005":         "spin005",
    "spin01":          "spin01",
    "spin02":          "spin02",
    "merger_remnants": "merger remnants",
}


def compute_mass(pop, mu, abs_factor=1.0, alpha_max=np.inf):
    """The arrays saved for the boson mass mu [eV] and the population pop, on the (M, chi) grid of its ranges, with the Auger
    absorption coefficient multiplied by abs_factor (set_abs_factor) and only the clouds with alpha_f < alpha_max."""
    from strain_distribution_auger import SuperRadCloudPopM1First, compute_auger_m2, strain_distribution_auger

    auger_abs = set_abs_factor(abs_factor)
    M_edges = np.geomspace(pop.m_min, pop.m_max, N_M_EDGES)
    chi_edges = np.linspace(pop.chi_min, pop.chi_max, N_CHI_EDGES)
    clouds = SuperRadCloudPopM1First(mu, M_edges, chi_edges).populate()
    aug = compute_auger_m2(clouds)
    n_before = int(aug["valid"].sum())
    if np.isfinite(alpha_max):                    # drop the clouds with alpha_f >= alpha_max (NaN only where already invalid)
        with np.errstate(invalid="ignore"):
            aug["valid"] = aug["valid"] & (aug["alpha_f"] < alpha_max)
    dn, n, nu0 = strain_distribution_auger(pop, clouds, H, aug=aug, fgw_dot_max=FDOT_MAX, cumulative="both")
    return dict(bh_types=np.array([pop.bh_type]), h=H, dn_dlogh=dn[None, :], N_events=n[None, :],
                mu_eV=mu, nu0=nu0, spin=SPIN, m=LEVEL, fgw_dot_max=FDOT_MAX,
                m_range=np.array([(pop.m_min, pop.m_max)]), chi_range=np.array([(pop.chi_min, pop.chi_max)]),
                n_M_edges=N_M_EDGES, n_chi_edges=N_CHI_EDGES,
                n_total=pop.n_total, age_min=pop.age_min, age_max=pop.age_max, r_d_kpc=pop.r_d_kpc,
                setup="auger_m2_after_m1", n_valid=int(clouds.valid.sum()), n_balanced=int(aug["valid"].sum()),
                abs_factor=abs_factor, auger_abs=auger_abs,
                alpha_max=alpha_max, n_alpha_cut=n_before - int(aug["valid"].sum()))


def set_abs_factor(abs_factor):
    """Set strain_distribution_auger.AUGER_ABS_2122_3233 to abs_factor times its value in the module (kept in _AUGER_ABS_BASE,
    so calling this again does not compound), and return the coefficient now in use."""
    import strain_distribution_auger as sda
    if not hasattr(sda, "_AUGER_ABS_BASE"):
        sda._AUGER_ABS_BASE = sda.AUGER_ABS_2122_3233
    sda.AUGER_ABS_2122_3233 = sda._AUGER_ABS_BASE * abs_factor
    return sda.AUGER_ABS_2122_3233


def default_outdir(pop_key, abs_factor, alpha_max=np.inf):
    """./scan_output_1d/vector_m2_pop/<pop>, with _abs<F> appended when abs_factor F != 1 (e.g. .../reference_abs2) and
    _alphamax<A> with a finite alpha_max A (e.g. .../reference_alphamax0.2)."""
    suffix = ("" if abs_factor == 1.0 else f"_abs{abs_factor:g}") + ("" if np.isinf(alpha_max) else f"_alphamax{alpha_max:g}")
    return _HERE / "scan_output_1d" / "vector_m2_pop" / f"{pop_key}{suffix}"


def run_scan(start, end, pop_key, outdir, abs_factor=1.0, alpha_max=np.inf):
    """Compute and save the distributions of the population pop_key for mass_grid()[start:end] (END exclusive) in
    outdir, one mass at a time, with the Auger absorption coefficient multiplied by abs_factor and only the clouds with
    alpha_f < alpha_max. Returns the number of masses that failed."""
    from bh_population import DiskBHPopulation

    check_data()
    out = outdir
    out.mkdir(parents=True, exist_ok=True)
    pending = [(idx, mu) for idx, mu in zip(range(start, end), mass_grid()[start:end])
               if not (out / (mass_tag(idx, mu) + ".npz")).exists()]
    print(f"{pop_key}, abs_factor {abs_factor:g}, alpha_max {alpha_max:g}, indices [{start}, {end}): {len(pending)}/{end - start} masses to do "
          f"-> '{out}'", flush=True)
    if not pending:
        return 0

    pop = DiskBHPopulation(bh_type=POPULATIONS[pop_key])
    n_fail = 0
    t_start = time.time()
    for idx, mu in pending:
        t0 = time.time()
        try:
            data = compute_mass(pop, mu, abs_factor, alpha_max)
            path = out / (mass_tag(idx, mu) + ".npz")
            tmp = path.with_suffix(".tmp.npz")     # write then rename: a job killed mid-write leaves no partial .npz
            np.savez(tmp, **data)
            tmp.replace(path)
            print(f"  {mass_tag(idx, mu)}: {data['n_balanced']}/{data['n_valid']} balanced/valid clouds "
                  f"({data['n_alpha_cut']} cut at alpha_max), "
                  f"N(>h_min) = {data['N_events'][0, 0]:.3e}, {time.time() - t0:.0f} s", flush=True)
        except Exception:
            n_fail += 1
            print(f"  {mass_tag(idx, mu)}: FAILED after {time.time() - t0:.0f} s\n{traceback.format_exc()}", flush=True)
    print(f"{pop_key}, indices [{start}, {end}): {len(pending) - n_fail} done, {n_fail} failed, "
          f"in {(time.time() - t_start) / 60:.1f} min", flush=True)
    return n_fail


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", type=int, nargs="?", help=f"first index (into the {N_MASS}-mass grid) to run")
    p.add_argument("end", type=int, nargs="?", help="index after the last one to run (Python slice convention)")
    p.add_argument("--pop", required=True, choices=list(POPULATIONS), help="the BH population")
    p.add_argument("--outdir", type=Path, default=None,
                   help="directory of the results (default: ./scan_output_1d/vector_m2_pop/<pop>, "
                        "or .../<pop>_abs<F> with --abs-factor F != 1)")
    p.add_argument("--abs-factor", type=float, default=1.0,
                   help="factor multiplying the Auger absorption coefficient AUGER_ABS_2122_3233 (default 1)")
    p.add_argument("--alpha-max", type=float, default=np.inf,
                   help="keep only the clouds with alpha_f < ALPHA_MAX, alpha_f of the BH after 2122 saturation (default: no cut)")
    p.add_argument("--status", action="store_true", help="only report which masses are done")
    args = p.parse_args()
    if not args.abs_factor > 0:
        p.error(f"--abs-factor must be positive, got {args.abs_factor}")
    if not args.alpha_max > 0:
        p.error(f"--alpha-max must be positive, got {args.alpha_max}")
    outdir = args.outdir if args.outdir is not None else default_outdir(args.pop, args.abs_factor, args.alpha_max)
    if args.status:
        status(outdir, subdir="")
        return
    if args.start is None or args.end is None or not (0 <= args.start < args.end <= N_MASS):
        p.error(f"need 0 <= start < end <= {N_MASS}, got start={args.start}, end={args.end}")
    sys.exit(1 if run_scan(args.start, args.end, args.pop, outdir, args.abs_factor, args.alpha_max) else 0)


if __name__ == "__main__":
    main()
