"""
Functions to get N_events(boson mass) for any BH population and kinetic-mixing coupling, from the 2d strain-frequency
distribution of the reference population at zero coupling, reweighted with the 1d strain distributions.

The relation between the 1d distribution of the population theta at the coupling lambda and the reference one defines
the strain-dependent weight w:

    dn/dlog h (h | lambda, theta) = w(h | lambda, theta) dn/dlog h (h | 0, theta_ref).

The 2d distribution is approximated by reweighting the reference one at each strain,

    dn/(dlog h dnu) (h, nu | lambda, theta) = w(h | lambda, theta) dn/(dlog h dnu) (h, nu | 0, theta_ref),

which preserves the distribution in frequency at fixed strain, while the distribution in strain varies with lambda and
theta. The expected number of events is the sum over the frequency bins i of a table of strain upper limits (starts,
h0_min, widths), with the lower edges [Hz], the upper limits and the widths [Hz] of its bins, of the integral over
log h above the upper limit of the bin of the weight times the reference 2d distribution integrated over the bin:

    N_ev (lambda, theta) = sum_i int_{log h_UL,i} dlog h  w(h | lambda, theta)  int_bin i dnu  dn/(dlog h dnu) (h, nu | 0, theta_ref).

The inputs are folders with one .npz file per boson mass, matched by file name: the 2d distributions of the reference
at zero coupling (run_strain_freq_scan.py) and 1d distributions (run_strain_scan_1d.py). A 1d file has the keys h,
mu_eV, bh_types (n_pop,) and dn_dlogh, with shape (n_pop, n_h) at zero coupling, or (n_pop, n_lambda, n_h) together
with the key coupling (n_lambda,) for finite couplings (the order of the axes of strain_distribution called with a
list of couplings, stacked over the populations).

n_events_scan does the whole mass scan; it is used in plot_Nev_vs_mass.ipynb.

Units: frequencies in Hz, boson masses in eV.
"""

# %% Setup
import sys
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = Path.cwd() / "dev" if (Path.cwd() / "dev").is_dir() else Path.cwd()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np

from dn_dhdf_binned import integrate_over_h0_variable, lookup_h0_min

REF_BH_TYPE = "reference"


# %% Reweighting
def efficiency(dn_dlogh, dn_dlogh_ref):
    """
    The weight w(h) = dn_dlogh / dn_dlogh_ref, with dn_dlogh of shape (..., n_h) (any leading axes, e.g. populations and
    couplings) and dn_dlogh_ref of shape (n_h,). It is 0 where the reference vanishes, since there is nothing to reweight there.
    """
    dn_dlogh, ref = np.asarray(dn_dlogh, dtype=float), np.asarray(dn_dlogh_ref, dtype=float)
    return np.divide(dn_dlogh, ref, out=np.zeros(dn_dlogh.shape), where=ref > 0.0)


def rescale_2d(dn_dlogh_dnu_ref, eps):
    """2d distributions (..., n_h, n_f): the reference one (n_h, n_f) reweighted at each strain with the weights w = eps (..., n_h)."""
    return np.asarray(eps)[..., None] * dn_dlogh_dnu_ref


def count_events(freq, h, dn_dlogh_dnu, table):
    """
    Number of signals above the upper limits `table` = (starts, h0_min, widths) of the 2d distribution
    dn_dlogh_dnu (..., n_h, n_f). Returns an array with the shape of the leading axes.
    """
    starts, h0_min, widths = table
    h0_min_here = lookup_h0_min(freq, starts, h0_min, widths)
    lead = dn_dlogh_dnu.shape[:-2]
    n = np.zeros(lead)
    for i in np.ndindex(lead):
        dNdnu = integrate_over_h0_variable(freq, h, dn_dlogh_dnu[i].T, h0_min_here, h.max())
        n[i] = np.trapezoid(dNdnu, x=freq)
    return n


# %% Files
def load_1d(path):
    """(h, mu_eV, bh_types, coupling, dn_dlogh) of a 1d file, with dn_dlogh of shape (n_pop, n_lambda, n_h)."""
    with np.load(path) as d:
        h, mu_eV, dn = d["h"], float(d["mu_eV"]), d["dn_dlogh"]
        bh_types = [str(s) for s in d["bh_types"]]
        coupling = np.atleast_1d(d["coupling"]).astype(float) if "coupling" in d.files else np.zeros(1)
    if dn.ndim == 2:
        dn = dn[:, None, :]
    if dn.shape != (len(bh_types), len(coupling), len(h)):
        raise ValueError(f"'{path}': dn_dlogh has shape {dn.shape}, expected (n_pop, n_lambda, n_h) = "
                         f"{(len(bh_types), len(coupling), len(h))}")
    return h, mu_eV, bh_types, coupling, dn


def reference_1d(path, ref_type=REF_BH_TYPE):
    """(h, mu_eV, dn_dlogh) of the population ref_type (that of the 2d scan) at zero coupling in a 1d file."""
    h, mu_eV, bh_types, coupling, dn = load_1d(path)
    if ref_type not in bh_types or not np.any(coupling == 0.0):
        raise ValueError(f"'{path}' does not contain the '{ref_type}' population at zero coupling")
    return h, mu_eV, dn[bh_types.index(ref_type), np.flatnonzero(coupling == 0.0)[0]]


def rescaled_distribution(path_2d, path_ref_1d, path_target_1d, ref_type=REF_BH_TYPE, select=None):
    """
    The reweighted 2d distributions of all the populations and couplings of path_target_1d, for one boson mass. The 2d scan of
    path_2d is that of the population ref_type; select (a list of names) restricts the target populations.
    Returns a dict with freq, h, mu_eV, bh_types, coupling, eps = the weights w (n_pop, n_lambda, n_h),
    dn_dlogh_dnu (n_pop, n_lambda, n_h, n_f) and dn_dlogh_dnu_ref (n_h, n_f).
    """
    with np.load(path_2d) as d:
        freq, h, mu_eV, dist_ref = d["freq"], d["h"], float(d["mu_eV"]), d["dn_dlogh_dnu"]
    h_ref, mu_ref, dn_ref = reference_1d(path_ref_1d, ref_type)
    h_t, mu_t, bh_types, coupling, dn_t = load_1d(path_target_1d)
    for other_h, other_mu, path in ((h_ref, mu_ref, path_ref_1d), (h_t, mu_t, path_target_1d)):
        if not (np.array_equal(other_h.shape, h.shape) and np.allclose(other_h, h, rtol=1e-10, atol=0.0)
                and np.isclose(other_mu, mu_eV, rtol=1e-10, atol=0.0)):
            raise ValueError(f"the strains or the boson mass of '{path}' differ from those of '{path_2d}'")
    if select is not None:
        dn_t = dn_t[[bh_types.index(name) for name in select]]
        bh_types = list(select)
    eps = efficiency(dn_t, dn_ref)
    return dict(freq=freq, h=h, mu_eV=mu_eV, bh_types=bh_types, coupling=coupling, eps=eps,
                dn_dlogh_dnu=rescale_2d(dist_ref, eps), dn_dlogh_dnu_ref=dist_ref)


# %% Mass scan
def n_events_scan(ref_2d_dir, ref_1d_dir, target_1d_dir, table, ref_type=REF_BH_TYPE, select=None):
    """
    N_events of all the masses of ref_2d_dir. Returns a dict with mu_eV (n_mass,), bh_types, coupling,
    N_events (n_pop, n_lambda, n_mass) and N_events_ref (n_mass,), the count of the 2d reference itself.
    ref_type and select are as in rescaled_distribution.
    """
    files = sorted(Path(ref_2d_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no .npz files in '{ref_2d_dir}'")
    missing = [f.name for f in files
               if not ((Path(ref_1d_dir) / f.name).exists() and (Path(target_1d_dir) / f.name).exists())]
    if missing:
        print(f"skipping {len(missing)} masses without 1d files, e.g. '{missing[0]}'")
        files = [f for f in files if f.name not in missing]

    mu_eV, n_events, n_ref, bh_types, coupling = [], [], [], None, None
    for k, f in enumerate(files):
        d = rescaled_distribution(f, Path(ref_1d_dir) / f.name, Path(target_1d_dir) / f.name, ref_type, select)
        if bh_types is None:
            bh_types, coupling = d["bh_types"], d["coupling"]
        elif not (d["bh_types"] == bh_types and d["coupling"].shape == coupling.shape
                  and np.allclose(d["coupling"], coupling, rtol=1e-10, atol=0.0)):   # round-off differs between machines
            raise ValueError(f"the populations or couplings of '{f.name}' differ from those of the other masses")
        mu_eV.append(d["mu_eV"])
        n_events.append(count_events(d["freq"], d["h"], d["dn_dlogh_dnu"], table))
        n_ref.append(float(count_events(d["freq"], d["h"], d["dn_dlogh_dnu_ref"], table)))
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(files)} masses", flush=True)

    order = np.argsort(mu_eV)
    return dict(mu_eV=np.array(mu_eV)[order], bh_types=np.array(bh_types), coupling=coupling,
                N_events=np.moveaxis(np.array(n_events), 0, -1)[..., order], N_events_ref=np.array(n_ref)[order])
