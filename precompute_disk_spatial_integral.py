"""
Pre-computation of the disk spatial integral for the frequency-collapsed case.

In observer-centred polar coordinates (d, alpha) the thin-disk spatial integral for a
signal at a single frequency depends on the source only through the allowed distance
range [d_min, d_max] and on the observer radius r_obs_tilde = r_obs / r_d:

    S(d_min, d_max, r_obs_tilde) = int_{d_min}^{d_max} dd int_0^pi dalpha exp(-rho),
    rho^2 = r_obs_tilde^2 + d^2 + 2 r_obs_tilde d cos(alpha),

with all distances in units of the disk scale length r_d. Therefore
S = H(d_max) - H(d_min) with H(d) = int_{D_LO}^{d} g(d') dd' and g(d) = int_0^pi dalpha exp(-rho),
so a table of H (and of its derivative g, used for Hermite interpolation) on a (r_obs_tilde, d)
grid contains the full information.

The d grid covers D_MIN_KPC <= d <= D_MAX_KPC, converted to units of r_d with the reference
r_d of DiskBHPopulation. Contributions from outside this range are neglected: d_min and d_max
are clipped to the range, and S = 0 whenever the whole interval [d_min, d_max] lies outside of it.
The table is computed for N_R_OBS values of r_obs_tilde, logarithmically spaced between R_OBS_FACTORS[0] and
R_OBS_FACTORS[1] times the default r_obs / r_d (which is one of the nodes), and interpolated in r_obs_tilde (cubic spline) by the
lookup function.

Run it cell by cell in VS Code or as a plain script. DiskBHPopulation reads the table when it is
created, interpolates it to its own r_obs / r_d and exposes S(d_min, d_max) as spatial_integral_no_spread().
"""

# %% Setup
import sys
import time
import warnings
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = Path.cwd() / "dev" if (Path.cwd() / "dev").is_dir() else Path.cwd()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from bh_population import R_D_KPC_DEFAULT, DiskBHPopulation, _spatial_integral_table
from constants import r_obs_kpc

# ---- settings -------------------------------------------------------------
D_MIN_KPC = 1e-4          # smallest distance in the table [kpc]
D_MAX_KPC = 100.0         # largest distance in the table [kpc]
N_R_OBS = 21              # number of r_obs_tilde values in the table
R_OBS_FACTORS = (0.5, 2.0)  # the r_obs_tilde values span default * [R_OBS_FACTORS[0], R_OBS_FACTORS[1]]
N_LOG = 800               # log-spaced d grid points over the whole range
DD_NEAR = 0.02            # extra uniform spacing [r_d] around the Galactic centre, where the integrand is least smooth
N_GL = 24                 # Gauss-Legendre nodes per grid cell
OUT_FILE = _HERE / "data" / "disk_spatial_integral_collapsed.npz"
# ---------------------------------------------------------------------------

R_D_REF_KPC = R_D_KPC_DEFAULT                     # reference r_d, only used to convert the distance range
R_OBS_TILDE_DEFAULT = r_obs_kpc / R_D_REF_KPC
_factors = np.geomspace(*R_OBS_FACTORS, N_R_OBS)
_factors[np.argmin(np.abs(_factors - 1.0))] = 1.0   # make sure the default value is exactly one of the nodes
R_OBS_TILDE = R_OBS_TILDE_DEFAULT * _factors
D_LO, D_HI = D_MIN_KPC / R_D_REF_KPC, D_MAX_KPC / R_D_REF_KPC


# %% The integral
def angular_integral(d, r_tilde):
    """g(d) = int_0^pi dalpha exp(-rho(d, alpha)), with a breakpoint where alpha approaches the Galactic centre."""
    def f(a):
        return np.exp(-np.sqrt(max(d * d + r_tilde**2 + 2.0 * d * r_tilde * np.cos(a), 0.0)))
    width = min(1.0, 10.0 * abs(d - r_tilde) / np.sqrt(d * r_tilde) + 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        val, _ = quad(f, 0.0, np.pi, points=[np.pi - width], epsabs=1e-15, epsrel=1e-13, limit=200)
    return val


def cell_integral(lo, hi, r_tilde, x, w):
    """int_lo^hi g(d) dd by Gauss-Legendre. A cell containing d = r_tilde is split there, and the
    pieces ending at r_tilde use d = r_tilde +- L v^2, which removes the non-smoothness of g at the
    Galactic centre."""
    pieces = [(lo, r_tilde), (r_tilde, hi)] if lo < r_tilde < hi else [(lo, hi)]
    total = 0.0
    for a, b in pieces:
        L, v = b - a, (x + 1.0) / 2.0
        if a == r_tilde:
            d, wt = a + L * v**2, w / 2.0 * L * 2.0 * v
        elif b == r_tilde:
            d, wt = b - L * v**2, w / 2.0 * L * 2.0 * v
        else:
            d, wt = a + L * v, w / 2.0 * L
        total += float(np.sum(wt * np.array([angular_integral(di, r_tilde) for di in d])))
    return total


def make_grid():
    """Common d grid (units of r_d): log-spaced, plus a uniform region around all the r_obs_tilde values."""
    near = np.arange(0.5 * R_OBS_TILDE.min(), 2.0 * R_OBS_TILDE.max(), DD_NEAR)
    return np.unique(np.concatenate([np.geomspace(D_LO, D_HI, N_LOG), near]))


def compute_table():
    """Returns the grid d (units of r_d), and H and g = dH/dd with shape (N_R_OBS, len(d))."""
    d = make_grid()
    x, w = np.polynomial.legendre.leggauss(N_GL)
    H, g = np.zeros((N_R_OBS, len(d))), np.zeros((N_R_OBS, len(d)))
    for ir, r in enumerate(R_OBS_TILDE):
        cells = np.array([cell_integral(lo, hi, r, x, w) for lo, hi in zip(d[:-1], d[1:])])
        H[ir, 1:] = np.cumsum(cells)
        g[ir] = [angular_integral(di, r) for di in d]
    return d, H, g


def save_table(d, H, g, path=OUT_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, d_tilde=d, r_obs_tilde=R_OBS_TILDE, H=H, g=g,
                        r_obs_tilde_default=R_OBS_TILDE_DEFAULT, r_d_ref_kpc=R_D_REF_KPC,
                        d_min_kpc=D_MIN_KPC, d_max_kpc=D_MAX_KPC)
    return path


# %% Compute, save and check
if __name__ == "__main__":
    t0 = time.time()
    d, H, g = compute_table()
    path = save_table(d, H, g)
    print(f"r_obs_tilde: {N_R_OBS} log-spaced values in [{R_OBS_TILDE[0]:.4f}, {R_OBS_TILDE[-1]:.4f}], "
          f"default {R_OBS_TILDE_DEFAULT:.4f} is a node: {R_OBS_TILDE_DEFAULT in R_OBS_TILDE} "
          f"(r_obs = {r_obs_kpc} kpc, reference r_d = {R_D_REF_KPC} kpc)")
    print("   values:", np.array2string(R_OBS_TILDE, precision=3, max_line_width=110))
    print(f"d grid: {len(d)} points, [{D_MIN_KPC}, {D_MAX_KPC}] kpc = [{D_LO:.3e}, {D_HI:.3e}] r_d")
    print(f"computed in {time.time() - t0:.1f} s, saved to '{path}' ({path.stat().st_size / 1e6:.1f} MB)")

    # check the population class, which reads and interpolates the table, against direct integration
    _spatial_integral_table.cache_clear()
    rng = np.random.default_rng(0)

    def S(d_min, d_max, r_tilde):
        """DiskBHPopulation.spatial_integral_no_spread with the scale length chosen such that r_obs / r_d = r_tilde."""
        pop = DiskBHPopulation(r_d_kpc=r_obs_kpc / r_tilde)
        return pop.spatial_integral_no_spread(np.asarray(d_min) * pop.r_d_kpc, np.asarray(d_max) * pop.r_d_kpc)

    def check(label, r_values):
        """Class vs direct integration at random (d_min, d_max), with r_obs_tilde taken from r_values."""
        n = len(r_values)
        pairs = np.sort(np.exp(rng.uniform(np.log(D_LO), np.log(D_HI), (n, 2))), axis=1)
        k = n // 3                                                  # a third of the shells contain the Galactic centre
        pairs[:k, 0] = rng.uniform(0.5, 1.5, k) * r_values[:k]
        pairs[:k, 1] = pairs[:k, 0] + rng.uniform(0.01, 3.0, k)
        errs, vals = [], []
        for (a, b), r in zip(pairs, r_values):
            pts = [r] if a < r < b else None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", IntegrationWarning)
                direct, _ = quad(angular_integral, a, b, args=(r,), points=pts, epsabs=1e-14, epsrel=1e-11, limit=200)
            vals.append(direct)
            errs.append(abs(float(S(a, b, r)) / direct - 1.0))
        errs, vals = np.array(errs), np.array(vals)
        big = vals > 1e-6
        print(f"{label}: median rel. error {np.median(errs):.1e}, max {errs[big].max():.1e} (where S > 1e-6)")

    check("table nodes   ", rng.choice(R_OBS_TILDE, 150))
    check("between nodes ", rng.uniform(R_OBS_TILDE[0], R_OBS_TILDE[-1], 150))
    check("default r_tilde", np.full(150, R_OBS_TILDE_DEFAULT))

    r0 = R_OBS_TILDE_DEFAULT
    print("outside the range:", S(1e-9, 4e-5, r0), S(100.0, 200.0, r0), S(0.5, 0.2, r0), "(expected 0, 0, 0)")
    print("d_min below range is clipped:", np.isclose(S(1e-9, 1.0, r0), S(D_LO, 1.0, r0)),
          "| d_max above range is clipped:", np.isclose(S(1.0, 1e9, r0), S(1.0, D_HI, r0)))
    try:
        DiskBHPopulation(r_d_kpc=r_obs_kpc / 10.0)
    except ValueError as e:
        print("r_obs/r_d outside the table ->", e)
