"""
Pre-computation of the disk spatial integral for the frequency-collapsed case with kinetic mixing.

The spatial integral of strain_distribution_kinetic_mixing is, with all distances in units of the disk scale length r_d,

    S(d0, d1, a) = int_{d0}^{d1} dd  d / (d + a)  g(d),     g(d) = int_0^pi dalpha exp(-rho(d, alpha)),

with rho^2 = r_obs_tilde^2 + d^2 + 2 r_obs_tilde d cos(alpha) and a = (d_h / r_d) tau_GW / tau_EM, so that
d / (d + a) = 1 / (1 + d_h tau_GW / (d tau_EM)). Therefore S = G(d1, a) - G(d0, a) with the two-dimensional function

    G(D, a) = int_{D_LO}^{D} dd  d / (d + a)  g(d),

which does not depend on the boson mass, the coupling or the BH mass and spin distributions. a = 0 is the integral
G(D, 0) = H(D) of precompute_disk_spatial_integral.py (no suppression).

The table stores ln R(D, a), with R = G(D, a) / G(D, 0) between 0 and 1, on the d grid of
precompute_disk_spatial_integral.py times a logarithmic a grid, together with G(D, 0) and g(D). Outside the a grid the
limits are used: R = 1 below it and R proportional to 1 / a above it. It is computed for the default r_obs / r_d only.

DiskBHPopulation.spatial_integral_kinetic_mixing (bh_population.py) is the lookup: G(D, a) = R(D, a) H(D), with H the
spline of the table without kinetic mixing and ln R interpolated with a bicubic spline in (ln D, ln a).

Run it cell by cell in VS Code or as a plain script.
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

from bh_population import DiskBHPopulation, _spatial_integral_table_km
from precompute_disk_spatial_integral import (D_HI, D_LO, R_D_REF_KPC, R_OBS_TILDE_DEFAULT, angular_integral,
                                              make_grid)

# ---- settings -------------------------------------------------------------
A_MIN, A_MAX = 1e-13, 1e10   # range of a; the couplings 1e-10 to 1e-6 give a between about 1e-12 and 3e9
N_A_PER_DECADE = 12          # log-spaced a grid points per decade
N_GL = 8                     # Gauss-Legendre nodes per cell of the d grid
OUT_FILE = _HERE / "data" / "disk_spatial_integral_kinetic_mixing.npz"
# ---------------------------------------------------------------------------


# %% Table
def quadrature_nodes(d_grid, r_tilde):
    """
    Gauss-Legendre nodes and weights in every cell of d_grid, and the index of the cell of each node. The cell that
    contains d = r_tilde is split there, with d = r_tilde +- L v^2 in the two pieces, which removes the non-smoothness
    of g at the Galactic centre.
    """
    x, w = np.polynomial.legendre.leggauss(N_GL)
    v = 0.5 * (x + 1.0)
    nodes, weights, cell = [], [], []
    for k, (lo, hi) in enumerate(zip(d_grid[:-1], d_grid[1:])):
        for a, b in ([(lo, r_tilde), (r_tilde, hi)] if lo < r_tilde < hi else [(lo, hi)]):
            L = b - a
            if a == r_tilde:
                d, wt = a + L * v**2, 0.5 * w * L * 2.0 * v
            elif b == r_tilde:
                d, wt = b - L * v**2, 0.5 * w * L * 2.0 * v
            else:
                d, wt = a + L * v, 0.5 * w * L
            nodes.append(d), weights.append(wt), cell.append(np.full(N_GL, k))
    return np.concatenate(nodes), np.concatenate(weights), np.concatenate(cell)


def compute_table(r_tilde=R_OBS_TILDE_DEFAULT):
    """d grid, a grid, ln R (n_d, n_a), G(D, 0) (n_d,) and g (n_d,)."""
    d = make_grid()
    n_a = int(round(np.log10(A_MAX / A_MIN) * N_A_PER_DECADE)) + 1
    a = np.geomspace(A_MIN, A_MAX, n_a)

    nodes, weights, cell = quadrature_nodes(d, r_tilde)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        wg = weights * np.array([angular_integral(x, r_tilde) for x in nodes])
        g = np.array([angular_integral(x, r_tilde) for x in d])

    def cumulative(values):
        cells = np.zeros(len(d) - 1)
        np.add.at(cells, cell, values)
        return np.concatenate([[0.0], np.cumsum(cells)])

    G0 = cumulative(wg)
    ln_R = np.empty((len(d), n_a))
    for k, ak in enumerate(a):
        ln_R[1:, k] = np.log(cumulative(wg * nodes / (nodes + ak))[1:] / G0[1:])
        ln_R[0, k] = np.log(d[0] / (d[0] + ak))                       # limit D -> D_LO
    return d, a, ln_R, G0, g


def save_table(d, a, ln_R, G0, g, r_tilde=R_OBS_TILDE_DEFAULT, path=OUT_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, d_tilde=d, a=a, ln_R=ln_R, G0=G0, g=g, r_obs_tilde=r_tilde, r_d_ref_kpc=R_D_REF_KPC)
    return path


# %% Compute, save and check
if __name__ == "__main__":
    t0 = time.time()
    d, a, ln_R, G0, g = compute_table()
    path = save_table(d, a, ln_R, G0, g)
    print(f"d grid: {len(d)} points in [{D_LO:.3e}, {D_HI:.3e}] r_d; a grid: {len(a)} points in [{a[0]:.0e}, {a[-1]:.0e}]")
    print(f"r_obs/r_d = {R_OBS_TILDE_DEFAULT:.4f}; computed in {time.time() - t0:.1f} s, saved to '{path}' "
          f"({path.stat().st_size / 1e6:.1f} MB)")

    _spatial_integral_table_km.cache_clear()
    pop = DiskBHPopulation()
    r = R_OBS_TILDE_DEFAULT
    NARROW = 0.1                                             # relative width of the "narrow" intervals tested below
    rng = np.random.default_rng(0)

    def direct(d0, d1, ak):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IntegrationWarning)
            pts = [p for p in (r, ak, 10.0 * ak) if d0 < p < d1]
            return quad(lambda x: angular_integral(x, r) * x / (x + ak), d0, d1, points=pts or None,
                        epsabs=0.0, epsrel=1e-10, limit=200)[0]

    def check(label, d0, d1, ak):
        exact = np.array([direct(*p) for p in zip(d0, d1, ak)])
        approx = pop.spatial_integral_kinetic_mixing(d0 * pop.r_d_kpc, d1 * pop.r_d_kpc, ak)
        big = exact > 1e-8 * np.pi                           # leave out integrals that are negligible anyway
        err = np.abs(approx[big] / exact[big] - 1.0)
        print(f"{label}: {big.sum():5d} points, rel. error median {np.median(err):.1e}, 99.9% {np.quantile(err, 0.999):.1e},"
              f" max {err.max():.1e}")

    def log_uniform(lo, hi, n):
        return np.exp(rng.uniform(np.log(lo), np.log(hi), n))

    n = 1500
    pairs = np.sort(log_uniform(D_LO, D_HI, (n, 2)), axis=1)
    check("random intervals       ", pairs[:, 0], pairs[:, 1], log_uniform(1e-12, 3e9, n))
    check("a comparable to d      ", pairs[:, 0], pairs[:, 1], pairs[:, 0] * log_uniform(1e-2, 1e2, n))
    lo = rng.uniform(0.3, 1.2, n) * r
    check("around the Gal. centre ", lo, lo + log_uniform(1e-2, 3.0, n) * r, log_uniform(1e-3, 1e3, n))
    lo = log_uniform(D_LO, 20.0, n)
    check("narrow intervals       ", lo, lo * (1.0 + log_uniform(1e-6, NARROW, n)), log_uniform(1e-12, 3e9, n))
    lo = rng.uniform(0.9, 1.0, n) * r
    check("narrow, at the centre  ", lo, lo * (1.0 + rng.uniform(0.01, NARROW, n)), log_uniform(1e-3, 1e3, n))
    lo = log_uniform(D_LO, 20.0, n)
    check("just above NARROW      ", lo, lo / (1.0 - rng.uniform(NARROW, 1.5 * NARROW, n)), log_uniform(1e-12, 3e9, n))
    check("a outside the grid     ", pairs[:200, 0], pairs[:200, 1],
          np.concatenate([log_uniform(1e-18, A_MIN, 100), log_uniform(A_MAX, 1e14, 100)]))
