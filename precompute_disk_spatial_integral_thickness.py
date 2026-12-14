"""
Pre-computation of the disk spatial integral for the frequency-collapsed case, for a disk of finite half-thickness z_max
(uniform density in |z| < z_max, observer in the midplane), without the thin-disk approximation.

The integral over the polar angle of the observer-centred spherical coordinates is rewritten as an average over the
height z of the source, so that for a source at the distance d

    g(d) = 1 / z_max * int_0^min(d, z_max) dz  g_flat(sqrt(d^2 - z^2)),    g_flat(s) = int_0^pi dphi exp(-rho),
    rho^2 = r_obs^2 + s^2 + 2 r_obs s cos(phi),

with all distances in units of the disk scale length r_d. g(d) -> g_flat(d) for z_max -> 0. As for the thin disk,
S(d_min, d_max) = H(d_max) - H(d_min) with H(d) = int g, and the table holds H and g for every z_max of Z_MAX_KPC, for the
default r_obs / r_d only. ThickDiskBHPopulation is a DiskBHPopulation that uses this table.

Run it as a plain script to compute, save and check the table.
"""

# %% Setup
import sys
from functools import partial
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = Path.cwd() / "dev" if (Path.cwd() / "dev").is_dir() else Path.cwd()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from bh_population import DiskBHPopulation
from constants import r_obs_kpc
from precompute_disk_spatial_integral import D_HI, D_LO, R_D_REF_KPC, R_OBS_TILDE_DEFAULT, make_grid

Z_MAX_KPC = (0.075, 0.5, 0.9)       # disk half-thicknesses of the table [kpc]
N_PHI, N_Z, N_CELL = 64, 24, 8      # Gauss-Legendre nodes: angle, each of the two pieces in z, each cell of the d grid
OUT_FILE = _HERE / "data" / "disk_spatial_integral_thickness.npz"


def _nodes(n):
    """Gauss-Legendre nodes and weights on [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1.0) / 2.0, w / 2.0


# %% The integral
def g_thick(d, zeta, r=R_OBS_TILDE_DEFAULT, n_phi=N_PHI, n_z=N_Z):
    """g(d) for the half-thickness zeta, with d, zeta and r in units of r_d; d is a 1D array."""
    v, wv = _nodes(n_phi)
    phi, wphi = np.pi * (1.0 - v**2), 2.0 * np.pi * v * wv           # nodes clustered at phi = pi, towards the Galactic centre
    u, wu = _nodes(n_z)
    out = np.empty(len(d))
    for i in range(0, len(d), 1000):                                 # in chunks, to limit the memory
        di = d[i:i + 1000, None]
        z_hi = np.minimum(di, zeta)
        z_gc = np.minimum(np.sqrt(np.maximum(di**2 - r**2, 0.0)), z_hi)      # split where the in-plane distance is r_obs
        z = np.concatenate([z_gc * u, z_gc + (z_hi - z_gc) * u], axis=1)
        wz = np.concatenate([z_gc * wu, (z_hi - z_gc) * wu], axis=1)
        s = np.sqrt(np.maximum(di**2 - z**2, 0.0))[:, :, None]
        rho = np.sqrt(np.maximum(s**2 + r**2 + 2.0 * r * s * np.cos(phi), 0.0))
        out[i:i + 1000] = np.sum(wz * (np.exp(-rho) @ wphi), axis=1) / zeta
    return out


def compute_table(z_max_kpc=Z_MAX_KPC, **kwargs):
    """The grid d (units of r_d), and H and g = dH/dd with shape (len(z_max_kpc), len(d))."""
    zetas = np.asarray(z_max_kpc) / R_D_REF_KPC
    d = np.unique(np.concatenate([make_grid(), zetas[zetas > D_LO]]))    # g has a kink at d = zeta; the grid starts at D_LO
    u, wu = _nodes(N_CELL)
    lo, width = d[:-1, None], np.diff(d)[:, None]
    H, g = np.zeros((len(zetas), len(d))), np.zeros((len(zetas), len(d)))
    for k, zeta in enumerate(zetas):
        cells = np.sum(width * wu * g_thick((lo + width * u).ravel(), zeta, **kwargs).reshape(len(d) - 1, N_CELL), axis=1)
        H[k, 1:] = np.cumsum(cells)
        g[k] = g_thick(d, zeta, **kwargs)
    return d, H, g


# %% Population with a thick disk
class ThickDiskBHPopulation(DiskBHPopulation):
    """DiskBHPopulation whose spatial_integral_no_spread() is that of a disk of half-thickness z_max_kpc (one of the values
    of the table). The kinetic-mixing spatial integral is still the thin-disk one: do not use it with this class."""

    def __init__(self, *args, z_max_kpc, **kwargs):
        super().__init__(*args, **kwargs)
        with np.load(OUT_FILE) as t:
            d, z_tab, H, g, r_tab = t["d_tilde"], t["z_max_kpc"], t["H"], t["g"], float(t["r_obs_tilde"])
        k = np.flatnonzero(np.isclose(z_tab, z_max_kpc))
        if k.size != 1 or not np.isclose(r_obs_kpc / self.r_d_kpc, r_tab):
            raise ValueError(f"the table has z_max = {z_tab} kpc and r_obs/r_d = {r_tab:.4f} only")
        self.z_max_kpc = float(z_max_kpc)
        self._H_spline = CubicHermiteSpline(d, H[k[0]], g[k[0]])
        self._d_tilde_lo, self._d_tilde_hi = float(d[0]), float(d[-1])

    def __reduce__(self):
        return (partial(type(self), z_max_kpc=self.z_max_kpc), tuple(self._args.values()))


# %% Compute, save and check
if __name__ == "__main__":
    d, H, g = compute_table()
    np.savez_compressed(OUT_FILE, d_tilde=d, z_max_kpc=Z_MAX_KPC, H=H, g=g, r_obs_tilde=R_OBS_TILDE_DEFAULT,
                        r_d_ref_kpc=R_D_REF_KPC)
    print(f"saved '{OUT_FILE.name}': {len(d)} distances, z_max = {Z_MAX_KPC} kpc")

    flat = DiskBHPopulation()
    D = np.array([0.1, 0.3, 1.0, 3.0, 8.0, 15.0, 30.0])              # kpc

    # convergence in the number of nodes
    H2 = compute_table(n_phi=2 * N_PHI, n_z=2 * N_Z)[1]
    i = d > 0.05 / R_D_REF_KPC
    print(f"max rel. change of H with twice the nodes (d > 50 pc): {np.max(np.abs(H[:, i] / H2[:, i] - 1)):.1e}")

    # thin limit against the existing thin-disk table
    d0, H0, g0 = compute_table((1e-5,))
    thin = CubicHermiteSpline(d0, H0[0], g0[0])(D / R_D_REF_KPC)
    print(f"z_max = 0.01 pc against the thin-disk table, max rel. difference: "
          f"{np.max(np.abs(thin / flat.spatial_integral_no_spread(0.0, D) - 1)):.1e}")

    # Monte Carlo of the disk: fraction of the sources closer than D
    rng, n, n_chunk = np.random.default_rng(1), 40, 1_000_000
    zetas = np.asarray(Z_MAX_KPC) / R_D_REF_KPC
    counts = np.zeros((len(zetas), len(D)))
    for _ in range(n):
        rho, phi, uz = rng.gamma(2.0, 1.0, n_chunk), rng.uniform(0, 2 * np.pi, n_chunk), rng.uniform(-1, 1, n_chunk)
        s2 = rho**2 + R_OBS_TILDE_DEFAULT**2 - 2 * rho * R_OBS_TILDE_DEFAULT * np.cos(phi)
        for k, zeta in enumerate(zetas):
            counts[k] += np.searchsorted(np.sort(s2 + (zeta * uz)**2), (D / R_D_REF_KPC)**2)
    print(f"\nfraction of the sources within D: table / Monte Carlo - 1, in units of the Monte Carlo error ({n * n_chunk:.0e} sources)")
    print(f"{'D [kpc]':>10s}" + "".join(f"{x:>8g}" for x in D))
    for k, z in enumerate(Z_MAX_KPC):
        pop = ThickDiskBHPopulation(z_max_kpc=z)
        x = np.unique(np.r_[np.geomspace(D_LO, D_HI, 200_000), D / R_D_REF_KPC])
        y = x * pop._H_spline(x, 1) / np.pi
        frac = np.interp(D / R_D_REF_KPC, x, np.r_[0.0, np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])
        mc = counts[k] / (n * n_chunk)
        print(f"{z * 1e3:7.0f} pc" + "".join(f"{v:8.1f}" for v in (frac - mc) / np.sqrt(mc / (n * n_chunk))))

    print("\nS(0, D) of the thick disk / S(0, D) of the thin disk (the 1d distribution is linear in S)")
    print(f"{'D [kpc]':>10s}" + "".join(f"{x:>8g}" for x in D))
    for z in Z_MAX_KPC:
        r = ThickDiskBHPopulation(z_max_kpc=z).spatial_integral_no_spread(0.0, D) / flat.spatial_integral_no_spread(0.0, D)
        print(f"{z * 1e3:7.0f} pc" + "".join(f"{v:8.3f}" for v in r))
