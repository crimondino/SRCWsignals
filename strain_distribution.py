"""
Strain distributions of the CW signals from a population of BHs with superradiance clouds.

    dn/dlog h = n_total / pi * int dM dchi  f_M(M) f_chi(chi) f_tau(tau)  d_h/r_d  tgw  S(d_0, d_1),

Units: BH masses in Msun, distances in kpc, times in seconds, frequencies in Hz.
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

import operator

import numpy as np

from constants import hbar_eV_s


# %% 1D distribution
def strain_distribution(pop, clouds, h, fgw_dot_max=None, sub=None, cumulative=None):
    """
    1D strain distribution dn/dlog(h) of the signals of a populated SuperRadCloudPop `clouds` from the
    BH population `pop` (a DiskBHPopulation), at the strains h. Returns (dn_dlogh, nu0), or with the cumulative
    distribution as described below.

    h            : (n_h,) strains
    fgw_dot_max  : optional maximum spin-up rate allowed by the search [Hz/s].
    sub          : optional [i_min, i_max, j_min, j_max], the indices (both included) of the first and last bin in
                   mass and in spin; includes the contribution of a sub-set of bins to the total distribution.
    cumulative   : None (default), 'both' or 'only': whether the cumulative distribution N_events(>h), is computed from dn/dlog(h).
                   It is given for h[:-1]. None returns (dn_dlogh, nu0), 'both' returns (dn_dlogh, N_events, nu0) and 'only' returns (N_events, nu0).
    """
    if cumulative not in (None, "both", "only"):
        raise ValueError("cumulative must be None, 'both' or 'only'")
    h = np.asarray(h, dtype=float)
    if cumulative is not None and (h.ndim != 1 or np.any(h <= 0) or np.any(np.diff(h) <= 0)):
        raise ValueError("h must be a 1D array of positive, increasing strains to compute the cumulative distribution")

    # the grid of the clouds must cover exactly the mass and spin ranges of the population
    pop.check_grid(clouds)

    grid = clouds.valid.shape

    # block of (M, chi) bins that contribute
    in_block = np.ones(grid, dtype=bool)
    if sub is not None:
        if len(sub) != 4:
            raise ValueError("sub must be [i_min, i_max, j_min, j_max]")
        i0, i1, j0, j1 = (default if v is None else operator.index(v)
                          for v, default in zip(sub, (0, grid[0] - 1, 0, grid[1] - 1)))
        if not (0 <= i0 <= i1 < grid[0] and 0 <= j0 <= j1 < grid[1]):
            raise ValueError(f"sub = {list(sub)} is not a valid block of the {grid[0]} x {grid[1]} cells "
                             f"(need 0 <= i_min <= i_max < {grid[0]} and 0 <= j_min <= j_max < {grid[1]})")
        in_block[:] = False
        in_block[i0:i1 + 1, j0:j1 + 1] = True

    # entries at invalid (M, chi) pairs are placeholders: keep them out of the products
    valid = clouds.valid
    tgw = np.where(valid, clouds.tgw, 0.0)[:, :, None]

    # M, chi and age pdfs inside the integral over M and chi (the age pdf is flat, so it is evaluated at the
    # midpoint of the age range; a pdf that depends on the age would have to go inside the spatial integral)
    age = 0.5 * (pop.age_min + pop.age_max)
    weights = pop.mass_spin_weights(clouds) * pop.age_pdf(age) * in_block

    lim = clouds.distance_limits(h, pop.age_min, pop.age_max, fgw_dot_max=fgw_dot_max)

    # spatial integral over the (up to two) distance intervals, (n_M, n_chi, n_h)
    S = pop.spatial_integral_no_spread(lim["d_lo"], lim["d_hi"]).sum(axis=-1)

    d_h_tilde = np.where(valid[:, :, None], lim["d_h"], 0.0) / pop.r_d_kpc
    dn_dlogh = pop.n_total / np.pi * np.sum(weights[:, :, None] * d_h_tilde * tgw * S, axis=(0, 1))

    nu0 = clouds.mu_eV / (np.pi * hbar_eV_s)
    if cumulative is None:
        return dn_dlogh, nu0

    # number of signals with strain above each h: integral of dn/dlog(h) from h to the largest h
    area = 0.5 * (dn_dlogh[..., 1:] + dn_dlogh[..., :-1]) * np.diff(np.log(h))
    n_events = np.cumsum(area[..., ::-1], axis=-1)[..., ::-1]
    return (dn_dlogh, n_events, nu0) if cumulative == "both" else (n_events, nu0)


# %% Example
if __name__ == "__main__":
    from bh_population import DiskBHPopulation
    from superrad_cloud_pop import SuperRadCloudPop

    pop = DiskBHPopulation()
    clouds = SuperRadCloudPop(1, 8e-13, 1, np.geomspace(pop.m_min, pop.m_max, 16), np.linspace(pop.chi_min, pop.chi_max, 11)).populate()
    h = np.logspace(-26, -23, 7)
    dn_dlogh, nu0 = strain_distribution(pop, clouds, h, fgw_dot_max=2e-12)
    print(clouds.summary())
    print(f"nu0 = {nu0:.3f} Hz")
    for hv, v in zip(h, dn_dlogh):
        print(f"  h = {hv:.1e}: dn/dlog h = {v:.4e}")
