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

import numpy as np

from constants import hbar_eV_s


# %% 1D distribution
def strain_distribution(pop, clouds, h, t_lambda=None, fgw_dot_max=None):
    """
    1D strain distribution dn/dlog(h) of the signals of a populated SuperRadCloudPop `clouds` from the
    BH population `pop` (a DiskBHPopulation), at the strains h. Returns (dn_dlogh, nu0).

    h            : (n_h,) strains
    t_lambda     : maximum time since saturation allowed by non-gravitational interactions [s], which can depend on
                   the BH mass and spin and on the coupling lambda. None (no bound), a single value or an
                   (n_M, n_chi) array describe one coupling and give dn_dlogh with shape (n_h,). A list of n_lambda
                   values, or an (n_lambda, n_M, n_chi) array, describe n_lambda couplings: the distribution is
                   computed for each of them and dn_dlogh has shape (n_lambda, n_h)
    fgw_dot_max  : optional maximum spin-up rate allowed by the search [Hz/s]; default no bound

    """
    h = np.asarray(h, dtype=float)
    grid = clouds.valid.shape
    t_lam = None if t_lambda is None else np.asarray(t_lambda, dtype=float)
    if t_lam is None or t_lam.ndim == 0:
        t_lambda_values, several = [t_lam], False
    elif t_lam.ndim == 1:                                  # n_lambda values
        t_lambda_values, several = list(t_lam), True
    elif t_lam.ndim == 2 and t_lam.shape == grid:           # one coupling, dependent on (M, chi)
        t_lambda_values, several = [t_lam], False
    elif t_lam.ndim == 3 and t_lam.shape[1:] == grid:       # n_lambda couplings, dependent on (M, chi)
        t_lambda_values, several = list(t_lam), True
    else:
        raise ValueError(f"t_lambda must be None, a single value, a list of values, an (n_M, n_chi) = {grid} array "
                         f"or an (n_lambda, n_M, n_chi) array, got shape {t_lam.shape}")

    # entries at invalid (M, chi) pairs are placeholders: keep them out of the products
    valid = clouds.valid
    tgw = np.where(valid, clouds.tgw, 0.0)[:, :, None]

    # M, chi and age pdfs inside the integral over M and chi (the age pdf is flat, so it is evaluated at the
    # midpoint of the age range; a pdf that depends on the age would have to go inside the spatial integral)
    age = 0.5 * (pop.age_min + pop.age_max)
    weights = ((pop.mass_pdf(clouds.M_mid) * clouds.dM)[:, None]
               * (pop.spin_pdf(clouds.chi_mid) * clouds.dchi)[None, :]
               * pop.age_pdf(age))

    dn_dlogh = []
    for t_lam_i in t_lambda_values:
        lim = clouds.distance_limits(h, pop.age_min, pop.age_max, t_lambda=t_lam_i, fgw_dot_max=fgw_dot_max)

        # spatial integral over the (up to two) distance intervals, (n_M, n_chi, n_h)
        S = pop.spatial_integral_no_spread(lim["d_lo"], lim["d_hi"]).sum(axis=-1)

        d_h_tilde = np.where(valid[:, :, None], lim["d_h"], 0.0) / pop.r_d_kpc
        dn_dlogh.append(pop.n_total / np.pi * np.sum(weights[:, :, None] * d_h_tilde * tgw * S, axis=(0, 1)))

    nu0 = clouds.mu_eV / (np.pi * hbar_eV_s)
    return (np.array(dn_dlogh) if several else dn_dlogh[0]), nu0


# %% Example
if __name__ == "__main__":
    from bh_population import DiskBHPopulation
    from superrad_cloud_pop import SuperRadCloudPop

    pop = DiskBHPopulation()
    clouds = SuperRadCloudPop(1, 8e-13, 1, np.geomspace(5.0, 20.0, 16), np.linspace(0.0, 1.0, 11)).populate()
    h = np.logspace(-26, -23, 7)
    dn_dlogh, nu0 = strain_distribution(pop, clouds, h, fgw_dot_max=2e-12)
    print(clouds.summary())
    print(f"nu0 = {nu0:.3f} Hz")
    for hv, v in zip(h, dn_dlogh):
        print(f"  h = {hv:.1e}: dn/dlog h = {v:.4e}")
