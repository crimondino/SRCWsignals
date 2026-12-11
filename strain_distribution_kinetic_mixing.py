"""
Alternative 1D strain distribution dn/dlog h of the CW signals from a vector (dark photon) cloud, with the
kinetic-mixing coupling epsilon included directly in the spatial integral instead of through the validity cutoff
t_lambda of strain_distribution.py:

    dn_h / (dlog h dnu) = delta(nu - nu0) x_disk N_BH / pi  int dM dchi  df_chi/dchi df_tau/dtau df_M/dM
                          d_h_tilde tau_GW  int_{d0_tilde}^{d1_tilde} dd_tilde  1 / (1 + d_h_tilde tau_GW / (d_tilde tau_EM))
                          int_0^pi dalpha  exp(-rho_tilde),

with tau_EM = t_M / (eps^2 F(alpha)) the kinetic-mixing electromagnetic decay time of t_lambda_vector.py (same
pair-production "effective" gate: tau_EM is infinite, i.e. no suppression, where the Schwinger pair-production rate
is below alpha mu). Unlike strain_distribution, which only asks whether the GW-driven evolution of the cloud is
still a good approximation within a tolerance (and otherwise discards the signal through t_lambda), this weights
every distance (equivalently every time since saturation) by the fraction of the GW power that survives the
kinetic-mixing electromagnetic losses. The distance limits d0, d1 are computed with the same cloud evolution,
M_c(0) / M_c(t) = exp(t / tau_EM) + (tau_EM / tau_GW) (exp(t / tau_EM) - 1) (compute_distance_limits with tau_em), and
without a t_lambda cutoff. Only the vector, m = 1 level is implemented (the fit F(alpha) is only valid there).

The spatial integral is pop.spatial_integral_kinetic_mixing, the analogue of the pop.spatial_integral_no_spread of
strain_distribution.py, which is read from a precomputed table.

Units: BH masses in Msun, distances in kpc, times in seconds, frequencies in Hz.
"""

# %% Setup
import sys
import warnings
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = Path.cwd() / "dev" if (Path.cwd() / "dev").is_dir() else Path.cwd()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import operator

import numpy as np

from constants import G_cgs, M_sun, M_sun_eV, c_cgs, hbar_eV_s
from t_lambda_vector import ALPHA_FIT_MAX, F_alpha, Gamma_pair_fn, tau_em

# %% Kinetic-mixing EM decay time
def tau_EM_vector(clouds, eps):
    """
    tau_EM [s] at every (M, chi) of the grid of a populated SuperRadCloudPop `clouds` of a vector boson in the m = 1
    level, for the kinetic-mixing couplings eps (scalar or 1D array, same convention as t_lambda_vector.t_lambda_vector).
    Returns an array with shape (n_M, n_chi) for a scalar eps, or (n_eps, n_M, n_chi) for an array of couplings.

    tau_EM = t_M / (eps^2 F(alpha)) where the Schwinger pair-production rate exceeds alpha mu (Gamma_pair / (alpha mu)
    >= 1, the same "effective" condition as t_lambda_vector); infinite (no suppression) where it is not, and for
    eps = 0. NaN at the (M, chi) pairs without a cloud and where F(alpha) is not positive (alpha >~ 0.7, outside the
    range of validity of the fit); a warning is issued if alpha is above that range for any of the clouds.
    """
    if clouds.spin != 1:
        raise ValueError("tau_EM_vector is for vector bosons (spin = 1)")
    if clouds.m != 1:
        raise ValueError("the kinetic-mixing fit F(alpha) is only valid for the m = 1 level")
    eps_arr = np.asarray(eps, dtype=float)
    if np.any(eps_arr < 0):
        raise ValueError("eps must not be negative")

    mu = clouds.mu_eV
    t_M = G_cgs * clouds.M_mid * M_sun / c_cgs**3                  # G M / c^3 of the initial BH [s], (n_M,)
    alpha = (t_M * mu / hbar_eV_s)[:, None]                        # (n_M, 1)
    eps_b = eps_arr.reshape(eps_arr.shape + (1, 1))                # (..., 1, 1)
    valid = clouds.valid

    if np.any(alpha[valid.any(axis=1), 0] > ALPHA_FIT_MAX):
        warnings.warn(f"alpha > {ALPHA_FIT_MAX} for some of the clouds, outside the range of validity of the "
                      f"kinetic-mixing fit", stacklevel=2)

    # where the pair production is fast enough for the coupling to matter (same condition as t_lambda_vector)
    Nocc = np.where(valid, clouds.Mc0, 0.0) * M_sun_eV / mu        # number of bosons in the cloud, (n_M, n_chi)
    effective = Gamma_pair_fn(eps_b, mu, alpha, Nocc) / (alpha * mu) >= 1.0      # (..., n_M, n_chi)

    F = F_alpha(alpha)                                              # (n_M, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_em = tau_em(alpha, t_M[:, None], eps_b)                  # (..., n_M, 1)
        t_em = np.where(F > 0, t_em, np.nan)
    tau = np.where(np.isnan(t_em), np.nan, np.where(effective, t_em, np.inf))    # (..., n_M, n_chi)
    return np.where(valid, tau, np.nan)


# %% 1D distribution
def strain_distribution_kinetic_mixing(pop, clouds, h, eps, fgw_dot_max=None, sub=None, cumulative=None):
    """
    1D strain distribution dn/dlog(h) of the signals of a populated SuperRadCloudPop `clouds` (a vector boson, m = 1
    level) from the BH population `pop` (a DiskBHPopulation), at the strains h, including the kinetic-mixing
    coupling epsilon directly in the spatial integral (see the module docstring). Returns (dn_dlogh, nu0), or with
    the cumulative distribution as described below. eps = 0 reproduces strain_distribution(..., coupling=None)
    exactly, since tau_EM_vector is then infinite everywhere (no suppression) and the distance limits are the same.

    h            : (n_h,) strains
    eps          : kinetic-mixing coupling: a single value or a list of n_eps values (0 is a valid value: no
                   suppression). For a list, dn_dlogh has shape (n_eps, n_h), otherwise (n_h,)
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

    # tau_EM on the (M, chi) grid for each eps, (n_M, n_chi)
    eps_arr = np.asarray(eps, dtype=float)
    if np.ndim(eps_arr) > 1:
        raise ValueError("eps must be a single value or a list of values")
    tau_all = tau_EM_vector(clouds, eps_arr)
    several = np.ndim(eps_arr) == 1
    tau_values = list(tau_all) if several else [tau_all]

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

    dn_dlogh = []
    for tau_i in tau_values:
        # distance limits with the cloud evolution of this coupling (no t_lambda: the suppression is in the integral)
        lim = clouds.distance_limits(h, pop.age_min, pop.age_max, fgw_dot_max=fgw_dot_max, tau_em=tau_i)
        d_h_tilde = np.where(valid[:, :, None], lim["d_h"], 0.0) / pop.r_d_kpc

        # spatial integral over the (up to two) distance intervals, (n_M, n_chi, n_h), with the weight
        # 1 / (1 + d_h tau_GW / (d tau_EM)) = d / (d + a): a = 0 (as without coupling) where tau_EM is infinite, and the
        # clouds where tau_EM is undefined (NaN) do not contribute
        usable = valid & ~np.isnan(tau_i)
        a = d_h_tilde * np.where(usable, clouds.tgw / tau_i, 0.0)[:, :, None]
        S = pop.spatial_integral_kinetic_mixing(lim["d_lo"], lim["d_hi"], a[..., None]).sum(axis=-1)
        S = np.where(usable[:, :, None], S, 0.0)
        dn_dlogh.append(pop.n_total / np.pi * np.sum(weights[:, :, None] * d_h_tilde * tgw * S, axis=(0, 1)))

    nu0 = clouds.mu_eV / (np.pi * hbar_eV_s)
    dn_dlogh = np.array(dn_dlogh) if several else dn_dlogh[0]
    if cumulative is None:
        return dn_dlogh, nu0

    # number of signals with strain above each h: integral of dn/dlog(h) from h to the largest h
    area = 0.5 * (dn_dlogh[..., 1:] + dn_dlogh[..., :-1]) * np.diff(np.log(h))
    n_events = np.cumsum(area[..., ::-1], axis=-1)[..., ::-1]
    return (dn_dlogh, n_events, nu0) if cumulative == "both" else (n_events, nu0)


# %% Example
if __name__ == "__main__":
    from bh_population import DiskBHPopulation
    from strain_distribution import strain_distribution
    from superrad_cloud_pop import SuperRadCloudPop

    pop = DiskBHPopulation()
    clouds = SuperRadCloudPop(1, 8e-13, 1, np.geomspace(pop.m_min, pop.m_max, 16), np.linspace(pop.chi_min, pop.chi_max, 11)).populate()
    h = np.logspace(-26, -23, 7)

    # sanity check: eps = 0 must reproduce strain_distribution(..., coupling=None) exactly (no EM suppression anywhere)
    dn_ref, nu0_ref = strain_distribution(pop, clouds, h, fgw_dot_max=2e-12)
    dn_0, nu0 = strain_distribution_kinetic_mixing(pop, clouds, h, 0.0, fgw_dot_max=2e-12)
    print(f"eps = 0 vs no coupling: max relative difference = {np.max(np.abs(dn_0 / np.where(dn_ref > 0, dn_ref, 1.0) - 1.0)):.2e}")

    eps = np.logspace(-9, -6, 4)
    dn_dlogh, nu0 = strain_distribution_kinetic_mixing(pop, clouds, h, eps, fgw_dot_max=2e-12)
    print(clouds.summary())
    print(f"nu0 = {nu0:.3f} Hz")
    for e, row in zip(eps, dn_dlogh):
        print(f"  eps = {e:.0e}: " + ", ".join(f"{v:.3e}" for v in row))
