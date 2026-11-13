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
kinetic-mixing electromagnetic losses. Only the vector, m = 1 level is implemented (the fit F(alpha) is only valid
there); the distance limits are computed without a t_lambda cutoff.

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

from constants import G_cgs, M_sun, M_sun_eV, c_cgs, hbar_eV_s, r_obs_kpc
from t_lambda_vector import ALPHA_FIT_MAX, F_alpha, Gamma_pair_fn, tau_em

N_D = 16        # Gauss-Legendre nodes of the integral over the distance, per piece of a distance interval
D_RATIO = 3.0   # a distance interval is split at the Galactic centre and at the distances r_obs * D_RATIO^k
N_ALPHA = 32    # Gauss-Legendre nodes of each of the two pieces of the integral over the angle alpha in [0, pi]
_CHUNK = 32     # (h, interval) pairs of a cloud that are processed at once, to bound the memory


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


# %% Spatial integral
def spatial_integral_kinetic_mixing(pop, clouds, lim, tau_em_grid):
    """
    Spatial integral weighted by the kinetic-mixing suppression factor, for every cloud and strain, with the two
    pieces of the distance interval of `lim` (the output of clouds.distance_limits, computed WITHOUT a t_lambda
    cutoff) summed:

        int dd/r_d  exp(-rho/r_d) / (1 + d_h tau_GW / (d tau_EM))  int_0^pi dalpha,

    over the distance intervals [d_lo, d_hi] clipped to the range of distances of the 1D spatial integral
    (pop.spatial_distance_range_kpc), with d, alpha the observer-centred polar coordinates in the disk and rho the
    Galactocentric radius (the same distance/angle quadrature as spatial_integral_velocity in
    strain_freq_distribution.py: split at the Galactic centre and at r_obs * D_RATIO^k, Gauss-Legendre nodes in both
    d and alpha; here without the velocity/frequency convolution, since there is no frequency spread). The mass,
    spin and age pdfs, tau_GW, d_h and the normalization are not included. d_h tau_GW / (d tau_EM) does not depend
    on r_d, so d_h and d need not be converted to the tilde (r_d-normalized) coordinates for this ratio.

    tau_em_grid : (n_M, n_chi) [s] kinetic-mixing EM decay time (e.g. from tau_EM_vector); inf where there is no
                  suppression, NaN where it is undefined (excludes the cell, as t_lambda_vector's NaN would).
    Returns an array with shape (n_M, n_chi, n_h); 0 at the invalid (M, chi) pairs, where tau_em_grid is NaN, or
    where there is no support.

    Where tau_em_grid is infinite (no pair production, so the suppression factor is 1 at every distance), the
    integral is exactly pop.spatial_integral_no_spread's (fast, spline-based) result, which is used directly
    instead of the quadrature below; only the cells with a finite tau_em_grid (where the coupling actually
    suppresses the signal) need it. For a small eps, where few or no cells reach the pair-production threshold,
    this makes spatial_integral_kinetic_mixing about as fast as the ordinary (no-coupling) spatial integral.
    """
    d_min, d_max = pop.spatial_distance_range_kpc
    d_lo = np.clip(lim["d_lo"], d_min, d_max)
    d_hi = np.clip(lim["d_hi"], d_min, d_max)
    d_h_grid = lim["d_h"]
    tgw = clouds.tgw
    valid = clouds.valid

    no_suppression = valid & np.isinf(tau_em_grid)
    S = np.where(no_suppression[:, :, None], pop.spatial_integral_no_spread(d_lo, d_hi).sum(axis=-1), 0.0)

    xd, wd = np.polynomial.legendre.leggauss(N_D)
    xa, wa = np.polynomial.legendre.leggauss(N_ALPHA)
    v = 0.5 * (xd + 1.0)
    r = r_obs_kpc

    cells = valid & np.isfinite(tau_em_grid)
    for i, j in np.argwhere(cells):
        i_h, i_int = np.nonzero(d_hi[i, j] > d_lo[i, j])                 # (h, interval) pairs with support
        a, b = d_lo[i, j][i_h, i_int], d_hi[i, j][i_h, i_int]
        if len(a) == 0:
            continue
        # same splitting of the intervals as spatial_integral_velocity, to remove the non-smoothness at d = r_obs
        k = np.arange(np.floor(np.log(a.min() / r) / np.log(D_RATIO)), np.ceil(np.log(b.max() / r) / np.log(D_RATIO)) + 1)
        edges = r * D_RATIO**k
        pts = [np.concatenate([[lo_i], edges[(edges > lo_i) & (edges < hi_i)], [hi_i]]) for lo_i, hi_i in zip(a, b)]
        lo = np.concatenate([x[:-1] for x in pts])
        hi = np.concatenate([x[1:] for x in pts])
        ih_all = np.repeat(i_h, [len(x) - 1 for x in pts])
        for start in range(0, len(lo), _CHUNK):
            pa, pb, ih = lo[start:start + _CHUNK], hi[start:start + _CHUNK], ih_all[start:start + _CHUNK]
            L = (pb - pa)[:, None]
            d_lin = pa[:, None] + L * v
            d = np.where((pa == r)[:, None], pa[:, None] + L * v**2,
                         np.where((pb == r)[:, None], pb[:, None] - L * v**2, d_lin))   # (P, N_D) [kpc]
            jac = np.where((pa == r)[:, None] | (pb == r)[:, None], 2.0 * v, 1.0)
            w_d = 0.5 * wd * L * jac / pop.r_d_kpc                                    # weights of the integral over d / r_d

            # alpha in [0, pi], split where rho is smallest (alpha -> pi) for the d close to r_obs
            width = np.minimum(1.0, 10.0 * np.abs(d - r) / np.sqrt(d * r) + 1e-9)    # (P, N_D)
            a_split = np.pi - width
            alpha = np.concatenate([0.5 * a_split[..., None] * (xa + 1.0),
                                    a_split[..., None] + 0.5 * width[..., None] * (xa + 1.0)], axis=-1)   # (P, N_D, 2 N_ALPHA)
            w_alpha = np.concatenate([0.5 * a_split[..., None] * wa, 0.5 * width[..., None] * wa], axis=-1)

            rho = np.sqrt(np.maximum(r**2 + d[..., None]**2 + 2.0 * r * d[..., None] * np.cos(alpha), 1e-30))   # (P, N_D, 2 N_ALPHA)
            with np.errstate(divide="ignore"):
                suppress = 1.0 / (1.0 + (d_h_grid[i, j][ih][:, None] * tgw[i, j]) / (d * tau_em_grid[i, j]))     # (P, N_D)
            integrand = np.exp(-rho / pop.r_d_kpc) * suppress[..., None]                 # (P, N_D, 2 N_ALPHA)
            np.add.at(S[i, j], ih, np.einsum("pda,pd,pda->p", integrand, w_d, w_alpha))
    return S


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

    # distance limits WITHOUT t_lambda: the kinetic-mixing suppression is applied inside the spatial integral instead
    lim = clouds.distance_limits(h, pop.age_min, pop.age_max, fgw_dot_max=fgw_dot_max)
    d_h_tilde = np.where(valid[:, :, None], lim["d_h"], 0.0) / pop.r_d_kpc

    dn_dlogh = []
    for tau_i in tau_values:
        S = spatial_integral_kinetic_mixing(pop, clouds, lim, tau_i)          # (n_M, n_chi, n_h)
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
