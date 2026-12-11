"""
2D distribution of the CW signals from a population of BHs with superradiance clouds in strain and frequency,
in the limit of no non-gravitational coupling (t_lambda = infinity):

    dn_h / (dlog h dnu) = x_disk N_BH / pi  int dM dchi  f_chi f_tau f_M  d_h c tau_GW / nu_0
                          int dd  1 / (1 - Delta_BH - Delta_c(t)) int dalpha exp(-rho)  f_v^sym(v_los(t)),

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

from constants import c_kms, hbar_eV_s, r_obs_kpc, v_phi_obs_kms

N_FREQ = 50     # number of frequencies of the grid
N_D = 16        # Gauss-Legendre nodes of the integral over the distance, per piece of a distance interval
D_RATIO = 3.0   # a distance interval is split at the Galactic centre and at the distances r_obs * D_RATIO^k
N_ALPHA = 32    # Gauss-Legendre nodes of each of the two pieces of the integral over the angle alpha in [0, pi]
_CHUNK = 32     # (h, interval) pairs of a cloud that are processed at once, to bound the memory


# %% Frequency range
def _clipped_distances(pop, lim):
    """The distance intervals [d_lo, d_hi] of `lim` clipped to the range of distances of the 1D spatial integral
    (no contribution from outside of it), each with shape (n_M, n_chi, n_h, 2)."""
    d_min, d_max = pop.spatial_distance_range_kpc
    return np.clip(lim["d_lo"], d_min, d_max), np.clip(lim["d_hi"], d_min, d_max)


def frequency_range(pop, clouds, lim):
    """
    (f_min, f_max) [Hz]: the range of GW frequencies in which the signals of the clouds are located, from the distance
    intervals `lim` (the output of clouds.distance_limits) that contribute.
    """
    pop.check_grid(clouds)
    doppler_frac = (v_phi_obs_kms + 5.0 * pop.sigmav_kms) / c_kms
    d_a, d_b = _clipped_distances(pop, lim)
    support = (d_b > d_a) & clouds.valid[:, :, None, None]
    if not support.any():
        nu0 = clouds.mu_eV / (np.pi * hbar_eV_s)
        return nu0 * (1.0 - doppler_frac), nu0 * (1.0 + doppler_frac)

    f_static, f_dyn0, d_h = clouds.fgw_static[:, :, None, None], clouds.fgw_dyn0[:, :, None, None], lim["d_h"][..., None]
    f_lo = (f_static + f_dyn0 * d_b / d_h)[support].min()
    f_hi = (f_static + f_dyn0 * d_a / d_h)[support].max()
    return f_lo * (1.0 - doppler_frac), f_hi * (1.0 + doppler_frac)


# %% Spatial integral
def spatial_integral_velocity(pop, clouds, lim, freq, k=None):
    """
    Spatial integral with the velocity (frequency) spread, for every cloud, strain and frequency [1/Hz]:

        int dd/r_d  1 / (1 - Delta_BH - Delta_c(t)) / nu_0 * c  int_0^pi dalpha  exp(-rho/r_d)  f_v^sym(v_los(t)),

    over the distance intervals [d_lo, d_hi] of `lim` (the output of clouds.distance_limits), clipped to the range of distances of
    the 1D spatial integral (pop.spatial_distance_range_kpc), with d, alpha the
    observer-centred polar coordinates in the disk and rho the Galactocentric radius. The GW frequency emitted by the cloud
    at the distance d is nu_e = fgw_static + fgw_dyn0 d / d_h (nu_0 (1 - Delta_BH) is fgw_static and
    -nu_0 Delta_c(t) the fgw_dyn part), because the cloud mass decays as M_c(t) / M_c(0) = d / d_h
    (d_h / d = 1 + t / tau_GW); the velocity is v_los = c (nu / nu_e - 1) and c / nu_e is the Jacobian of the
    delta function in the frequency. The mass, spin and age pdfs, tau_GW, d_h and the normalization are not included.

    With k, the integrand is multiplied by the weight 1 / (1 + k d / r_d) (k in units of 1/r_d; 0 for no weight), the
    time spent per unit distance relative to GW-only depletion, e.g. k = tau_GW / (tau_SG d_h / r_d) for the Auger-balanced
    m = 2 level (Eq. B20). The frequency mapping nu_e(d) is unchanged, since h fixes M_c / M_c(0) = d / d_h whatever depletes the cloud.

    freq : (n_f,) frequencies [Hz]
    k    : optional (n_M, n_chi, n_h) array (or scalar) of the distance weight; None (the default) for no weight
    Returns an array with shape (n_M, n_chi, n_h, n_f); it is 0 at the invalid (M, chi) pairs.
    """
    freq = np.asarray(freq, dtype=float)
    d_lo, d_hi = _clipped_distances(pop, lim)
    d_h_grid = lim["d_h"]
    S = np.zeros(d_lo.shape[:3] + (len(freq),))
    k_w = None if k is None else np.broadcast_to(np.asarray(k, dtype=float), d_lo.shape[:3])
    xd, wd = np.polynomial.legendre.leggauss(N_D)
    xa, wa = np.polynomial.legendre.leggauss(N_ALPHA)
    v = 0.5 * (xd + 1.0)
    r = r_obs_kpc

    for i, j in np.argwhere(clouds.valid):
        i_h, i_int = np.nonzero(d_hi[i, j] > d_lo[i, j])                 # (h, interval) pairs with support
        a, b = d_lo[i, j][i_h, i_int], d_hi[i, j][i_h, i_int]
        if len(a) == 0:
            continue
        # The integrand is not smooth at the Galactic centre (d = r_obs, alpha = pi), where rho = 0, and it is
        # concentrated in d of the order of r_d, while the intervals can span many decades. Every interval is therefore split
        # at r_obs and at the distances r_obs * D_RATIO^k; the pieces that end at r_obs use d = r_obs +- L v^2 (v in [0, 1]),
        # which removes the non-smoothness (the same treatment as in precompute_disk_spatial_integral.py).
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
            if k_w is not None:
                w_d = w_d / (1.0 + k_w[i, j][ih][:, None] * d / pop.r_d_kpc)

            # alpha in [0, pi], split where rho is smallest (alpha -> pi) for the d close to r_obs
            width = np.minimum(1.0, 10.0 * np.abs(d - r) / np.sqrt(d * r) + 1e-9)    # (P, N_D)
            a_split = np.pi - width
            alpha = np.concatenate([0.5 * a_split[..., None] * (xa + 1.0),
                                    a_split[..., None] + 0.5 * width[..., None] * (xa + 1.0)], axis=-1)   # (P, N_D, 2 N_ALPHA)
            w_alpha = np.concatenate([0.5 * a_split[..., None] * wa, 0.5 * width[..., None] * wa], axis=-1)

            f_e = clouds.fgw_static[i, j] + clouds.fgw_dyn0[i, j] * d / d_h_grid[i, j][ih][:, None]
            rho = np.sqrt(np.maximum(r**2 + d[..., None]**2 + 2.0 * r * d[..., None] * np.cos(alpha), 1e-30))   # (P, N_D, 2 N_ALPHA)
            v_los = c_kms * (freq / f_e[:, :, None, None] - 1.0)       # (P, N_D, 1, n_f)
            pdf = pop.los_velocity_pdf_sym(v_los, rho[..., None], alpha[..., None])
            integrand = np.exp(-rho / pop.r_d_kpc)[..., None] * (c_kms / f_e)[:, :, None, None] * pdf
            np.add.at(S[i, j], ih, np.einsum("pdaf,pd,pda->pf", integrand, w_d, w_alpha))
    return S


# %% 2D distribution
def strain_freq_distribution(pop, clouds, h, fgw_dot_max=None):
    """
    2D distribution dn / (dlog h dnu) [1/Hz] of the signals of a populated SuperRadCloudPop `clouds` from the BH population
    `pop` (a DiskBHPopulation), at the strains h and the frequencies of a grid of N_FREQ equally spaced values over
    frequency_range (the range of the frequencies of the signals that contribute). Returns (dn_dlogh_dnu, freq), with dn_dlogh_dnu of shape (n_h, N_FREQ) and freq the (N_FREQ,) grid [Hz].

    h            : (n_h,) strains
    fgw_dot_max  : optional maximum spin-up rate allowed by the search [Hz/s].

    The integral over the frequency of dn / (dlog h dnu) is the 1D distribution dn / dlog h of strain_distribution
    (at zero coupling), as long as the grid resolves the frequency spread of the signals.
    """
    h = np.asarray(h, dtype=float)
    lim = clouds.distance_limits(h, pop.age_min, pop.age_max, fgw_dot_max=fgw_dot_max)
    f_min, f_max = frequency_range(pop, clouds, lim)
    freq = np.linspace(f_min, f_max, N_FREQ)
    S = spatial_integral_velocity(pop, clouds, lim, freq)          # (n_M, n_chi, n_h, n_f)

    # entries at invalid (M, chi) pairs are placeholders: keep them out of the products
    valid = clouds.valid
    tgw = np.where(valid, clouds.tgw, 0.0)[:, :, None]
    d_h_tilde = np.where(valid[:, :, None], lim["d_h"], 0.0) / pop.r_d_kpc

    # M, chi and age pdfs inside the integral over M and chi (the age pdf is flat, so it is evaluated at the
    # midpoint of the age range; a pdf that depends on the age would have to go inside the spatial integral)
    age = 0.5 * (pop.age_min + pop.age_max)
    weights = pop.mass_spin_weights(clouds) * pop.age_pdf(age)

    dn_dlogh_dnu = pop.n_total / np.pi * np.einsum("ijh,ijhf->hf", weights[:, :, None] * d_h_tilde * tgw, S)
    return dn_dlogh_dnu, freq


# %% Mass scan
def _mass_worker(args):
    from superrad_cloud_pop import SuperRadCloudPop
    pop, m, spin, mu_eV, M_edges, chi_edges, h, fgw_dot_max = args
    clouds = SuperRadCloudPop(m, mu_eV, spin, M_edges, chi_edges).populate()
    return strain_freq_distribution(pop, clouds, h, fgw_dot_max=fgw_dot_max)


def strain_freq_distribution_scan(pop, m, spin, mu_values, M_edges, chi_edges, h, fgw_dot_max=None, n_workers=None):
    """
    strain_freq_distribution for several boson masses mu_values [eV], computed in parallel over the masses (one process per
    mass, at most n_workers; default: one per mass up to the number of CPUs). The clouds of each mass are created and populated
    in its process, on the grid with cell edges M_edges and chi_edges. fgw_dot_max is None, a single value or a list with one value
    per mass. Returns a list with the (dn_dlogh_dnu, freq) of each mass.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor

    mu_values = list(mu_values)
    fdot = list(fgw_dot_max) if np.ndim(fgw_dot_max) == 1 else [fgw_dot_max] * len(mu_values)
    if len(fdot) != len(mu_values):
        raise ValueError("fgw_dot_max must be None, a single value or a list with one value per mass")
    jobs = [(pop, m, spin, mu, M_edges, chi_edges, h, f) for mu, f in zip(mu_values, fdot)]
    with ProcessPoolExecutor(max_workers=n_workers or min(len(jobs), os.cpu_count())) as pool:
        return list(pool.map(_mass_worker, jobs))


# %% Save and load
def save_distribution(path, dn_dlogh_dnu, freq, pop, m, spin, mu_eV, M_edges, chi_edges, h, fgw_dot_max=None):
    """
    Save a 2D distribution (the output of strain_freq_distribution) in the .npz file `path`, together with everything that
    defines it: the boson mass mu_eV [eV], spin and level m, the edges of the (M, chi) cells, the strains h, fgw_dot_max (NaN
    for None) and the parameters of the population `pop` (as pop_<name>).
    """
    np.savez(path, dn_dlogh_dnu=dn_dlogh_dnu, freq=freq, h=h, mu_eV=mu_eV, spin=spin, m=m, M_edges=M_edges, chi_edges=chi_edges,
             fgw_dot_max=np.nan if fgw_dot_max is None else fgw_dot_max, **{f"pop_{k}": v for k, v in pop.parameters.items()})


def load_distribution(path):
    """The dictionary of the arrays saved by save_distribution (scalars as numbers, fgw_dot_max None if it was not set)."""
    with np.load(path) as f:
        out = {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}
    if np.isnan(out["fgw_dot_max"]):
        out["fgw_dot_max"] = None
    return out


# %% Example
if __name__ == "__main__":
    from bh_population import DiskBHPopulation
    from superrad_cloud_pop import SuperRadCloudPop
    from strain_distribution import strain_distribution

    pop = DiskBHPopulation()
    clouds = SuperRadCloudPop(1, 4e-13, 0, np.geomspace(pop.m_min, pop.m_max, 16), np.linspace(pop.chi_min, pop.chi_max, 11)).populate()
    h = np.logspace(-27, -24, 7)
    dn_dlogh_dnu, freq = strain_freq_distribution(pop, clouds, h, fgw_dot_max=2e-12)
    dn_dlogh, nu0 = strain_distribution(pop, clouds, h, fgw_dot_max=2e-12)
    print(clouds.summary())
    print(f"nu0 = {nu0:.4f} Hz, frequency grid [{freq[0]:.4f}, {freq[-1]:.4f}] Hz ({len(freq)} points)")
    for hv, row, ref in zip(h, dn_dlogh_dnu, dn_dlogh):
        print(f"  h = {hv:.1e}: peak dn/(dlog h dnu) = {row.max():.4e} /Hz, int dnu = {np.trapezoid(row, freq):.4e}, 1D dn/dlog h = {ref:.4e}")
