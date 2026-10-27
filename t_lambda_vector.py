"""
Maximum time t_lambda after saturation allowed by the kinetic-mixing coupling epsilon of a vector (dark photon) cloud.

The coupling only matters where the electric field of the cloud is strong enough for photon-assisted Schwinger pair
production to be faster than the growth of the cloud: Gamma_pair / (alpha mu) >= 1. Where it is not, t_lambda is
infinite. Where it is, t_lambda is the time given by the evolution above for the m = 1 level, and zero for the m = 2
level (the cloud is disrupted and there are no signals).

Units: BH masses in Msun, times in seconds; natural units (eV) for the pair production.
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

import numpy as np

from constants import G_cgs, M_sun, M_sun_eV, alpha_em, c_cgs, e_charge, hbar_eV_s, m_electron_eV

ALPHA_FIT_MAX = 0.5          # the fit of F(alpha) is valid up to about this alpha
eps_tol = 0.01               # tolerance on the validity of the GW-driven evolution of the cloud, which sets t_lambda


# %% Cloud mass evolution
def F_alpha(alpha):
    """Kinetic-mixing electromagnetic emission efficiency (fit valid for alpha <~ 0.5)."""
    return 0.131 * alpha - 0.188 * alpha**2


def tau_em(alpha, t_M, eps):
    """tau_EM = Mc / L_EM = M / (eps^2 F(alpha)) [s]; t_M = G M / c^3 of the initial BH [s]."""
    return t_M / (eps**2 * F_alpha(alpha))


def Mc_eps0(t, tgw, Mc_sat=1.0):
    """Cloud mass at the time t after saturation without kinetic mixing (only GW emission)."""
    return Mc_sat / (1.0 + np.asarray(t, dtype=float) / tgw)


def Mc_eps_full(t, tgw, tau_em, Mc_sat=1.0):
    """Cloud mass at the time t after saturation with GW and electromagnetic emission (written with e^(-t/tau_EM) and
    expm1 for numerical stability)."""
    t = np.asarray(t, dtype=float)
    return Mc_sat * tgw * np.exp(-t / tau_em) / (tgw - tau_em * np.expm1(-t / tau_em))


# %% Pair production
def Efield_fn(epsilon, alpha, mu, Nocc):
    """Electric field [eV^2] of the superradiance cloud (mu in eV, Nocc the number of bosons in the cloud)."""
    return 1.0 / np.sqrt(np.pi) * epsilon * alpha**1.5 * mu**2 * np.sqrt(Nocc)


def Gamma_pair_fn(epsilon, mu, alpha, Nocc):
    """Pair production rate [eV] from photon-assisted Schwinger production."""
    E_field = Efield_fn(epsilon, alpha, mu, Nocc)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        exp_factor = 4.0 * m_electron_eV**6 * mu**2 / (e_charge * E_field)**4
        return alpha_em / (2.0 * np.pi) * e_charge * E_field / m_electron_eV * np.exp(-exp_factor)


# %% Threshold time
def _threshold_ratio(r, tol):
    """x = t_lambda / tau_GW for r = tau_EM / tau_GW (array; inf gives inf): the root of
    Mc_eps0(x) = (1 + tol) Mc_eps_full(x) for tau_GW = 1."""
    r = np.asarray(r, dtype=float)
    out = np.full(r.shape, np.inf)
    ok = np.isfinite(r) & (r > 0)
    if not ok.any():
        return out
    rr = r[ok]

    def g(x):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return Mc_eps0(x, 1.0) - (1.0 + tol) * Mc_eps_full(x, 1.0, rr)

    # both clouds start at Mc_sat, so g(0) = -tol < 0, and g turns positive once the electromagnetic emission has made
    # the cloud lighter by more than tol: for tol r <~ 1 the root is close to x = tol r, which is where the search of
    # the bracket starts; the ends are moved until they have g < 0 and g >= 0
    lo, hi = 1e-3 * tol * rr, 2.0 * tol * rr
    for _ in range(40):
        bad = g(lo) >= 0
        if not bad.any():
            break
        lo = np.where(bad, lo * 1e-3, lo)
    for _ in range(400):
        bad = g(hi) < 0
        if not bad.any():
            break
        hi = np.where(bad, hi * 2.0, hi)
    for _ in range(100):                           # bisection in log x
        mid = np.sqrt(lo * hi)
        neg = g(mid) < 0
        lo, hi = np.where(neg, mid, lo), np.where(neg, hi, mid)
    out[ok] = np.sqrt(lo * hi)
    return out


def t_lambda_vector(clouds, eps):
    """
    t_lambda [s] for the kinetic-mixing couplings eps (scalar or 1D array) on the (M, chi) grid of a populated
    SuperRadCloudPop `clouds` of a vector boson in the m = 1 or m = 2 level. Returns an array with shape (n_M, n_chi) for a
    scalar eps, or (n_eps, n_M, n_chi) for an array of couplings (the shape that strain_distribution takes for t_lambda).

    The coupling is effective where the pair production rate of the cloud exceeds alpha mu (Gamma_pair / (alpha mu) >= 1),
    which depends on the BH mass and spin through the cloud mass at saturation, Mc0. Where it is not, t_lambda is infinite.
    Where it is, t_lambda is, for the m = 1 level, the time at which the GW-driven evolution of the cloud (with the
    tolerance eps_tol) stops being valid because of the electromagnetic emission, and zero for the m = 2 level.
    It is infinite for eps = 0, and NaN at the (M, chi) pairs without a cloud and, for m = 1, where F(alpha) is not positive
    (alpha >~ 0.7), where the fit does not apply; a warning is issued if alpha is above the range of validity of the fit for
    any of the clouds.
    """
    if clouds.spin != 1:
        raise ValueError("t_lambda_vector is for vector bosons (spin = 1)")
    eps_arr = np.asarray(eps, dtype=float)
    if np.any(eps_arr < 0):
        raise ValueError("eps must not be negative")

    mu = clouds.mu_eV
    t_M = G_cgs * clouds.M_mid * M_sun / c_cgs**3                  # G M / c^3 of the initial BH [s], (n_M,)
    alpha = (t_M * mu / hbar_eV_s)[:, None]                        # (n_M, 1)
    eps_b = eps_arr.reshape(eps_arr.shape + (1, 1))                # (..., 1, 1)
    valid = clouds.valid

    # where the pair production is fast enough for the coupling to matter
    Nocc = np.where(valid, clouds.Mc0, 0.0) * M_sun_eV / mu      # number of bosons in the cloud, (n_M, n_chi)
    effective = Gamma_pair_fn(eps_b, mu, alpha, Nocc) / (alpha * mu) >= 1.0      # (..., n_M, n_chi)

    if clouds.m == 2:
        t_lam = np.where(effective, 0.0, np.inf)
    else:
        if np.any(alpha[valid.any(axis=1), 0] > ALPHA_FIT_MAX):
            warnings.warn(f"alpha > {ALPHA_FIT_MAX} for some of the clouds, outside the range of validity of the "
                          f"kinetic-mixing fit", stacklevel=2)
        F = F_alpha(alpha)                                          # (n_M, 1)
        tgw = np.where(valid, clouds.tgw, np.nan)                   # (n_M, n_chi)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (t_M[:, None] / (eps_b**2 * F)) / tgw               # tau_EM / tau_GW, (..., n_M, n_chi)
            r = np.where(F > 0, r, np.nan)
            t_em = tgw * _threshold_ratio(np.where(np.isnan(r), 0.0, r), eps_tol)
        t_lam = np.where(np.isnan(r), np.nan, np.where(effective, t_em, np.inf))
    return np.where(valid, t_lam, np.nan)


# %% Example
if __name__ == "__main__":
    from superrad_cloud_pop import SuperRadCloudPop

    M_edges = np.geomspace(3.0, 30.0, 11)
    chi_edges = np.linspace(0.0, 1.0, 9)
    clouds = SuperRadCloudPop(1, 8e-13, 1, M_edges, chi_edges).populate()
    eps = np.logspace(-9, -6, 4)
    t_lam = t_lambda_vector(clouds, eps)
    print(clouds.summary())
    print("t_lambda shape:", t_lam.shape)
    i, j = 5, 4
    print(f"M = {clouds.M_mid[i]:.2f} Msun, chi = {clouds.chi_mid[j]:.3f}, tau_GW = {clouds.tgw[i, j]:.3e} s:")
    for e, t in zip(eps, t_lam[:, i, j]):
        print(f"   eps = {e:.0e}: t_lambda = {t:.3e} s")

# %%
