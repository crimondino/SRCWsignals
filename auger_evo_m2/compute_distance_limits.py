"""
Distance integration limits of the volume integral on a (M, chi, h) grid.
Units: distances in kpc, times in seconds, fgw_dot in Hz/s.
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

from bh_population import R_D_KPC_DEFAULT
from constants import c_kpc_s
from t_lambda_vector import Mc_eps_full


# %% Limits
def _roots(tau_th, tgw, tsr, d_h):
    """d_-, d_+ [kpc] for the age threshold tau_th; NaN where the roots are not real."""
    b = c_kpc_s * (tau_th + tgw - tsr)
    disc = b * b - 4.0 * c_kpc_s * tgw * d_h
    real = (disc >= 0.0) & (b > 0.0)
    d_plus = 0.5 * (b + np.sqrt(np.where(real, disc, 0.0)))
    d_minus = c_kpc_s * tgw * d_h / np.where(real, d_plus, 1.0)       # product of the roots; avoids cancellation
    return np.where(real, d_minus, np.nan), np.where(real, d_plus, np.nan)


def _roots_em(tau_th, tgw, tsr, d_h, tau_em):
    """
    As _roots, for a cloud with GW and electromagnetic emission: d_-, d_+ [kpc] with tsr + t(d) + d / c = tau_th, where
    t(d) = tau_em ln[1 + (d_h / d - 1) tgw / (tgw + tau_em)] is the time after saturation at which F(t) = d_h / d.
    All the arguments but tau_th are 1D arrays of the same length, with finite tau_em; NaN where there are no roots.

    g(d) = tsr + t(d) + d / c - tau_th has a single minimum, at d_star, and the two roots are found by bisection on its
    two sides: d_- above d_h / F(tau_th - tsr), where g = d / c > 0, and d_+ below c (tau_th - tsr - t(inf)).
    """
    T = tau_th - tsr

    def g(d):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return tau_em * np.log1p((d_h / d - 1.0) * (tgw / (tgw + tau_em))) + d / c_kpc_s - T

    K = d_h * tgw / tau_em
    d_star = 2.0 * c_kpc_s * tgw * d_h / (K + np.sqrt(K * K + 4.0 * c_kpc_s * tgw * d_h))
    real = (T > 0.0) & (g(d_star) <= 0.0)

    def bisect(lo, hi, below_root):
        for _ in range(100):                       # bisection in log d
            mid = np.sqrt(lo) * np.sqrt(hi)
            left = below_root(g(mid))
            lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
        return np.sqrt(lo) * np.sqrt(hi)

    # a root much smaller than d_star (a cloud that has decayed by many orders of magnitude) is returned as ~0
    d_lo = np.maximum(d_h * Mc_eps_full(np.maximum(T, 0.0), tgw, tau_em), 1e-30 * d_star)
    d_minus = bisect(np.minimum(d_lo, d_star), d_star, lambda v: v > 0.0)
    d_hi = np.maximum(c_kpc_s * (T + tau_em * np.log1p(tgw / tau_em)), d_star)
    d_plus = bisect(d_star, d_hi, lambda v: v <= 0.0)
    return np.where(real, d_minus, np.nan), np.where(real, d_plus, np.nan)


def _age_roots(tau_th, tgw, tsr, d_h, tau_em):
    """d_-, d_+ [kpc] for the age threshold tau_th, with the shape of d_h; tau_em is None or has that shape, and is inf
    where there is GW emission alone."""
    d_minus, d_plus = _roots(tau_th, tgw, tsr, d_h)
    if tau_em is None:
        return d_minus, d_plus
    em = np.isfinite(tau_em)
    if em.any():
        d_minus, d_plus = (np.array(np.broadcast_to(x, d_h.shape)) for x in (d_minus, d_plus))
        d_minus[em], d_plus[em] = _roots_em(tau_th, *(np.broadcast_to(x, d_h.shape)[em] for x in (tgw, tsr, d_h)),
                                            tau_em[em])
    return d_minus, d_plus


def _select(x, idx, grid):
    """None stays None, scalars stay scalars, (n_M, n_chi) arrays are restricted to the (M, chi) pairs with
    flat indices idx (no copy if all pairs are used), giving (n_valid, 1)."""
    if x is None:
        return None
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        return x
    if x.shape != grid:
        raise ValueError(f"expected a scalar or an array with shape (n_M, n_chi) = {grid}, got shape {x.shape}")
    x = x.reshape(-1)
    if len(idx) < x.size:
        x = x[idx]
    return x[:, None]


def _scatter(values, idx, n_pairs, shape, fill):
    """Inverse of _select: (n_valid, ...) values on the full grid, filled with fill at the other pairs."""
    if len(idx) == n_pairs:
        return values.reshape(shape + values.shape[1:])
    full = np.full((n_pairs,) + values.shape[1:], fill, dtype=float)
    full[idx] = values
    return full.reshape(shape + values.shape[1:])


def compute_distance_limits(hrd, tgw, tsr, h, tau_min, tau_max, valid=None, tsr_next=None, t_lambda=None,
                            fgw_dot=None, fgw_dot_max=None, r_c_kpc=R_D_KPC_DEFAULT, tau_em=None):
    """
    Distance intervals with support on the (M, chi, h) grid.

    The cloud mass after saturation is M_c(t) = M_c(0) / F(t), so that a BH at the distance d gives the strain h at the
    time t(d) after saturation at which F(t) = d_h / d. F(t) = 1 + t / tgw for GW emission alone (tau_em None or inf)
    and F(t) = exp(t / tau_em) + (tau_em / tgw) (exp(t / tau_em) - 1) with electromagnetic emission as well, with the
    decay time tau_em [s] (a scalar or an (n_M, n_chi) array; NaN is treated as inf). fgw_dot is the spin-up rate at
    saturation from GW emission alone. F(t) enters all the limits: the time of the next level or t_lambda (d_min), the
    spin-up rate (d_max) and the ages of the formation window.
    """
    if not 0.0 <= tau_min < tau_max:
        raise ValueError(f"need 0 <= tau_min < tau_max, got tau_min={tau_min}, tau_max={tau_max}")
    if fgw_dot_max is not None and fgw_dot is None:
        raise ValueError("fgw_dot is needed to apply fgw_dot_max")

    # everything is computed on the valid (M, chi) pairs only, with shape (n_valid, n_h), and put back on the grid at the end
    hrd = np.asarray(hrd, dtype=float)
    grid = hrd.shape
    valid = np.ones(grid, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    n_pairs, idx = valid.size, np.flatnonzero(valid)
    hrd, tgw, tsr = (_select(x, idx, grid) for x in (hrd, tgw, tsr))
    h = np.asarray(h, dtype=float)[None, :]
    tsr_next, t_lambda, fgw_dot, tau_em = (_select(x, idx, grid) for x in (tsr_next, t_lambda, fgw_dot, tau_em))

    d_h = r_c_kpc * hrd / h

    if tau_em is not None:                          # with the shape of d_h; inf where there is GW emission alone
        tau_em = np.broadcast_to(np.where(np.isnan(tau_em), np.inf, tau_em), d_h.shape)
        em = np.isfinite(tau_em)
        tau_finite = np.where(em, tau_em, 1.0)      # placeholder where it is not used

    # bounds from the age at emission
    t_cut = np.inf
    if tsr_next is not None:
        t_cut = np.minimum(t_cut, tsr_next - tsr)
    if t_lambda is not None:
        t_cut = np.minimum(t_cut, t_lambda)
    t_cut = np.maximum(t_cut, 0.0)
    d_min = d_h / (1.0 + t_cut / tgw)                               # d_h / F(t_cut), 0 for an infinite t_cut
    if tau_em is not None:
        d_min = np.where(em, d_h * Mc_eps_full(t_cut, tgw, tau_finite), d_min)

    d_max = d_h
    if fgw_dot_max is not None and np.isfinite(fgw_dot_max):
        has_rate = fgw_dot > 0.0                                      # no bound where the frequency does not spin up
        q = fgw_dot_max / np.where(has_rate, fgw_dot, np.inf)
        ratio = np.sqrt(q)                                            # largest d / d_h allowed by the spin-up rate
        if tau_em is not None:                                        # root of x^2 + x tgw / tau_em = q, x = d / d_h
            k = tgw / tau_finite
            with np.errstate(invalid="ignore"):
                ratio = np.where(em, 2.0 * q / (k + np.sqrt(k * k + 4.0 * q)), ratio)
        d_max = d_h * np.where(has_rate, np.minimum(1.0, ratio), 1.0)

    # bounds from the formation window of the population
    dm_max, dp_max = _age_roots(tau_max, tgw, tsr, d_h, tau_em)
    lo = [np.maximum(d_min, dm_max), np.full(d_h.shape, np.nan)]
    hi = [np.minimum(d_max, dp_max), np.full(d_h.shape, np.nan)]
    if tau_min > 0.0:
        dm_min, dp_min = _age_roots(tau_min, tgw, tsr, d_h, tau_em)
        two = np.isfinite(dm_min)
        hi[0] = np.minimum(d_max, np.where(two, dm_min, dp_max))
        lo[1] = np.where(two, np.maximum(d_min, dp_min), np.nan)
        hi[1] = np.where(two, np.minimum(d_max, dp_max), np.nan)

    lo, hi = np.stack(lo, axis=-1), np.stack(hi, axis=-1)
    support = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)

    put = lambda values, fill: _scatter(values, idx, n_pairs, grid, fill)
    return dict(d_lo=put(np.where(support, lo, 0.0), 0.0), d_hi=put(np.where(support, hi, 0.0), 0.0),
                d_min=put(np.broadcast_to(d_min, d_h.shape), np.nan),
                d_max=put(np.broadcast_to(d_max, d_h.shape), np.nan), d_h=put(d_h, np.nan))


# %% Example
if __name__ == "__main__":
    from bh_population import DiskBHPopulation
    from compute_superrad import compute_superrad
    from constants import Gyr_s

    pop = DiskBHPopulation(age_min=8.0 * Gyr_s, age_max=10.0 * Gyr_s)
    M_mid = np.linspace(8.0, 18.0, 6)
    chi_mid = np.linspace(0.3, 0.9, 4)
    h = np.logspace(-26, -23, 4)
    sr = compute_superrad(1, M_mid, chi_mid, 8e-13, spin=1)
    lim = compute_distance_limits(sr["hrd"], sr["tgw"], sr["tsr"], h, pop.age_min, pop.age_max, valid=sr["valid"],
                                  tsr_next=sr["tsr_next"], fgw_dot=sr["fgw_dot"], fgw_dot_max=2e-12)
    print("grid (M, chi, h):", lim["d_lo"].shape[:3], "| intervals with support:", int((lim["d_hi"] > lim["d_lo"]).sum()))
    k = (3, 2)
    for ih, hv in enumerate(h):
        print(f"  M={M_mid[k[0]]:.1f}, chi={chi_mid[k[1]]:.2f}, h={hv:.0e}: d in [{lim['d_lo'][k + (ih, 0)]:.3e}, {lim['d_hi'][k + (ih, 0)]:.3e}] kpc "
              f"(d_min={lim['d_min'][k + (ih,)]:.2e}, d_max={lim['d_max'][k + (ih,)]:.2e}, d_h={lim['d_h'][k + (ih,)]:.2e})")

# %%
