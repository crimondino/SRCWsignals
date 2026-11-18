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


# %% Limits
def _roots(tau_th, tgw, tsr, d_h):
    """d_-, d_+ [kpc] for the age threshold tau_th; NaN where the roots are not real."""
    b = c_kpc_s * (tau_th + tgw - tsr)
    disc = b * b - 4.0 * c_kpc_s * tgw * d_h
    real = (disc >= 0.0) & (b > 0.0)
    d_plus = 0.5 * (b + np.sqrt(np.where(real, disc, 0.0)))
    d_minus = c_kpc_s * tgw * d_h / np.where(real, d_plus, 1.0)       # product of the roots; avoids cancellation
    return np.where(real, d_minus, np.nan), np.where(real, d_plus, np.nan)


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
                            fgw_dot=None, fgw_dot_max=None, r_c_kpc=R_D_KPC_DEFAULT):
    """
    Distance intervals with support on the (M, chi, h) grid.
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
    tsr_next, t_lambda, fgw_dot = (_select(x, idx, grid) for x in (tsr_next, t_lambda, fgw_dot))

    d_h = r_c_kpc * hrd / h

    # bounds from the age at emission
    t_cut = np.inf
    if tsr_next is not None:
        t_cut = np.minimum(t_cut, tsr_next - tsr)
    if t_lambda is not None:
        t_cut = np.minimum(t_cut, t_lambda)
    d_min = d_h / (1.0 + np.maximum(t_cut, 0.0) / tgw)              # 0 for an infinite t_cut

    d_max = d_h
    if fgw_dot_max is not None and np.isfinite(fgw_dot_max):
        has_rate = fgw_dot > 0.0                                      # no bound where the frequency does not spin up
        ratio = np.sqrt(fgw_dot_max / np.where(has_rate, fgw_dot, np.inf))
        d_max = d_h * np.where(has_rate, np.minimum(1.0, ratio), 1.0)

    # bounds from the formation window of the population
    dm_max, dp_max = _roots(tau_max, tgw, tsr, d_h)
    lo = [np.maximum(d_min, dm_max), np.full(d_h.shape, np.nan)]
    hi = [np.minimum(d_max, dp_max), np.full(d_h.shape, np.nan)]
    if tau_min > 0.0:
        dm_min, dp_min = _roots(tau_min, tgw, tsr, d_h)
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
