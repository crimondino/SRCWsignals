"""
1D strain distribution dn/dlog h, and 2D strain-frequency distribution dn/(dlog h dnu), of the CW signals from the 2122
(m = 2) level of a vector boson in its self-gravity ("Auger") balanced phase with the 3233 level. In the monochromatic
approximation (Eq. 74 of CW_superradiance_limits-draft-11-12-26.pdf, with App. B 1; Eq. B20 of the earlier notes):

    dn_h / (dlog h dnu) = delta(nu - nu0) x_disk N_BH / pi  int dM dchi  df_chi/dchi df_M/dM  d_h_tilde tau_GW
                          int_{d0_tilde}^{d1_tilde} dd_tilde  f_tau|_tau_bar / (1 + (tau_GW / tau_SG) d_tilde / d_h_tilde)
                          int_0^pi dalpha  exp(-rho_tilde),

i.e. 1 / F_dot(t_bar) = tau_GW / (1 + tau_GW d / (tau_SG d_h)), with F_dot = 1/tau_GW + 1/(tau_SG F) (Eq. B4). The pieces:

1. Rates of the 2122-3233 system at the BH after 2122 saturation (Eqs. 18, 19): Auger absorption 2122 + 2122 -> 3233 + BH,
   Auger emission 3233 + 3233 -> 2122 + infinity (leading-order Newtonian coefficients) and the SuperRad (relativistic)
   superradiance rate of 3233.
2. Balance timescales on the (M, chi) grid (compute_auger_m2): tau_SG = 4 Gamma_em / [3 (Gamma_abs N_s)^2] (Eq. 30), the onset
   of balance tau_b = tau_SR + ln(1 + N_3^eq) / (Gamma_abs N_s^2) (Eqs. 28, 29) and its end, Gamma_abs N^2 = Gamma_SR^3233
   (the condition behind Eq. 33), as y_end = M_c(t_end) / M_c^s.
3. Time evolution in balance (Eqs. B4-B6): t_bar(y) and F_dot(y), with y = d / d_h = M_c / M_c^s = 1 / F.
4. Distance limits (Eqs. 60-63, B7): the BH-age window with tau_bar = tau_b + t_bar + d / c, the end of balance (d >= y_end d_h)
   and the spin-up cut y^2 / tau_GW + y^3 / tau_SG <= fdot_max / (f0 Delta_c^s).
5. Spatial integral with the weight 1 / (1 + k d_tilde), k = tau_GW / (tau_SG d_h_tilde), from the tabulated angular
   integral g = dH/dd_tilde of DiskBHPopulation (spatial_integral_weighted); the 2D distribution (Eq. 73) uses
   strain_freq_distribution.spatial_integral_velocity(..., k=k) instead.
6. The distributions (strain_distribution_auger, strain_freq_distribution_auger) and N(>h).
7. Finite kinetic mixing eps (strain_distribution_auger_kinetic_mixing): the 2122 clouds whose pair-production rate at
   saturation exceeds alpha mu are disrupted and give no signals (pair_disrupted_m2: the m = 2 condition of
   t_lambda_vector, with alpha of the BH after the 2122 cloud has grown); the other clouds are unchanged.

The 2122 clouds come either from a plain SuperRadCloudPop(m=2, spin=1), grown from the BH birth values, or from
SuperRadCloudPopM1First, grown from the BH after 1011 saturation with the times counted from the BH birth (the setup of
Sec. II B of the draft). compute_auger_m2 handles both.

Choices (not fixed by the draft): tau_b includes the Auger delay after saturation, the cloud mass at tau_b is taken to be
M_c^s (the short GW-only stretch before balance, Table III row 3, is neglected), the latest emission time is the end of
balance, the age pdf is flat (evaluated at the midpoint of the age range), and cells without a balanced phase
(y_end >= 1 or non-finite rates) do not contribute.

This module collects the code of strain_distribution_auger_m2.ipynb (2122 after 1011; formerly
strain_distribution_auger_m2_m1first.ipynb), strain_freq_distribution_auger_m2.ipynb and an earlier notebook with
2122 grown from the birth values (removed; it is in the git history), with unchanged numerics. The function docstrings keep the equation numbers of the
earlier notes (CW_superradiance_limits-09-12-26-notes.pdf): B12, B15, B19, B20, B21 there are Eqs. 32, 30, B5-B6, 74, B7
of the draft.

Units: BH masses in Msun, distances in kpc, times in seconds, frequencies in Hz, boson masses in eV.
"""

# %% Setup
import sys
from functools import lru_cache
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = next((p for p in (Path.cwd(), Path.cwd() / "auger_evo_m2", Path.cwd() / "dev" / "auger_evo_m2")
                  if (p / "strain_distribution_auger.py").exists()), Path.cwd())
# the modules this one imports (bh_population.py, compute_superrad.py, ...) are vendored copies in this same folder
# (sync_from_dev.sh), so that auger_evo_m2/ is self-contained
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np

from compute_distance_limits import _scatter, _select
from compute_superrad import (_cloud_quantities, _empty_grids, _get_boson, _get_m2_cloud_model, _m_next_growth_interpolator,
                              m_next_growth_time)
from constants import G_cgs, GMsun_over_c3_s, M_sun, M_sun_eV, c_cgs, c_kpc_s, eV_to_g, hbar_eV_s, r_obs_kpc
from strain_freq_distribution import N_FREQ, frequency_range, spatial_integral_velocity
from superrad_cloud_pop import _RESULTS, SuperRadCloudPop, _result
from t_lambda_vector import Gamma_pair_fn


# %% Search settings
def fgw_dot_max_of(nu0):
    """Maximum spin-up rate of the search [Hz/s]: 1e-12 below 800 Hz and 2e-12 above (as in the 2D scans)."""
    return 1e-12 if nu0 < 800.0 else 2e-12


# %% 1. Rates of the 2122-3233 system (Eqs. 18, 19)
AUGER_ABS_2122_3233 = 3.5e-2
AUGER_EM_3233_2122 = 5.6e-3
_PLANCK_MASS_G = np.sqrt(hbar_eV_s * eV_to_g * c_cgs**2 * c_cgs / G_cgs)


def occupation_scale(M):
    """G M^2 / (hbar c): the occupation number scale of a BH of mass M [Msun]."""
    return (np.asarray(M) * M_sun / _PLANCK_MASS_G)**2


def horizon_radius(chi):
    """Kerr horizon radius in units of G M / c^2."""
    return 1.0 + np.sqrt(1.0 - np.asarray(chi)**2)


def gamma_auger_abs(M, chi, alpha):
    """Auger absorption coefficient of 2122 + 2122 -> 3233 + BH [1/s]."""
    mu_s = alpha / (M * GMsun_over_c3_s)                         # boson mass as an angular frequency [1/s]
    return AUGER_ABS_2122_3233 * horizon_radius(chi) * mu_s * alpha**9 / occupation_scale(M)**2


def gamma_auger_em(M, alpha):
    """Auger emission coefficient of 3233 + 3233 -> 2122 + infinity [1/s] (independent of the BH spin at leading order)."""
    mu_s = alpha / (M * GMsun_over_c3_s)
    return AUGER_EM_3233_2122 * mu_s * alpha**4 / occupation_scale(M)**2


@lru_cache(maxsize=1)
def _vector_model_all_m():
    """SuperRad relativistic vector model that also loads the modes with m > 2 (slow to create: once per process)."""
    from superrad.rel_vec_cloud import RelVector
    model = RelVector(no_radiation=True)
    # the first relativistic m = 3 call loads data lazily (~15 s, once per process): pay it here
    model.omega_real(3, 0.36, 0.63, 0.0), model.omega_imag(3, 0.36, 0.63)
    return model


def gamma_sr_3233(M, chi, alpha):
    """Superradiance rate 2 Im(omega) of the 3233 level [1/s]; 0 where it is not superradiant, NaN where SuperRad has no
    frequency for a mode that the hydrogenic condition calls superradiant."""
    model = _vector_model_all_m()
    m, n = 3, 3
    horizon_freq = m * chi / (2.0 * horizon_radius(chi))           # G M m Omega_H / c^3
    omega = model.omega_real(m, alpha, chi, 0.0)
    if not np.isfinite(omega):
        return 0.0 if horizon_freq <= alpha * (1.0 - alpha**2 / (2 * n**2)) else np.nan
    if horizon_freq <= omega:
        return 0.0
    return 2.0 * max(model.omega_imag(m, alpha, chi), 0.0) / (M * GMsun_over_c3_s)


# %% 0. The 2122 clouds after the m = 1 level
_EXTRA = ("M1", "chi1", "tsr1", "m1_active", "M2", "chi2", "alpha2")


def compute_superrad_m2_after_m1(M_mid, chi_mid, mu_eV, r_c_kpc):
    """SuperRad quantities of the vector 2122 cloud grown from the BH after 1011 saturation, with the times counted from the BH
    birth (see the text above): the dictionary of compute_superrad_m2 plus the arrays of _EXTRA."""
    from superrad.matched_waveform import MatchedWaveform

    spin = 1
    _m_next_growth_interpolator(2, spin)      # fail here, not inside the loop that skips the clouds SuperRad cannot compute
    boson, m2_model = _get_boson(spin), _get_m2_cloud_model(spin)
    shape = (len(M_mid), len(chi_mid))
    out = _empty_grids(*shape)
    out["tsr_next"] = np.full(shape, np.inf)
    for key in ("M1", "chi1", "tsr1", "M2", "chi2", "alpha2"):
        out[key] = np.full(shape, np.nan)
    out["m1_active"] = np.zeros(shape, dtype=bool)

    for i, M in enumerate(M_mid):
        for j, chi in enumerate(chi_mid):
            # m = 1 step: the BH after 1011 saturation (the birth values where 1011 is not superradiant)
            M1, chi1, tsr1 = M, chi, 0.0
            try:
                wf1 = boson.make_waveform(M, chi, mu_eV, units="physical", evo_type="matched")
                if wf1.azimuthal_num() == 1:
                    M1, chi1, tsr1 = wf1._Mbh, wf1._abh, wf1.cloud_growth_time()
                    out["m1_active"][i, j] = True
            except ValueError:
                pass                                                # no superradiant level at birth
            out["M1"][i, j], out["chi1"][i, j], out["tsr1"][i, j] = M1, chi1, tsr1
            if not np.isfinite(tsr1):
                continue

            # m = 2 step from (M1, chi1)
            try:
                wf = MatchedWaveform(mu_eV, M1, chi1, m2_model, units="physical")
                if wf.azimuthal_num() != 2:
                    continue
                q = _cloud_quantities(wf, M1, chi1, r_c_kpc)
                t3 = m_next_growth_time(2, wf._mu * M1, chi1, M1, spin)
                if np.isfinite(t3) and t3 > 0:
                    out["tsr_next"][i, j] = tsr1 + t3
                if q is None:
                    continue
                for key in ("hrd", "tgw", "fgw_dot", "fgw_static", "fgw_dyn0", "Mc0"):
                    out[key][i, j] = q[key]
                out["tsr"][i, j] = tsr1 + q["tsr"]
                out["M2"][i, j], out["chi2"][i, j], out["alpha2"][i, j] = wf._Mbh, wf._abh, wf._mu * wf._Mbh
                out["valid"][i, j] = True
            except Exception:
                pass
    return out


class SuperRadCloudPopM1First(SuperRadCloudPop):
    """SuperRadCloudPop of the vector m = 2 level grown after the m = 1 level, on the grid of the BH birth values."""

    def __init__(self, mu_eV, M_edges, chi_edges, r_c_kpc=None):
        kw = {} if r_c_kpc is None else {"r_c_kpc": r_c_kpc}
        super().__init__(m=2, mu_eV=mu_eV, spin=1, M_edges=M_edges, chi_edges=chi_edges, **kw)

    def populate(self):
        if self._populated:
            raise RuntimeError("already populated; create a new SuperRadCloudPopM1First for a different grid or boson")
        sr = compute_superrad_m2_after_m1(self._M_mid, self._chi_mid, self._mu_eV, self._r_c_kpc)
        for name in _RESULTS + _EXTRA:
            sr[name].setflags(write=False)
            setattr(self, "_" + name, sr[name])
        self._populated = True
        return self

    M1        = _result("M1")
    chi1      = _result("chi1")
    tsr1      = _result("tsr1")
    m1_active = _result("m1_active")
    M2        = _result("M2")
    chi2      = _result("chi2")
    alpha2    = _result("alpha2")

    def summary(self):
        return super().summary().replace("SuperRadCloudPop", "SuperRadCloudPopM1First (m = 2 after m = 1)", 1) + (
            f"\n  1011 first   : {int(self._m1_active.sum())}/{self._m1_active.size} cells" if self._populated else "")

    def __repr__(self):
        return f"SuperRadCloudPopM1First(mu_eV={self._mu_eV:.3e})"


# %% 2. Balance timescales on the (M, chi) grid (Eqs. 28-30, 33)
def compute_auger_m2(clouds):
    """Auger-balance quantities of the 2122 clouds of `clouds` (a populated SuperRadCloudPop with m = 2, spin = 1:
    a SuperRadCloudPopM1First for the 2122 cloud grown after 1011, or a plain one for the 2122 cloud grown from the birth values)."""
    from superrad.matched_waveform import MatchedWaveform

    if clouds.spin != 1 or clouds.m != 2:
        raise ValueError("compute_auger_m2 is for the m = 2 level of a vector boson (m = 2, spin = 1)")
    shape = clouds.valid.shape
    keys = ("M_f", "chi_f", "alpha_f", "N_sat", "gamma_abs", "gamma_em", "gamma_sr3")
    out = {k: np.full(shape, np.nan) for k in keys}
    model = _get_m2_cloud_model(1)
    after_m1 = isinstance(clouds, SuperRadCloudPopM1First)
    for i, j in np.argwhere(clouds.valid):
        if after_m1:                                                 # 2122 grown from the BH after 1011 saturation
            M_f, chi_f, alpha_f = clouds.M2[i, j], clouds.chi2[i, j], clouds.alpha2[i, j]
        else:                                                        # 2122 grown from the birth values
            wf = MatchedWaveform(clouds.mu_eV, clouds.M_mid[i], clouds.chi_mid[j], model, units="physical")
            M_f, chi_f = wf._Mbh, wf._abh                            # BH after 2122 saturation [Msun]
            alpha_f = wf._mu * M_f
        out["M_f"][i, j], out["chi_f"][i, j], out["alpha_f"][i, j] = M_f, chi_f, alpha_f
        out["N_sat"][i, j] = clouds.Mc0[i, j] * M_sun_eV / clouds.mu_eV
        out["gamma_abs"][i, j] = gamma_auger_abs(M_f, chi_f, alpha_f)
        out["gamma_em"][i, j] = gamma_auger_em(M_f, alpha_f)
        out["gamma_sr3"][i, j] = gamma_sr_3233(M_f, chi_f, alpha_f)

    N, g_abs, g_em, g_sr3 = out["N_sat"], out["gamma_abs"], out["gamma_em"], out["gamma_sr3"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["tau_sg"] = 4.0 * g_em / (3.0 * (g_abs * N)**2)
        out["tau_b"] = np.where(clouds.valid, clouds.tsr, np.nan) + np.log1p(N * g_abs / (2.0 * g_em)) / (g_abs * N**2)
        out["y_end"] = np.sqrt(g_sr3 / g_abs) / N
    finite = np.all([np.isfinite(out[k]) for k in ("tau_sg", "tau_b", "y_end")], axis=0)
    out["valid"] = clouds.valid & finite & (out["tau_sg"] > 0) & (out["y_end"] < 1.0)
    return out


# %% 3. Time evolution in the balanced phase (Eqs. B4-B6)
def _z_minus_log1p(z):
    """z - log(1 + z) for z >= 0, accurate for small z."""
    z = np.asarray(z, dtype=float)
    small = z < 1e-4
    zs = np.where(small, z, 0.0)
    return np.where(small, zs**2 * (0.5 - zs / 3.0 + zs**2 / 4.0), z - np.log1p(np.where(small, 0.0, z)))


def t_bar(y, tau_gw, tau_sg):
    """Time since the onset of balance at which M_c / M_c^s = y (Eq. B19, with F = 1/y) [s]."""
    with np.errstate(divide="ignore"):
        z = (1.0 / y - 1.0) / (1.0 + tau_gw / tau_sg)
        return tau_gw * z + tau_gw**2 / tau_sg * _z_minus_log1p(z)


def F_dot(y, tau_gw, tau_sg):
    """dF/dt at M_c / M_c^s = y (Eq. B19) [1/s]."""
    return 1.0 / tau_gw + y / tau_sg


# %% 4. Distance limits (Eqs. 60-63, B7)
def _bisect_log(f, lo, hi, n_iter=64):
    """Root of the increasing function f between the positive arrays lo and hi (f(lo) <= 0 <= f(hi)), by bisection in log."""
    a, b = np.log(lo), np.log(hi)
    for _ in range(n_iter):
        mid = 0.5 * (a + b)
        above = f(np.exp(mid)) > 0.0
        b, a = np.where(above, mid, b), np.where(above, a, mid)
    return np.exp(0.5 * (a + b))


def _cubic_root(K, tau_gw, tau_sg):
    """The positive root y of y^2 / tau_gw + y^3 / tau_sg = K (K > 0). Each term alone gives a = sqrt(K tau_gw) and
    b = (K tau_sg)^(1/3), so the root is between min(a, b) / sqrt(2) and min(a, b)."""
    m = np.minimum(np.sqrt(K * tau_gw), np.cbrt(K * tau_sg))
    return _bisect_log(lambda y: (y**2 / tau_gw + y**3 / tau_sg) / K - 1.0, m / np.sqrt(2.0), m, n_iter=48)


def _age_roots_balanced(T, tau_b, tau_gw, tau_sg, d_h):
    """(y_-, y_+): the two solutions of tau_bar(y) = T, NaN where tau_bar > T everywhere."""
    tau_bar = lambda y: tau_b + t_bar(y, tau_gw, tau_sg) + y * d_h / c_kpc_s
    y_star = _cubic_root(c_kpc_s / d_h, tau_gw, tau_sg)
    ok = tau_bar(y_star) <= T
    # bracket of y_-: t_bar >= (F - 1) / F_dot(1), so tau_bar(y_lo) >= T; bracket of y_+: tau_bar >= y d_h / c
    y_lo = np.minimum(y_star, 1.0 / (1.0 + np.maximum(T - tau_b, 0.0) * F_dot(1.0, tau_gw, tau_sg)))
    y_hi = np.maximum(y_star, c_kpc_s * T / d_h)
    y_minus = _bisect_log(lambda y: T - tau_bar(y), y_lo, y_star)
    y_plus = _bisect_log(lambda y: tau_bar(y) - T, y_star, y_hi)
    return np.where(ok, y_minus, np.nan), np.where(ok, y_plus, np.nan)


def compute_distance_limits_balanced(hrd, tgw, tau_sg, tau_b, h, tau_min, tau_max, valid=None, y_end=None,
                                     fgw_dot=None, fgw_dot_max=None, r_c_kpc=2.15):
    """
    Distance intervals [kpc] with support on the (M, chi, h) grid for the balanced phase (Eqs. B19, B21), in the format of
    compute_distance_limits. tau_sg, tau_b and y_end are (n_M, n_chi) arrays or scalars; tau_sg may be inf (no Auger
    depletion) and y_end = 0 (or None) means that balance does not end.
    """
    if not 0.0 <= tau_min < tau_max:
        raise ValueError(f"need 0 <= tau_min < tau_max, got tau_min={tau_min}, tau_max={tau_max}")
    if fgw_dot_max is not None and fgw_dot is None:
        raise ValueError("fgw_dot is needed to apply fgw_dot_max")

    # computed on the valid (M, chi) pairs only, with shape (n_valid, n_h), and put back on the grid at the end
    hrd = np.asarray(hrd, dtype=float)
    grid = hrd.shape
    valid = np.ones(grid, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    n_pairs, idx = valid.size, np.flatnonzero(valid)
    hrd, tgw, tau_sg, tau_b, y_end, fgw_dot = (_select(x, idx, grid) for x in (hrd, tgw, tau_sg, tau_b, y_end, fgw_dot))
    h = np.asarray(h, dtype=float)[None, :]
    d_h = r_c_kpc * hrd / h
    shape = d_h.shape
    tgw, tau_sg, tau_b = (np.broadcast_to(x, shape) for x in (tgw, tau_sg, tau_b))

    y_min = np.zeros(shape) if y_end is None else np.broadcast_to(y_end, shape)
    y_max = np.ones(shape)
    if fgw_dot_max is not None and np.isfinite(fgw_dot_max):
        has_rate = np.broadcast_to(fgw_dot > 0.0, shape)                # no bound where the frequency does not spin up
        K = fgw_dot_max / np.where(has_rate, np.broadcast_to(fgw_dot, shape) * tgw, 1.0)
        y_max = np.where(has_rate, np.minimum(1.0, _cubic_root(K, tgw, tau_sg)), 1.0)

    # bounds from the formation window of the population
    ym_max, yp_max = _age_roots_balanced(tau_max, tau_b, tgw, tau_sg, d_h)
    lo = [np.maximum(y_min, ym_max), np.full(shape, np.nan)]
    hi = [np.minimum(y_max, yp_max), np.full(shape, np.nan)]
    if tau_min > 0.0:
        ym_min, yp_min = _age_roots_balanced(tau_min, tau_b, tgw, tau_sg, d_h)
        two = np.isfinite(ym_min)
        hi[0] = np.minimum(y_max, np.where(two, ym_min, yp_max))
        lo[1] = np.where(two, np.maximum(y_min, yp_min), np.nan)
        hi[1] = np.where(two, np.minimum(y_max, yp_max), np.nan)

    lo, hi = np.stack(lo, axis=-1) * d_h[..., None], np.stack(hi, axis=-1) * d_h[..., None]
    support = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)

    put = lambda values, fill: _scatter(values, idx, n_pairs, grid, fill)
    return dict(d_lo=put(np.where(support, lo, 0.0), 0.0), d_hi=put(np.where(support, hi, 0.0), 0.0),
                d_min=put(y_min * d_h, np.nan), d_max=put(y_max * d_h, np.nan), d_h=put(d_h, np.nan))


def auger_distance_limits(pop, clouds, aug, h, fgw_dot_max=None):
    """compute_distance_limits_balanced for the clouds and the Auger quantities `aug` (from compute_auger_m2)."""
    return compute_distance_limits_balanced(clouds.hrd, clouds.tgw, aug["tau_sg"], aug["tau_b"], h, pop.age_min, pop.age_max,
                                            valid=aug["valid"], y_end=aug["y_end"], fgw_dot=clouds.fgw_dot,
                                            fgw_dot_max=fgw_dot_max, r_c_kpc=clouds.r_c_kpc)


# %% 5. Spatial integral with the Auger weight
N_D = 16
D_RATIO = 3.0
_CHUNK = 200_000


def spatial_integral_weighted(pop, lim, k):
    """
    int dd~ g(d~) / (1 + k d~) over the distance intervals [d_lo, d_hi] of `lim`, clipped to the range of the table, summed
    over the (up to two) intervals: shape (n_M, n_chi, n_h). k: (n_M, n_chi, n_h), in units of 1/r_d (0 for no weight).
    """
    r_d = pop.r_d_kpc
    lo_t, hi_t = (x / r_d for x in pop.spatial_distance_range_kpc)
    a = np.clip(lim["d_lo"] / r_d, lo_t, hi_t)
    b = np.clip(lim["d_hi"] / r_d, lo_t, hi_t)
    sel = b > a
    out = np.zeros(a.shape)
    if not sel.any():
        return out.sum(axis=-1)
    A, B = a[sel], b[sel]
    K = np.broadcast_to(np.asarray(k, dtype=float)[..., None], a.shape)[sel]

    # pieces [max(A, E_k), min(B, E_k+1)] between consecutive split points E that cover the table
    r = r_obs_kpc / r_d
    kk = np.arange(np.floor(np.log(lo_t / r) / np.log(D_RATIO)), np.ceil(np.log(hi_t / r) / np.log(D_RATIO)) + 1)
    E = r * D_RATIO**kk
    p_lo, p_hi = np.maximum(A[:, None], E[None, :-1]), np.minimum(B[:, None], E[None, 1:])
    i_int, i_seg = np.nonzero(p_hi > p_lo)
    p_lo, p_hi = p_lo[i_int, i_seg], p_hi[i_int, i_seg]

    g = pop._H_spline.derivative()
    xd, wd = np.polynomial.legendre.leggauss(N_D)
    v = 0.5 * (xd + 1.0)
    S = np.zeros(len(A))
    for s in range(0, len(p_lo), _CHUNK):
        pa, pb, ii = p_lo[s:s + _CHUNK, None], p_hi[s:s + _CHUNK, None], i_int[s:s + _CHUNK]
        L = pb - pa
        at_lo, at_hi = pa == r, pb == r
        d = np.where(at_lo, pa + L * v**2, np.where(at_hi, pb - L * v**2, pa + L * v))
        w = 0.5 * wd * L * np.where(at_lo | at_hi, 2.0 * v, 1.0)
        S += np.bincount(ii, weights=np.sum(w * g(d) / (1.0 + K[ii, None] * d), axis=1), minlength=len(A))
    out[sel] = S
    return out.sum(axis=-1)


# %% 6. The distributions (Eqs. 74 and 73)
def _cumulative(dn_dlogh, h):
    """Number of signals with strain above each h[:-1]: integral of dn/dlog(h) from h to the largest h (as strain_distribution)."""
    area = 0.5 * (dn_dlogh[..., 1:] + dn_dlogh[..., :-1]) * np.diff(np.log(h))
    return np.cumsum(area[..., ::-1], axis=-1)[..., ::-1]


def strain_distribution_auger(pop, clouds, h, aug=None, fgw_dot_max=None, cumulative=None):
    """
    dn/dlog(h) of the 2122 signals in the Auger-balanced phase (Eq. B20) of a populated SuperRadCloudPop `clouds` (m = 2,
    vector) from the BH population `pop`. aug: the output of compute_auger_m2(clouds) (computed if None). Returns
    (dn_dlogh, nu0), (dn_dlogh, N_events, nu0) for cumulative='both' or (N_events, nu0) for 'only'.
    """
    if cumulative not in (None, "both", "only"):
        raise ValueError("cumulative must be None, 'both' or 'only'")
    h = np.asarray(h, dtype=float)
    pop.check_grid(clouds)
    if aug is None:
        aug = compute_auger_m2(clouds)

    dn_dlogh = np.sum(_cell_contributions(pop, clouds, h, aug, fgw_dot_max), axis=(0, 1))

    nu0 = clouds.mu_eV / (np.pi * hbar_eV_s)
    if cumulative is None:
        return dn_dlogh, nu0
    n_events = _cumulative(dn_dlogh, h)
    return (dn_dlogh, n_events, nu0) if cumulative == "both" else (n_events, nu0)


def _cell_contributions(pop, clouds, h, aug, fgw_dot_max):
    """The contribution of each (M, chi) cell to dn/dlog(h) of strain_distribution_auger, shape (n_M, n_chi, n_h): the
    cells are independent of each other, so the distribution is their sum (strain_distribution_auger), and removing
    cells (strain_distribution_auger_kinetic_mixing) only drops their terms from the sum."""
    valid = aug["valid"]
    lim = auger_distance_limits(pop, clouds, aug, h, fgw_dot_max=fgw_dot_max)
    tgw = np.where(valid, clouds.tgw, 0.0)[:, :, None]
    d_h_tilde = np.where(valid[:, :, None], lim["d_h"], 0.0) / pop.r_d_kpc
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(valid[:, :, None], tgw / aug["tau_sg"][:, :, None] / d_h_tilde, 0.0)
    S = spatial_integral_weighted(pop, lim, k)

    age = 0.5 * (pop.age_min + pop.age_max)
    weights = pop.mass_spin_weights(clouds) * pop.age_pdf(age)
    return pop.n_total / np.pi * (weights[:, :, None] * d_h_tilde * tgw * S)


def strain_freq_distribution_auger(pop, clouds, h, aug=None, fgw_dot_max=None, n_freq=N_FREQ):
    """
    2D distribution dn / (dlog h dnu) [1/Hz] of the 2122 signals in the Auger-balanced phase of a populated SuperRadCloudPop
    `clouds` (m = 2, vector) from the BH population `pop`, on n_freq frequencies over the range of the signals.
    aug: the output of compute_auger_m2(clouds) (computed if None). Returns (dn_dlogh_dnu, freq) with shapes (n_h, n_freq), (n_freq,).
    """
    h = np.asarray(h, dtype=float)
    pop.check_grid(clouds)
    if aug is None:
        aug = compute_auger_m2(clouds)

    valid = aug["valid"]
    lim = auger_distance_limits(pop, clouds, aug, h, fgw_dot_max=fgw_dot_max)
    f_min, f_max = frequency_range(pop, clouds, lim)
    freq = np.linspace(f_min, f_max, n_freq)

    tgw = np.where(valid, clouds.tgw, 0.0)[:, :, None]
    d_h_tilde = np.where(valid[:, :, None], lim["d_h"], 0.0) / pop.r_d_kpc
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(valid[:, :, None], tgw / aug["tau_sg"][:, :, None] / d_h_tilde, 0.0)
    S = spatial_integral_velocity(pop, clouds, lim, freq, k=k)             # (n_M, n_chi, n_h, n_f)

    age = 0.5 * (pop.age_min + pop.age_max)
    weights = pop.mass_spin_weights(clouds) * pop.age_pdf(age)
    dn_dlogh_dnu = pop.n_total / np.pi * np.einsum("ijh,ijhf->hf", weights[:, :, None] * d_h_tilde * tgw, S)
    return dn_dlogh_dnu, freq


# %% 7. Kinetic mixing: disruption of the 2122 cloud by pair production
def pair_disrupted_m2(clouds, aug, eps):
    """
    Where the kinetic-mixing coupling eps disrupts the 2122 cloud, so that it gives no signals: the photon-assisted
    Schwinger pair-production rate of the saturated cloud exceeds alpha mu, Gamma_pair / (alpha mu) >= 1. This is the
    condition of t_lambda_vector for the m = 2 level (t_lambda = 0 there), at saturation only (no time dependence), with
    one difference: alpha = G M mu / (hbar c^3) is that of the BH after the 2122 cloud has grown (aug["alpha_f"]: after
    1011 and 2122 saturation for SuperRadCloudPopM1First), not that of the BH at birth. The number of bosons is that of
    the saturated 2122 cloud (aug["N_sat"], from clouds.Mc0), as in t_lambda_vector.

    clouds: populated SuperRadCloudPop (m = 2, vector); aug: compute_auger_m2(clouds); eps: scalar or 1D array (>= 0).
    Returns a bool array (n_M, n_chi) for a scalar eps, (n_eps, n_M, n_chi) for an array: False for eps = 0 and at the
    cells without a 2122 cloud.
    """
    eps_arr = np.asarray(eps, dtype=float)
    if eps_arr.ndim > 1:
        raise ValueError("eps must be a single value or a 1D array")
    if np.any(eps_arr < 0):
        raise ValueError("eps must not be negative")
    mu = clouds.mu_eV
    alpha, N = aug["alpha_f"], aug["N_sat"]
    ok = clouds.valid & np.isfinite(alpha) & np.isfinite(N) & (alpha > 0)
    alpha, N = np.where(ok, alpha, 1.0), np.where(ok, N, 0.0)            # placeholders at the cells without a cloud
    eps_b = eps_arr.reshape(eps_arr.shape + (1, 1))
    ratio = Gamma_pair_fn(eps_b, mu, alpha, N) / (alpha * mu)           # 0 for eps = 0 (zero field)
    return ok & (ratio >= 1.0)


def strain_distribution_auger_kinetic_mixing(pop, clouds, h, eps, aug=None, fgw_dot_max=None, cumulative=None):
    """
    dn/dlog(h) of strain_distribution_auger at the kinetic-mixing couplings eps: the 2122 clouds disrupted by pair
    production (pair_disrupted_m2) give no signals, the others are unchanged (the coupling has no other effect on them
    here). eps = 0 is strain_distribution_auger (up to round-off in the order of the sum over the cells).

    eps: a single value or a 1D array of n_eps values; dn_dlogh then has shape (n_h,) or (n_eps, n_h). Returns
    (dn_dlogh, nu0), (dn_dlogh, N_events, nu0) for cumulative='both' or (N_events, nu0) for 'only'.
    """
    if cumulative not in (None, "both", "only"):
        raise ValueError("cumulative must be None, 'both' or 'only'")
    h = np.asarray(h, dtype=float)
    pop.check_grid(clouds)
    if aug is None:
        aug = compute_auger_m2(clouds)

    cells = _cell_contributions(pop, clouds, h, aug, fgw_dot_max)          # (n_M, n_chi, n_h), computed once
    disrupted = pair_disrupted_m2(clouds, aug, eps)                        # (..., n_M, n_chi)
    dn_dlogh = np.einsum("...ij,ijh->...h", (~disrupted).astype(float), cells)

    nu0 = clouds.mu_eV / (np.pi * hbar_eV_s)
    if cumulative is None:
        return dn_dlogh, nu0
    n_events = _cumulative(dn_dlogh, h)
    return (dn_dlogh, n_events, nu0) if cumulative == "both" else (n_events, nu0)


# %% Auger switched off (for the checks against the GW-only m = 2 code)
def auger_switched_off(clouds, aug):
    """Auger quantities that reduce the new code to the GW-only m = 2 case of strain_distribution."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y_next = np.where(clouds.valid, 1.0 / (1.0 + np.maximum(clouds.tsr_next - clouds.tsr, 0.0) / clouds.tgw), 0.0)
    return dict(aug, valid=clouds.valid, tau_sg=np.full(clouds.valid.shape, np.inf), tau_b=clouds.tsr, y_end=y_next)


# %% Example
if __name__ == "__main__":
    from bh_population import DiskBHPopulation
    from strain_distribution import strain_distribution

    pop = DiskBHPopulation()
    M_edges = np.geomspace(pop.m_min, pop.m_max, 16)
    chi_edges = np.linspace(pop.chi_min, pop.chi_max, 9)
    h = np.logspace(-26, -22, 21)
    mu = 2e-12
    fdm = fgw_dot_max_of(mu / (np.pi * hbar_eV_s))

    for name, clouds in (("2122 from birth values", SuperRadCloudPop(m=2, mu_eV=mu, spin=1, M_edges=M_edges, chi_edges=chi_edges)),
                         ("2122 after 1011", SuperRadCloudPopM1First(mu, M_edges, chi_edges))):
        clouds.populate()
        aug = compute_auger_m2(clouds)

        # sanity check: with the Auger effect switched off, the distribution is strain_distribution of the m = 2 clouds
        dn_off, _ = strain_distribution_auger(pop, clouds, h, aug=auger_switched_off(clouds, aug), fgw_dot_max=fdm)
        dn_ref, _ = strain_distribution(pop, clouds, h, fgw_dot_max=fdm)
        nz = dn_ref > 1e-12 * dn_ref.max()
        print(f"{name}: {aug['valid'].sum()} balanced clouds of {clouds.valid.sum()}; Auger off vs strain_distribution: "
              f"max relative difference {np.max(np.abs(dn_off[nz] / dn_ref[nz] - 1.0)):.2e}")

        _, N_aug, nu0 = strain_distribution_auger(pop, clouds, h, aug=aug, fgw_dot_max=fdm, cumulative="both")
        _, N_gw, _ = strain_distribution(pop, clouds, h, fgw_dot_max=fdm, cumulative="both")
        print(f"  nu0 = {nu0:.1f} Hz, N(>1e-26): Auger {N_aug[0]:.3g}, GW only {N_gw[0]:.3g}")
