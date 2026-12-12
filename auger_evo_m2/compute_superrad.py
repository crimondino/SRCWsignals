"""
SuperRad quantities of the boson cloud on a grid of BH masses and spins.

compute_superrad(m, ...) dispatches to compute_superrad_m1 or compute_superrad_m2,
depending on the azimuthal number m of the superradiant level. Both return a dictionary of
arrays with shape (n_M, n_chi) (entries are filled only where valid is True):

    hrd         strain at saturation measured at r_c (r_c in kpc, default: the disk scale length)
    tgw         GW decay time of the cloud [s]
    tsr         cloud growth time [s]
    fgw_dot     GW frequency derivative at saturation [Hz/s]
    fgw_static  GW frequency at saturation that does not depend on the cloud mass [Hz]
    fgw_dyn0    cloud-mass-dependent (self-gravity) part of the GW frequency, evaluated at the
                saturated cloud mass [Hz]; the GW frequency at saturation is fgw_static + fgw_dyn0
    Mc0         cloud mass at saturation [Msun]
    valid       True where SuperRad returns a cloud of the requested level with finite quantities
    tsr_next    growth time of the next level, m + 1 [s], from the tabulated values in
                data/growth_time_m{m+1}_{scalar,vector}.npz (inf where not available): m = 2 (scalar and vector)
                for m = 1, and m = 3 (vector only) for m = 2; for the scalar m = 2 level it is inf. It is evaluated
                at the BH mass and spin left once the level m has saturated

Units: seconds for times, Hz for frequencies, BH masses in Msun.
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
from scipy.interpolate import RegularGridInterpolator

import superrad_units                          # noqa: F401  (makes SuperRad's unit constants consistent, on import)
from bh_population import R_D_KPC_DEFAULT

_M_NEXT_GROWTH_DIR = _HERE / "data"
_m_next_growth_interp_cache = {}


# %% Growth time of the next level
def _m_next_growth_interpolator(m, spin):
    """(interpolator, Mbh0) for the growth time of the level m + 1, built once per (m, spin). The interpolator is of
    the log10 of the growth time [s] of a BH of mass Mbh0 [Msun] (the reference mass of the table) over
    (log10 alpha, chi). Raises a ValueError if the table is not found; for scalars only m = 1 (the m = 2 level) is
    available."""
    if spin == 0 and m != 1:
        raise ValueError(f"the next-level growth time of a scalar is only available for m = 1, got m = {m}")
    if (m, spin) not in _m_next_growth_interp_cache:
        tag = "scalar" if spin == 0 else "vector"
        path = _M_NEXT_GROWTH_DIR / f"growth_time_m{m + 1}_{tag}.npz"
        if not path.exists():
            raise ValueError(f"m = {m + 1} growth-time table '{path}' not found")
        table = np.load(path)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_tgrow = np.log10(table["tgrow"])
        interp = RegularGridInterpolator((np.log10(table["alpha"]), table["chi"]), log_tgrow,
                                         bounds_error=False, fill_value=np.nan)
        _m_next_growth_interp_cache[(m, spin)] = (interp, float(table["Mbh0"]))
    return _m_next_growth_interp_cache[(m, spin)]


def m_next_growth_time(m, alpha, chi, M, spin):
    """Growth time [s] of the level m + 1 for a BH of mass M [Msun] at gravitational coupling alpha and spin chi,
    interpolated from the tabulated values (NaN outside the table). The tables are computed at a reference BH mass
    Mbh0; at fixed alpha the growth time is proportional to M, so the interpolated value is multiplied by M / Mbh0. Raises a ValueError if the table is not
    found; for scalars only m = 1 is available."""
    interp, Mbh0 = _m_next_growth_interpolator(m, spin)
    return 10.0**interp([np.log10(alpha), chi])[0] * M / Mbh0


# %% SuperRad quantities
def _empty_grids(n_M, n_chi):
    return dict(hrd=np.zeros((n_M, n_chi)),
                tgw=np.full((n_M, n_chi), np.inf),
                tsr=np.full((n_M, n_chi), np.inf),
                fgw_dot=np.zeros((n_M, n_chi)),
                fgw_static=np.zeros((n_M, n_chi)),
                fgw_dyn0=np.zeros((n_M, n_chi)),
                Mc0=np.zeros((n_M, n_chi)),
                valid=np.zeros((n_M, n_chi), dtype=bool))


def _cloud_quantities(wf, M, chi, r_c_kpc):
    """Quantities of a SuperRad waveform, or None if they are not usable."""
    hrd = wf.strain_char(0.0, dObs=r_c_kpc * 1e-3)         # dObs in Mpc
    tgw = wf.gw_time()
    tsr = wf.cloud_growth_time()
    fgw_dot = wf.freqdot_gw(0.0)
    fgw0 = wf.freq_gw(0.0)                                 # actual GW frequency at saturation

    # Split fgw0 into a part that does not depend on the cloud mass and a part sourced by the
    # cloud's own self-gravity (the frequency shift of the cloud model, evaluated at the saturated
    # cloud mass M_c(0) in the same normalization as omega_real).
    Mc0 = wf.mass_cloud(0.0)                             # cloud mass at saturation [Msun]
    Mcs_over_M = Mc0 / M
    alpha = wf._mu * M
    dwr0 = wf._cloud_model._deltaomega(wf.azimuthal_num(), alpha, chi, Mcs_over_M) * Mcs_over_M
    fgw_dyn0 = dwr0 / (wf._Mbh * np.pi * wf._tunit)
    fgw_static = fgw0 - fgw_dyn0

    if hrd <= 0 or tgw <= 0 or np.isinf(tgw) or fgw0 <= 0:
        return None
    return dict(hrd=hrd, tgw=tgw, tsr=tsr, fgw_dot=fgw_dot, fgw_static=fgw_static, fgw_dyn0=fgw_dyn0, Mc0=Mc0,
                alpha=alpha)


# Creating the SuperRad objects is slow (and so is the first cloud computed with a new object, which pays a one-time
# warm-up of several seconds), while using an object is fast (about a millisecond per cloud). One object per spin and
# level is therefore created the first time it is needed and reused by all later calls in the same process.
_boson_cache = {}
_m2_cloud_model_cache = {}


def _get_boson(spin):
    """UltralightBoson of the given spin (m = 1 level), created once per process."""
    if spin not in _boson_cache:
        from superrad.ultralight_boson import UltralightBoson
        _boson_cache[spin] = UltralightBoson(spin=spin, model="relativistic")
    return _boson_cache[spin]


def _get_m2_cloud_model(spin):
    """Cloud model of the given spin that SuperRad takes to the m = 2 level, created once per process."""
    if spin not in _m2_cloud_model_cache:
        from superrad.rel_sca_cloud import RelScalar
        from superrad.rel_vec_cloud import RelVector

        # Force SuperRad onto the m = 2 level: MatchedWaveform walks m = 1, 2, ... and stops at the first m
        # for which omega_real(m, ...) < m * OmegaBH. Making the m = 1 call return +inf fails that check, so
        # the loop moves on to m = 2; everything else (omega_real, omega_imag, power_gw, the saturation
        # iteration, ...) for m = 2 is untouched.
        base_cls = RelScalar if spin == 0 else RelVector

        class _ForceM2(base_cls):
            def omega_real(self, m, alpha, abh, Mcloud):
                if m == 1:
                    return np.inf
                return super().omega_real(m, alpha, abh, Mcloud)

        _m2_cloud_model_cache[spin] = _ForceM2()
    return _m2_cloud_model_cache[spin]


def compute_superrad_m1(M_mid, chi_mid, mu_eV, spin, r_c_kpc=R_D_KPC_DEFAULT):
    """Quantities of the m = 1 level (the level SuperRad selects wherever it is superradiant), plus tsr_next."""
    _m_next_growth_interpolator(1, spin)      # fail here, not inside the loop that skips the clouds SuperRad cannot compute
    out = _empty_grids(len(M_mid), len(chi_mid))
    out["tsr_next"] = np.full((len(M_mid), len(chi_mid)), np.inf)
    boson = _get_boson(spin)

    for i, M in enumerate(M_mid):
        for j, chi in enumerate(chi_mid):
            try:
                wf = boson.make_waveform(M, chi, mu_eV, units="physical", evo_type="matched")
                if wf.azimuthal_num() != 1:
                    continue
                q = _cloud_quantities(wf, M, chi, r_c_kpc)
                # the next level grows on the BH left behind once the m = 1 level has saturated
                M_f, chi_f = wf.mass_bh_final(), wf.spin_bh_final()
                t2 = m_next_growth_time(1, wf._mu * M_f, chi_f, M_f, spin)
                if np.isfinite(t2) and t2 > 0:
                    out["tsr_next"][i, j] = t2
                if q is None:
                    continue
                for key in ("hrd", "tgw", "tsr", "fgw_dot", "fgw_static", "fgw_dyn0", "Mc0"):
                    out[key][i, j] = q[key]
                out["valid"][i, j] = True
            except Exception:
                pass
    return out


def compute_superrad_m2(M_mid, chi_mid, mu_eV, spin, r_c_kpc=R_D_KPC_DEFAULT):
    """Quantities of the m = 2 level, also where the m = 1 level would be superradiant, plus tsr_next (the m = 3
    growth time, for vectors only; it stays inf for scalars)."""
    from superrad.matched_waveform import MatchedWaveform

    if spin == 1:
        _m_next_growth_interpolator(2, spin)    # fail here, not inside the loop that skips the clouds SuperRad cannot compute
    cloud_model = _get_m2_cloud_model(spin)
    out = _empty_grids(len(M_mid), len(chi_mid))
    out["tsr_next"] = np.full((len(M_mid), len(chi_mid)), np.inf)

    for i, M in enumerate(M_mid):
        for j, chi in enumerate(chi_mid):
            try:
                wf = MatchedWaveform(mu_eV, M, chi, cloud_model, units="physical")
                if wf.azimuthal_num() != 2:
                    continue
                q = _cloud_quantities(wf, M, chi, r_c_kpc)
                if spin == 1:
                    # the next level grows on the BH left behind once the m = 2 level has saturated
                    M_f, chi_f = wf.mass_bh_final(), wf.spin_bh_final()
                    t3 = m_next_growth_time(2, wf._mu * M_f, chi_f, M_f, spin)
                    if np.isfinite(t3) and t3 > 0:
                        out["tsr_next"][i, j] = t3
                if q is None:
                    continue
                for key in ("hrd", "tgw", "tsr", "fgw_dot", "fgw_static", "fgw_dyn0", "Mc0"):
                    out[key][i, j] = q[key]
                out["valid"][i, j] = True
            except Exception:
                pass
    return out


def compute_superrad(m, M_mid, chi_mid, mu_eV, spin, r_c_kpc=R_D_KPC_DEFAULT):
    """SuperRad quantities of the level with azimuthal number m (1 or 2) on the (M_mid, chi_mid) grid."""
    if m == 1:
        return compute_superrad_m1(M_mid, chi_mid, mu_eV, spin, r_c_kpc)
    if m == 2:
        return compute_superrad_m2(M_mid, chi_mid, mu_eV, spin, r_c_kpc)
    raise ValueError(f"m must be 1 or 2, got {m}")


# %% Example
if __name__ == "__main__":
    M_mid = np.linspace(8.0, 18.0, 6)
    chi_mid = np.linspace(0.3, 0.9, 4)
    for m, mu_eV in ((1, 8e-13), (2, 5e-12)):
        sr = compute_superrad(m, M_mid, chi_mid, mu_eV, spin=1)
        v = sr["valid"]
        print(f"m = {m}, mu = {mu_eV:.0e} eV, vector: {v.sum()}/{v.size} valid (M, chi) pairs; keys: {sorted(sr)}")
        if v.any():
            print(f"   tsr [yr] {np.nanmin(sr['tsr'][v]) / 3.156e7:.3g}..{np.nanmax(sr['tsr'][v]) / 3.156e7:.3g}, "
                  f"tgw [yr] {np.nanmin(sr['tgw'][v]) / 3.156e7:.3g}..{np.nanmax(sr['tgw'][v]) / 3.156e7:.3g}, "
                  f"fgw = static + dyn0: {np.min((sr['fgw_static'] + sr['fgw_dyn0'])[v]):.4f}..{np.max((sr['fgw_static'] + sr['fgw_dyn0'])[v]):.4f} Hz")
