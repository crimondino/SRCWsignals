"""
Population of superradiance clouds on a grid of BH masses and spins.

SuperRadCloudPop bundles the SuperRad quantities of the cloud of one boson (mass, spin, superradiant
level m) around BHs on a (M, chi) grid, so that they cannot get out of sync with the grids and with r_c,
the distance at which the strain at saturation is defined. The SuperRad calculation is done once, when
the object is created (see compute_superrad.py for the quantities and their units). The object is
immutable. Units: BH masses in Msun, distances in kpc, times in seconds.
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
from compute_distance_limits import compute_distance_limits
from compute_superrad import compute_superrad


def _readonly(name):
    """Read-only public access to the private attribute _<name>."""
    return property(lambda self: getattr(self, "_" + name))


# %% The class
class SuperRadCloudPop:
    """
    Parameters
    ----------
    m        : azimuthal number of the superradiant level (1 or 2)
    m_eV     : boson mass [eV]
    spin     : boson spin (0 scalar, 1 vector)
    M_mid    : 1D array of BH masses [Msun]
    chi_mid  : 1D array of BH spins
    r_c_kpc  : distance at which the strain at saturation (hrd) is defined [kpc]

    Attributes (read-only, arrays with shape (n_M, n_chi) filled where valid is True; see compute_superrad)
    ----------
    hrd, tgw, tsr, fgw_dot, fgw_static, fgw_dyn0, tsr_next, valid
    """

    def __init__(self, m, m_eV, spin, M_mid, chi_mid, r_c_kpc=R_D_KPC_DEFAULT):
        M_mid, chi_mid = np.array(M_mid, dtype=float), np.array(chi_mid, dtype=float)
        if m not in (1, 2):
            raise ValueError(f"m must be 1 or 2, got {m}")
        if spin not in (0, 1):
            raise ValueError(f"spin must be 0 (scalar) or 1 (vector), got {spin}")
        if m_eV <= 0:
            raise ValueError(f"m_eV must be positive, got {m_eV}")
        if M_mid.ndim != 1 or chi_mid.ndim != 1 or M_mid.size == 0 or chi_mid.size == 0:
            raise ValueError("M_mid and chi_mid must be non-empty 1D arrays")
        if np.any(M_mid <= 0):
            raise ValueError("BH masses must be positive")
        if np.any((chi_mid < 0) | (chi_mid > 1)):
            raise ValueError("BH spins must be in [0, 1]")
        if r_c_kpc <= 0:
            raise ValueError(f"r_c_kpc must be positive, got {r_c_kpc}")

        self._m, self._m_eV, self._spin, self._r_c_kpc = m, m_eV, spin, r_c_kpc
        sr = compute_superrad(m, M_mid, chi_mid, m_eV, spin, r_c_kpc)
        self._M_mid, self._chi_mid = M_mid, chi_mid
        for name in ("hrd", "tgw", "tsr", "fgw_dot", "fgw_static", "fgw_dyn0", "tsr_next", "valid"):
            setattr(self, "_" + name, sr[name])
        for arr in (M_mid, chi_mid, *sr.values()):
            arr.setflags(write=False)

    m          = _readonly("m")
    m_eV       = _readonly("m_eV")
    spin       = _readonly("spin")
    r_c_kpc    = _readonly("r_c_kpc")
    M_mid      = _readonly("M_mid")
    chi_mid    = _readonly("chi_mid")
    hrd        = _readonly("hrd")
    tgw        = _readonly("tgw")
    tsr        = _readonly("tsr")
    fgw_dot    = _readonly("fgw_dot")
    fgw_static = _readonly("fgw_static")
    fgw_dyn0   = _readonly("fgw_dyn0")
    tsr_next   = _readonly("tsr_next")
    valid      = _readonly("valid")

    def distance_limits(self, h, tau_min, tau_max, t_lambda=None, fgw_dot_max=None):
        """
        Distance intervals [kpc] with support on the (M, chi, h) grid, for BH ages between tau_min and
        tau_max [s]; see compute_distance_limits for the meaning of the optional bounds t_lambda
        (maximum time since saturation allowed by non-gravitational interactions [s]) and fgw_dot_max
        (maximum spin-up rate [Hz/s]); both default to no bound. Returns the dictionary of
        compute_distance_limits.
        """
        return compute_distance_limits(self._hrd, self._tgw, self._tsr, h, tau_min, tau_max, valid=self._valid,
                                       tsr_next=self._tsr_next, t_lambda=t_lambda,
                                       fgw_dot=self._fgw_dot, fgw_dot_max=fgw_dot_max, r_c_kpc=self._r_c_kpc)

    def summary(self):
        v = self._valid
        lines = ["SuperRadCloudPop",
                 f"  boson         : {'vector' if self._spin == 1 else 'scalar'}, m = {self._m_eV:.3e} eV, level m = {self._m}",
                 f"  M grid        : {len(self._M_mid)} points in [{self._M_mid.min():g}, {self._M_mid.max():g}] Msun",
                 f"  chi grid      : {len(self._chi_mid)} points in [{self._chi_mid.min():g}, {self._chi_mid.max():g}]",
                 f"  r_c           : {self._r_c_kpc} kpc",
                 f"  valid pairs   : {int(v.sum())}/{v.size}"]
        return "\n".join(lines)

    def __repr__(self):
        return f"SuperRadCloudPop(m={self._m}, m_eV={self._m_eV:.3e}, spin={self._spin})"


# %% Example
if __name__ == "__main__":
    from bh_population import DiskBHPopulation

    pop = DiskBHPopulation()
    clouds = SuperRadCloudPop(1, 8e-13, 1, np.linspace(8.0, 18.0, 6), np.linspace(0.3, 0.9, 4))
    print(clouds.summary())
    lim = clouds.distance_limits(np.logspace(-26, -23, 4), pop.age_min, pop.age_max, fgw_dot_max=2e-12)
    print("distance intervals with support:", int((lim["d_hi"] > lim["d_lo"]).sum()), "| shape", lim["d_lo"].shape)
