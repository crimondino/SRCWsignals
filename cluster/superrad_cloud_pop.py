"""
Population of superradiance clouds on a grid of BH masses and spins.

SuperRadCloudPop bundles the SuperRad quantities of the cloud of one boson (mass, spin, superradiant
level m) around BHs on a (M, chi) grid. The SuperRad calculation is done once, when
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


_RESULTS = ("hrd", "tgw", "tsr", "fgw_dot", "fgw_static", "fgw_dyn0", "Mc0", "tsr_next", "valid")


def _readonly(name):
    """Read-only public access to the private attribute _<name>."""
    return property(lambda self: getattr(self, "_" + name))


def _result(name):
    """Read-only access to a SuperRad result, available after populate()."""
    def getter(self):
        self._require_populated()
        return getattr(self, "_" + name)
    return property(getter)


# %% The class
class SuperRadCloudPop:
    """
    The object is created empty (no SuperRad call, so this is fast); populate() runs the SuperRad
    calculation, which can be slow on a large grid. The results are only available after that.

    Parameters
    ----------
    m        : azimuthal number of the superradiant level (1 or 2)
    mu_eV    : boson mass [eV]
    spin     : boson spin (0 scalar, 1 vector)
    M_edges  : 1D array of increasing cell edges in BH mass [Msun]
    chi_edges: 1D array of increasing cell edges in BH spin
    r_c_kpc  : distance at which the strain at saturation (hrd) is defined [kpc]

    The SuperRad quantities are computed at the cell midpoints M_mid and chi_mid (the averages of the
    neighbouring edges); dM and dchi are the cell widths, the weights of the integrals over M and chi.

    Results, available after populate() (read-only, arrays with shape (n_M, n_chi) filled where valid is True;
    see compute_superrad)
    ----------
    hrd, tgw, tsr, fgw_dot, fgw_static, fgw_dyn0, Mc0, tsr_next, valid
    """

    def __init__(self, m, mu_eV, spin, M_edges, chi_edges, r_c_kpc=R_D_KPC_DEFAULT):
        M_edges, chi_edges = np.array(M_edges, dtype=float), np.array(chi_edges, dtype=float)
        if m not in (1, 2):
            raise ValueError(f"m must be 1 or 2, got {m}")
        if spin not in (0, 1):
            raise ValueError(f"spin must be 0 (scalar) or 1 (vector), got {spin}")
        if mu_eV <= 0:
            raise ValueError(f"mu_eV must be positive, got {mu_eV}")
        if M_edges.ndim != 1 or chi_edges.ndim != 1 or M_edges.size < 2 or chi_edges.size < 2:
            raise ValueError("M_edges and chi_edges must be 1D arrays with at least two edges")
        if np.any(np.diff(M_edges) <= 0) or np.any(np.diff(chi_edges) <= 0):
            raise ValueError("M_edges and chi_edges must be strictly increasing")
        if M_edges[0] <= 0:
            raise ValueError("BH masses must be positive")
        if chi_edges[0] < 0 or chi_edges[-1] > 1:
            raise ValueError("BH spins must be in [0, 1]")
        if r_c_kpc <= 0:
            raise ValueError(f"r_c_kpc must be positive, got {r_c_kpc}")

        self._m, self._mu_eV, self._spin, self._r_c_kpc = m, mu_eV, spin, r_c_kpc
        self._M_edges, self._chi_edges = M_edges, chi_edges
        self._M_mid, self._chi_mid = 0.5 * (M_edges[1:] + M_edges[:-1]), 0.5 * (chi_edges[1:] + chi_edges[:-1])
        self._dM, self._dchi = np.diff(M_edges), np.diff(chi_edges)
        for arr in (M_edges, chi_edges, self._M_mid, self._chi_mid, self._dM, self._dchi):
            arr.setflags(write=False)
        self._populated = False

    def populate(self):
        """Run the SuperRad calculation on the (M, chi) grid and store the results (once; returns self)."""
        if self._populated:
            raise RuntimeError("already populated; create a new SuperRadCloudPop for a different grid or boson")
        sr = compute_superrad(self._m, self._M_mid, self._chi_mid, self._mu_eV, self._spin, self._r_c_kpc)
        for name in _RESULTS:
            sr[name].setflags(write=False)
            setattr(self, "_" + name, sr[name])
        self._populated = True
        return self

    def _require_populated(self):
        if not self._populated:
            raise RuntimeError("not populated yet; call populate() first")

    populated = _readonly("populated")

    m          = _readonly("m")
    mu_eV      = _readonly("mu_eV")
    spin       = _readonly("spin")
    r_c_kpc    = _readonly("r_c_kpc")
    M_edges    = _readonly("M_edges")
    chi_edges  = _readonly("chi_edges")
    M_mid      = _readonly("M_mid")
    chi_mid    = _readonly("chi_mid")
    dM         = _readonly("dM")
    dchi       = _readonly("dchi")
    hrd        = _result("hrd")
    tgw        = _result("tgw")
    tsr        = _result("tsr")
    fgw_dot    = _result("fgw_dot")
    fgw_static = _result("fgw_static")
    fgw_dyn0   = _result("fgw_dyn0")
    Mc0        = _result("Mc0")
    tsr_next   = _result("tsr_next")
    valid      = _result("valid")

    def distance_limits(self, h, tau_min, tau_max, t_lambda=None, fgw_dot_max=None, tau_em=None):
        """
        Distance intervals [kpc] with support on the (M, chi, h) grid, for BH ages between tau_min and tau_max [s];
        tau_em [s] is the electromagnetic decay time (see compute_distance_limits); None means GW emission alone.
        """
        self._require_populated()
        return compute_distance_limits(self._hrd, self._tgw, self._tsr, h, tau_min, tau_max, valid=self._valid,
                                       tsr_next=self._tsr_next, t_lambda=t_lambda,
                                       fgw_dot=self._fgw_dot, fgw_dot_max=fgw_dot_max, r_c_kpc=self._r_c_kpc, tau_em=tau_em)

    def summary(self):
        lines = ["SuperRadCloudPop",
                 f"  boson         : {'vector' if self._spin == 1 else 'scalar'}, mu = {self._mu_eV:.3e} eV, level m = {self._m}",
                 f"  M grid        : {len(self._M_mid)} cells with edges in [{self._M_edges[0]:g}, {self._M_edges[-1]:g}] Msun",
                 f"  chi grid      : {len(self._chi_mid)} cells with edges in [{self._chi_edges[0]:g}, {self._chi_edges[-1]:g}]",
                 f"  r_c           : {self._r_c_kpc} kpc",
                 f"  valid pairs   : {f'{int(self._valid.sum())}/{self._valid.size}' if self._populated else 'not populated yet'}"]
        return "\n".join(lines)

    def __repr__(self):
        return f"SuperRadCloudPop(m={self._m}, mu_eV={self._mu_eV:.3e}, spin={self._spin})"


# %% Example
if __name__ == "__main__":
    from bh_population import DiskBHPopulation

    pop = DiskBHPopulation()
    clouds = SuperRadCloudPop(1, 8e-13, 1, np.linspace(7.5, 18.5, 7), np.linspace(0.25, 0.95, 5))
    print(clouds.summary())
    clouds.populate()
    print(clouds.summary())
    lim = clouds.distance_limits(np.logspace(-26, -23, 4), pop.age_min, pop.age_max, fgw_dot_max=2e-12)
    print("distance intervals with support:", int((lim["d_hi"] > lim["d_lo"]).sum()), "| shape", lim["d_lo"].shape)
