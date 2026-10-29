"""
Galactic disk black-hole population.

Units: distances in kpc, masses in Msun, times in seconds (velocities in km/s).

DiskBHPopulation bundles everything the event-rate calculation needs to know
about the disk BHs: expected number, pdfs of mass, spin and age, the velocity
field, and the spatial density. 

Every pdf is normalized to 1 over its range, so the number density of BHs per
unit (M, chi, age, position) is

    n_total * mass_pdf(M) * spin_pdf(chi) * age_pdf(age) * surface_density(rho)
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from constants import Gyr_s, r_obs_kpc, v_phi_obs_kms, v_escape_MW_kms

R_D_KPC_DEFAULT = 2.15          # default disk scale length [kpc]
_SPATIAL_TABLE = Path(__file__).resolve().parent / "data" / "disk_spatial_integral_collapsed.npz"


@lru_cache(maxsize=1)
def _spatial_integral_table():
    """Table written by precompute_disk_spatial_integral.py, read once per process."""
    if not _SPATIAL_TABLE.exists():
        raise FileNotFoundError(f"'{_SPATIAL_TABLE}' not found; run precompute_disk_spatial_integral.py first")
    t = np.load(_SPATIAL_TABLE)
    return t["d_tilde"], t["r_obs_tilde"], t["H"], t["g"]


def _readonly(name):
    """Read-only public access to the private attribute _<name>."""
    return property(lambda self: getattr(self, "_" + name))


class DiskBHPopulation:
    """
    The population is immutable: parameters are fixed at construction (read-only
    attributes) and the pdf normalizations are computed once there.

    Parameters (all optional; defaults are the fiducial disk model)
    ----------
    n_total        : number of BHs in the disk (default: 1e8 BHs in the Galaxy x 0.85 in the disk)
    m_min, m_max   : BH mass range [Msun]
    mass_index     : dN/dM ∝ M^-mass_index  (2.35 is Salpeter)
    chi_min, chi_max : flat spin distribution range
    age_min, age_max : flat age distribution range [s]
    r_d_kpc        : exponential disk scale length [kpc]
    sigmav_kms     : isotropic Gaussian velocity dispersion of the BHs [km/s]
    """

    def __init__(self,
                 n_total=1e8 * 0.85,
                 m_min=5.0, m_max=20.0, mass_index=2.35,
                 chi_min=0.0, chi_max=1.0,
                 age_min=0.0, age_max=10.0 * Gyr_s,
                 r_d_kpc=R_D_KPC_DEFAULT,
                 sigmav_kms=float(np.sqrt(np.pi / 8.0) * 50.0)):
        if n_total <= 0:
            raise ValueError(f"n_total must be positive, got {n_total}")
        if not 0 < m_min < m_max:
            raise ValueError(f"need 0 < m_min < m_max, got m_min={m_min}, m_max={m_max}")
        if mass_index == 1:
            raise ValueError("mass_index = 1 is not supported (the mass pdf normalization diverges)")
        if not 0 <= chi_min < chi_max <= 1:
            raise ValueError(f"need 0 <= chi_min < chi_max <= 1, got chi_min={chi_min}, chi_max={chi_max}")
        if not 0 <= age_min < age_max:
            raise ValueError(f"need 0 <= age_min < age_max, got age_min={age_min}, age_max={age_max}")
        if r_d_kpc <= 0:
            raise ValueError(f"r_d_kpc must be positive, got {r_d_kpc}")
        if sigmav_kms <= 0:
            raise ValueError(f"sigmav_kms must be positive, got {sigmav_kms}")

        self._n_total = n_total
        self._m_min, self._m_max, self._mass_index = m_min, m_max, mass_index
        self._chi_min, self._chi_max = chi_min, chi_max
        self._age_min, self._age_max = age_min, age_max
        self._r_d_kpc = r_d_kpc
        self._sigmav_kms = sigmav_kms

        # pdf normalizations, computed once
        k = mass_index - 1.0
        self._mass_norm = k / (m_min**-k - m_max**-k)
        self._spin_norm = 1.0 / (chi_max - chi_min)
        self._age_norm  = 1.0 / (age_max - age_min)
        self._disk_norm = 1.0 / (2.0 * np.pi * r_d_kpc**2)
        self._vel_norm  = 1.0 / (np.sqrt(2.0 * np.pi) * sigmav_kms)

        # spatial integral: interpolate the table to this population's r_obs / r_d once, so that
        # spatial_integral_no_spread() only evaluates a single spline in the distance
        d_tab, r_tab, H_tab, g_tab = _spatial_integral_table()
        r_obs_tilde = r_obs_kpc / r_d_kpc
        if not r_tab[0] * (1 - 1e-9) <= r_obs_tilde <= r_tab[-1] * (1 + 1e-9):
            raise ValueError(f"r_obs/r_d = {r_obs_tilde:.4f} is outside the tabulated range "
                             f"[{r_tab[0]:.4f}, {r_tab[-1]:.4f}]; recompute the table with precompute_disk_spatial_integral.py")
        r_obs_tilde = float(np.clip(r_obs_tilde, r_tab[0], r_tab[-1]))
        self._H_spline = CubicHermiteSpline(d_tab, CubicSpline(r_tab, H_tab, axis=0)(r_obs_tilde),
                                            CubicSpline(r_tab, g_tab, axis=0)(r_obs_tilde))
        self._d_tilde_lo, self._d_tilde_hi = float(d_tab[0]), float(d_tab[-1])

    n_total    = _readonly("n_total")
    m_min      = _readonly("m_min")
    m_max      = _readonly("m_max")
    mass_index = _readonly("mass_index")
    chi_min    = _readonly("chi_min")
    chi_max    = _readonly("chi_max")
    age_min    = _readonly("age_min")
    age_max    = _readonly("age_max")
    r_d_kpc    = _readonly("r_d_kpc")
    sigmav_kms = _readonly("sigmav_kms")

    # ------------------------------------------------------------------
    # Distributions
    # ------------------------------------------------------------------
    def mass_pdf(self, M):
        """Normalized pdf of the BH mass [Msun^-1]."""
        M = np.asarray(M, dtype=float)
        return np.where((M >= self._m_min) & (M <= self._m_max), self._mass_norm * M**-self._mass_index, 0.0)

    def spin_pdf(self, chi):
        """Normalized flat pdf of the BH spin."""
        chi = np.asarray(chi, dtype=float)
        return np.where((chi >= self._chi_min) & (chi <= self._chi_max), self._spin_norm, 0.0)

    def age_pdf(self, age):
        """Normalized flat pdf of the BH age [s^-1] (constant formation rate)."""
        age = np.asarray(age, dtype=float)
        return np.where((age >= self._age_min) & (age <= self._age_max), self._age_norm, 0.0)

    def surface_density(self, rho_kpc):
        """Normalized exponential-disk surface density [kpc^-2]; integrates to 1 over the plane."""
        rho = np.asarray(rho_kpc, dtype=float)
        return self._disk_norm * np.exp(-rho / self._r_d_kpc)

    @staticmethod
    def rotation_velocity(rho_kpc):
        """Mean azimuthal BH velocity [km/s] at Galactocentric radius rho [kpc]."""
        rho = np.asarray(rho_kpc, dtype=float)
        return np.where(rho < 0.2,
                        265.0 - 1875.0 * (rho - 0.2)**2,
               np.where(rho < 1.8,
                        225.0 + 15.625 * (rho - 1.8)**2,
               np.where(rho < 5.8,
                        225.0 + 3.75 * (rho - 1.8),
                        240.0)))

    def los_velocity(self, rho_kpc, alpha):
        """
        Mean line-of-sight velocity of the disk BHs relative to the observer [km/s], at Galactocentric radius
        rho [kpc] and observer-centred azimuthal angle alpha on the disk (the angle of the spatial integral):
        [<v_phi>_sun - <v_phi>(rho) r_sun / rho] sin(alpha).
        """
        rho = np.asarray(rho_kpc, dtype=float)
        alpha = np.asarray(alpha, dtype=float)
        return (v_phi_obs_kms - self.rotation_velocity(rho) * r_obs_kpc / rho) * np.sin(alpha)

    def los_velocity_pdf(self, v_los_kms, rho_kpc, alpha):
        """
        Normalized pdf of the line-of-sight velocity distribution [(km/s)^-1] (alpha is the observer-centred angle).
        It is set to zero for BHs that are not bound to the Galaxy: in the Galactic frame the BH velocity is below
        the escape velocity, so that |v_los - v_phi_obs sin(alpha)| < v_escape_MW_kms.
        """
        v_los = np.asarray(v_los_kms, dtype=float)
        dv = v_los - self.los_velocity(rho_kpc, alpha)
        bound = np.abs(v_los - v_phi_obs_kms * np.sin(alpha)) < v_escape_MW_kms
        return np.where(bound, self._vel_norm * np.exp(-0.5 * (dv / self._sigmav_kms)**2), 0.0)

    def los_velocity_pdf_sym(self, v_los_kms, rho_kpc, alpha):
        """
        Symmetrized line-of-sight velocity pdf [(km/s)^-1], the average of los_velocity_pdf at v_los and -v_los
        (alpha is the observer-centred angle); the escape velocity cut is applied to each term.
        """
        v_los = np.asarray(v_los_kms, dtype=float)
        return 0.5 * (self.los_velocity_pdf(v_los, rho_kpc, alpha) + self.los_velocity_pdf(-v_los, rho_kpc, alpha))

    def los_velocity_galactocentric(self, rho_kpc, phi, d_kpc=None):
        """
        Mean line-of-sight velocity of the disk BHs relative to the observer [km/s], at Galactocentric radius rho [kpc]
        and Galactocentric azimuthal angle phi (d_kpc, the distance to the observer, is computed if not given).
        """
        rho = np.asarray(rho_kpc, dtype=float)
        phi = np.asarray(phi, dtype=float)
        if d_kpc is None:
            d_kpc = np.sqrt(np.maximum(rho**2 + r_obs_kpc**2 - 2.0 * rho * r_obs_kpc * np.cos(phi), 1e-30))
        return (v_phi_obs_kms * rho - self.rotation_velocity(rho) * r_obs_kpc) * np.sin(phi) / d_kpc

    def los_velocity_pdf_galactocentric(self, v_los_kms, rho_kpc, phi, d_kpc=None):
        """
        Normalized pdf of the line-of-sight velocity distribution [(km/s)^-1] (Galactocentric angle phi).
        """
        v_los = np.asarray(v_los_kms, dtype=float)
        dv = v_los - self.los_velocity_galactocentric(rho_kpc, phi, d_kpc)
        return self._vel_norm * np.exp(-0.5 * (dv / self._sigmav_kms)**2)

    def los_velocity_pdf_sym_galactocentric(self, v_los_kms, rho_kpc, phi, d_kpc=None):
        """
        Symmetrized line-of-sight velocity pdf [(km/s)^-1] (Galactocentric angle phi).
        """
        v_los = np.asarray(v_los_kms, dtype=float)
        mu = self.los_velocity_galactocentric(rho_kpc, phi, d_kpc)
        inv_sigma = 1.0 / self._sigmav_kms
        return 0.5 * self._vel_norm * (np.exp(-0.5 * ((v_los - mu) * inv_sigma)**2)
                                       + np.exp(-0.5 * ((v_los + mu) * inv_sigma)**2))

    def check_grid(self, clouds):
        """Raises a ValueError unless the cell edges of the clouds (a SuperRadCloudPop) cover exactly the mass and
        spin ranges of the population."""
        for name, (lo, hi), edges in (("mass", (self._m_min, self._m_max), clouds.M_edges),
                                      ("spin", (self._chi_min, self._chi_max), clouds.chi_edges)):
            if not (np.isclose(lo, edges[0], rtol=1e-9, atol=1e-12) and np.isclose(hi, edges[-1], rtol=1e-9, atol=1e-12)):
                raise ValueError(f"the {name} range of the population [{lo:g}, {hi:g}] does not match the grid of the clouds "
                                 f"[{edges[0]:g}, {edges[-1]:g}]; create the clouds on the mass and spin ranges of the population")

    def mass_spin_average(self, G, clouds):
        """
        Integral of G(M, chi) over the mass and spin distributions of the population, restricted to the (M, chi)
        pairs that are valid in `clouds` (a populated SuperRadCloudPop, i.e. the pairs that superradiate):

            int dchi dM  G(M, chi)  f_M(M)  f_chi(chi),    over the valid pairs only,

        G : callable G(M, chi), called once on the cell midpoints M with shape (n_M, 1) and chi with shape (1, n_chi)
            (it must broadcast to (n_M, n_chi)), or an array with the shape (n_M, n_chi) of the grid of the clouds.
        """
        self.check_grid(clouds)
        valid = clouds.valid
        values = G(clouds.M_mid[:, None], clouds.chi_mid[None, :]) if callable(G) else G
        values = np.broadcast_to(np.asarray(values, dtype=float), valid.shape)
        weights = ((self.mass_pdf(clouds.M_mid) * clouds.dM)[:, None]
                   * (self.spin_pdf(clouds.chi_mid) * clouds.dchi)[None, :])
        return float(np.sum(np.where(valid, values * weights, 0.0)))

    def __reduce__(self):
        """Pickling (e.g. to send the population to the processes of a parallel calculation): the population is
        recreated from its parameters, since the interpolation of the spatial integral cannot be pickled."""
        return (type(self), tuple(self.parameters.values()))

    @property
    def parameters(self):
        """The parameters of the population (the arguments of the constructor, in order) as a dictionary."""
        return dict(n_total=self._n_total, m_min=self._m_min, m_max=self._m_max, mass_index=self._mass_index,
                    chi_min=self._chi_min, chi_max=self._chi_max, age_min=self._age_min, age_max=self._age_max,
                    r_d_kpc=self._r_d_kpc, sigmav_kms=self._sigmav_kms)

    @property
    def spatial_distance_range_kpc(self):
        """(d_min, d_max) [kpc]: the range of distances covered by the table of the spatial integral; there is no
        contribution to the spatial integrals from outside of it."""
        return self._d_tilde_lo * self._r_d_kpc, self._d_tilde_hi * self._r_d_kpc

    def spatial_integral_no_spread(self, d_min_kpc, d_max_kpc):
        """
        Spatial integral of the disk without velocity (frequency) spread, for sources between the
        distances d_min and d_max [kpc] (scalars or arrays). The integrand only contains the spatial
        density: the integral over the observer-centred polar coordinates (d/r_d, alpha) of
        exp(-rho/r_d), with the observer at r_obs from constants.py. The mass, spin and age pdfs and
        the normalization of the population are not included.
        The distances are clipped to the tabulated range, i.e. there is no contribution from outside of it:
        the result is 0 when the whole interval lies outside of the range (or is empty).
        """
        a, b = np.broadcast_arrays(*(np.clip(np.asarray(d, dtype=float) / self._r_d_kpc, self._d_tilde_lo, self._d_tilde_hi)
                                     for d in (d_min_kpc, d_max_kpc)))
        nonempty = b > a
        if nonempty.all():
            return self._H_spline(b) - self._H_spline(a)
        out = np.zeros(nonempty.shape)
        if nonempty.any():                       # the spline is only evaluated for the non-empty intervals
            out[nonempty] = self._H_spline(b[nonempty]) - self._H_spline(a[nonempty])
        return out[()]

    # ------------------------------------------------------------------
    def summary(self):
        return "\n".join([
            "DiskBHPopulation",
            f"  n_total       : {self.n_total:.3e} BHs",
            f"  mass          : dN/dM ∝ M^-{self.mass_index} on [{self.m_min}, {self.m_max}] Msun",
            f"  spin          : flat on [{self.chi_min}, {self.chi_max}]",
            f"  age           : flat on [{self.age_min / Gyr_s:g}, {self.age_max / Gyr_s:g}] Gyr",
            f"  velocity      : rotation curve, sigma_v = {self.sigmav_kms:.1f} km/s",
            f"  spatial       : exponential disk, r_d = {self.r_d_kpc} kpc",
        ])

    def __repr__(self):
        return f"DiskBHPopulation(n_total={self.n_total:.3e})"
