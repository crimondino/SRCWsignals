"""
Galactic disk black-hole population.

Units: distances in kpc, masses in Msun, times in seconds (velocities in km/s).

DiskBHPopulation bundles everything the event-rate calculation needs to know
about the disk BHs: expected number, pdfs of mass, spin and age, the velocity
field, and the spatial density. 

The mass and spin distributions and their ranges depend on the type of the population (BH_POPULATION_TYPES); the
age, spatial and velocity distributions are the same for all the types. Every pdf is normalized to 1 over its range,
so the number density of BHs per unit (M, chi, age, position) is

    n_total * mass_pdf(M) * spin_pdf(chi) * age_pdf(age) * surface_density(rho)
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, RectBivariateSpline

from constants import Gyr_s, r_obs_kpc, v_phi_obs_kms, v_escape_MW_kms
from bh_mass_spin_distributions import BH_POPULATION_N_TOTAL, BH_POPULATION_TYPES, N_TOTAL_DISK

R_D_KPC_DEFAULT = 2.15          # default disk scale length [kpc]
_SPATIAL_TABLE = Path(__file__).resolve().parent / "data" / "disk_spatial_integral_collapsed.npz"


@lru_cache(maxsize=1)
def _spatial_integral_table():
    """Table written by precompute_disk_spatial_integral.py, read once per process."""
    if not _SPATIAL_TABLE.exists():
        raise FileNotFoundError(f"'{_SPATIAL_TABLE}' not found; run precompute_disk_spatial_integral.py first")
    t = np.load(_SPATIAL_TABLE)
    return t["d_tilde"], t["r_obs_tilde"], t["H"], t["g"]


_SPATIAL_TABLE_KM = Path(__file__).resolve().parent / "data" / "disk_spatial_integral_kinetic_mixing.npz"


@lru_cache(maxsize=1)
def _spatial_integral_table_km():
    """Table written by precompute_disk_spatial_integral_kinetic_mixing.py, read once per process: the interpolant of
    ln R(d, a), the suppression of the spatial integral by the weight d / (d + a) (see spatial_integral_kinetic_mixing)."""
    if not _SPATIAL_TABLE_KM.exists():
        raise FileNotFoundError(f"'{_SPATIAL_TABLE_KM}' not found; run precompute_disk_spatial_integral_kinetic_mixing.py first")
    with np.load(_SPATIAL_TABLE_KM) as t:
        d, a, ln_R, r_obs_tilde = t["d_tilde"], t["a"], t["ln_R"], float(t["r_obs_tilde"])
    return RectBivariateSpline(np.log(d), np.log(a), ln_R, kx=3, ky=3, s=0), (float(a[0]), float(a[-1])), r_obs_tilde


def _parameter(name):
    """Read-only public access to the parameter <name> of the population."""
    return property(lambda self: self._args[name])


class DiskBHPopulation:
    """
    The population is immutable: parameters are fixed at construction (read-only
    attributes) and the pdf normalizations are computed once there.

    Parameters (all optional; defaults are the fiducial disk model)
    ----------
    bh_type        : type of the population, a key of BH_POPULATION_TYPES ('reference' by default; see bh_mass_spin_distributions.py for
                     the list). It sets the BH mass and spin ranges and the mass and spin pdfs, with their normalizations
    n_total        : number of BHs in the disk (default: that of the type of the population: 1e8 BHs in the Galaxy x 0.85 in the disk, or
                     the one of BH_POPULATION_N_TOTAL, 4e4 for 'merger remnants')
    age_min, age_max : flat age distribution range [s]
    r_d_kpc        : exponential disk scale length [kpc]
    sigmav_kms     : isotropic Gaussian velocity dispersion of the BHs [km/s]
    """

    def __init__(self,
                 bh_type="reference",
                 n_total=None,
                 age_min=0.0, age_max=10.0 * Gyr_s,
                 r_d_kpc=R_D_KPC_DEFAULT,
                 sigmav_kms=float(np.sqrt(np.pi / 8.0) * 50.0)):
        if bh_type not in BH_POPULATION_TYPES:
            raise ValueError(f"bh_type must be one of {list(BH_POPULATION_TYPES)}, got {bh_type!r}")
        if n_total is None:
            n_total = BH_POPULATION_N_TOTAL.get(bh_type, N_TOTAL_DISK)
        if n_total <= 0:
            raise ValueError(f"n_total must be positive, got {n_total}")
        if not 0 <= age_min < age_max:
            raise ValueError(f"need 0 <= age_min < age_max, got age_min={age_min}, age_max={age_max}")
        if r_d_kpc <= 0:
            raise ValueError(f"r_d_kpc must be positive, got {r_d_kpc}")
        if sigmav_kms <= 0:
            raise ValueError(f"sigmav_kms must be positive, got {sigmav_kms}")

        # the arguments of the constructor, in order: the only source of the parameters, of the pickling and of parameters
        self._args = dict(bh_type=bh_type, n_total=n_total, age_min=age_min, age_max=age_max, r_d_kpc=r_d_kpc,
                          sigmav_kms=sigmav_kms)

        # mass and spin distribution (normalized when it is created) and the normalizations of the other pdfs
        self._mass_spin = BH_POPULATION_TYPES[bh_type]()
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

    bh_type    = _parameter("bh_type")
    n_total    = _parameter("n_total")
    age_min    = _parameter("age_min")
    age_max    = _parameter("age_max")
    r_d_kpc    = _parameter("r_d_kpc")
    sigmav_kms = _parameter("sigmav_kms")

    # the mass and spin ranges of the type of the population
    m_min   = property(lambda self: self._mass_spin.m_range[0])
    m_max   = property(lambda self: self._mass_spin.m_range[1])
    chi_min = property(lambda self: self._mass_spin.chi_range[0])
    chi_max = property(lambda self: self._mass_spin.chi_range[1])

    # ------------------------------------------------------------------
    # Distributions
    # ------------------------------------------------------------------
    def mass_pdf(self, M):
        """Normalized pdf of the BH mass [Msun^-1] (the marginal of the joint pdf if the mass and spin are correlated)."""
        return self._mass_spin.mass_pdf(M)

    def spin_pdf(self, chi):
        """Normalized pdf of the BH spin (the marginal of the joint pdf if the mass and spin are correlated)."""
        return self._mass_spin.spin_pdf(chi)

    @property
    def mean_mass(self):
        """Mean BH mass of the population [Msun], over the whole mass range (no validity cut)."""
        return self._mass_spin.mean_mass

    @property
    def mean_spin(self):
        """Mean BH spin of the population, over the whole spin range (no validity cut)."""
        return self._mass_spin.mean_spin

    def mass_spin_pdf(self, M, chi):
        """Normalized joint pdf of the BH mass and spin [Msun^-1] (M and chi broadcast against each other): the product of
        mass_pdf and spin_pdf if the mass and spin are independent."""
        return self._mass_spin.pdf(M, chi)

    def mass_spin_weights(self, clouds):
        """
        Weights of the (M, chi) cells of `clouds` (a SuperRadCloudPop) in the integrals over the mass and spin of the BHs,
        shape (n_M, n_chi).
        """
        self.check_grid(clouds)
        return self._mass_spin.cell_weights(clouds.M_mid, clouds.dM, clouds.chi_mid, clouds.dchi)

    def age_pdf(self, age):
        """Normalized flat pdf of the BH age [s^-1] (constant formation rate)."""
        age = np.asarray(age, dtype=float)
        return np.where((age >= self.age_min) & (age <= self.age_max), self._age_norm, 0.0)

    def surface_density(self, rho_kpc):
        """Normalized exponential-disk surface density [kpc^-2]; integrates to 1 over the plane."""
        rho = np.asarray(rho_kpc, dtype=float)
        return self._disk_norm * np.exp(-rho / self.r_d_kpc)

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
        return np.where(bound, self._vel_norm * np.exp(-0.5 * (dv / self.sigmav_kms)**2), 0.0)

    def los_velocity_pdf_sym(self, v_los_kms, rho_kpc, alpha):
        """
        Symmetrized line-of-sight velocity pdf [(km/s)^-1], the average of los_velocity_pdf at v_los and -v_los
        (alpha is the observer-centred angle); the escape velocity cut is applied to each term.
        """
        v_los = np.asarray(v_los_kms, dtype=float)
        return 0.5 * (self.los_velocity_pdf(v_los, rho_kpc, alpha) + self.los_velocity_pdf(-v_los, rho_kpc, alpha))

    def check_grid(self, clouds):
        """Raises a ValueError unless the cell edges of the clouds (a SuperRadCloudPop) cover exactly the mass and
        spin ranges of the population."""
        for name, (lo, hi), edges in (("mass", self._mass_spin.m_range, clouds.M_edges),
                                      ("spin", self._mass_spin.chi_range, clouds.chi_edges)):
            if not (np.isclose(lo, edges[0], rtol=1e-9, atol=1e-12) and np.isclose(hi, edges[-1], rtol=1e-9, atol=1e-12)):
                raise ValueError(f"the {name} range of the population [{lo:g}, {hi:g}] does not match the grid of the clouds "
                                 f"[{edges[0]:g}, {edges[-1]:g}]; create the clouds on the mass and spin ranges of the population")

    def mass_spin_average(self, G, clouds):
        """
        Integral of G(M, chi) over the mass and spin distributions of the population, restricted to the (M, chi)
        pairs that are valid in `clouds`.
        """
        self.check_grid(clouds)
        valid = clouds.valid
        values = G(clouds.M_mid[:, None], clouds.chi_mid[None, :]) if callable(G) else G
        values = np.broadcast_to(np.asarray(values, dtype=float), valid.shape)
        return float(np.sum(np.where(valid, values * self.mass_spin_weights(clouds), 0.0)))

    def __reduce__(self):
        """Pickling (e.g. to send the population to the processes of a parallel calculation): the population is
        recreated from the arguments of the constructor, since the interpolation of the spatial integral cannot be pickled."""
        return (type(self), tuple(self._args.values()))

    @property
    def parameters(self):
        """The parameters of the population as a dictionary: the arguments of the constructor and the mass and spin
        ranges of its type."""
        return dict(self._args, m_min=self.m_min, m_max=self.m_max, chi_min=self.chi_min, chi_max=self.chi_max)

    @property
    def spatial_distance_range_kpc(self):
        """(d_min, d_max) [kpc]: the range of distances covered by the table of the spatial integral; there is no
        contribution to the spatial integrals from outside of it."""
        return self._d_tilde_lo * self.r_d_kpc, self._d_tilde_hi * self.r_d_kpc

    def spatial_integral_no_spread(self, d_min_kpc, d_max_kpc):
        """
        Spatial integral of the disk without velocity (frequency) spread, for sources between the
        distances d_min and d_max [kpc] (scalars or arrays).
        """
        a, b = np.broadcast_arrays(*(np.clip(np.asarray(d, dtype=float) / self.r_d_kpc, self._d_tilde_lo, self._d_tilde_hi)
                                     for d in (d_min_kpc, d_max_kpc)))
        nonempty = b > a
        if nonempty.all():
            return self._H_spline(b) - self._H_spline(a)
        out = np.zeros(nonempty.shape)
        if nonempty.any():                       # the spline is only evaluated for the non-empty intervals
            out[nonempty] = self._H_spline(b[nonempty]) - self._H_spline(a[nonempty])
        return out[()]

    def spatial_integral_kinetic_mixing(self, d_min_kpc, d_max_kpc, a):
        """
        Spatial integral of the disk without velocity (frequency) spread, as spatial_integral_no_spread, with the
        kinetic-mixing weight d / (d + a) = 1 / (1 + d_h tau_GW / (d tau_EM)) in the integrand (d in units of r_d), where
        a = (d_h / r_d) tau_GW / tau_EM >= 0. The arguments are scalars or arrays, broadcast together; a = 0 gives
        spatial_integral_no_spread.

        The integral up to the distance d is H(d) R(d, a), with H the spline of spatial_integral_no_spread and R(d, a) in
        [0, 1] from a table; below the range of a of the table R = 1 and above it R is proportional to 1 / a. The table is
        only available for the default r_obs / r_d.
        """
        R_spline, (a_lo, a_hi), r_obs_tilde = _spatial_integral_table_km()
        if not np.isclose(r_obs_kpc / self.r_d_kpc, r_obs_tilde, rtol=1e-9, atol=0.0):
            raise ValueError(f"the kinetic-mixing spatial integral is tabulated for r_obs/r_d = {r_obs_tilde:.4f} only, "
                             f"not {r_obs_kpc / self.r_d_kpc:.4f}")
        d0, d1 = np.broadcast_arrays(*(np.clip(np.asarray(d, dtype=float) / self.r_d_kpc, self._d_tilde_lo, self._d_tilde_hi)
                                       for d in (d_min_kpc, d_max_kpc)))
        a = np.broadcast_to(np.asarray(a, dtype=float), d0.shape)

        def integral(d, a):
            R = np.exp(R_spline.ev(np.log(d), np.log(np.clip(a, a_lo, a_hi))))
            with np.errstate(divide="ignore"):                   # R * a_hi / a is only used above the table
                R = np.where(a > a_hi, R * a_hi / a, np.where(a < a_lo, 1.0, R))
            return self._H_spline(d) * R

        nonempty = d1 > d0
        out = np.zeros(nonempty.shape)
        if nonempty.any():                       # the splines are only evaluated for the non-empty intervals
            out[nonempty] = integral(d1[nonempty], a[nonempty]) - integral(d0[nonempty], a[nonempty])
        return out[()]

    # ------------------------------------------------------------------
    def summary(self):
        lines = [f"DiskBHPopulation ({self.bh_type})", f"  n_total       : {self.n_total:.3e} BHs"]
        lines += [f"  {name:<14}: {text}" for name, text in self._mass_spin.describe()]
        lines += [f"  age           : flat on [{self.age_min / Gyr_s:g}, {self.age_max / Gyr_s:g}] Gyr",
                  f"  velocity      : rotation curve, sigma_v = {self.sigmav_kms:.1f} km/s",
                  f"  spatial       : exponential disk, r_d = {self.r_d_kpc} kpc"]
        return "\n".join(lines)

    def __repr__(self):
        return f"DiskBHPopulation(bh_type={self.bh_type!r}, n_total={self.n_total:.3e})"
