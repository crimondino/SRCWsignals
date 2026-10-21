"""
Galactic disk black-hole population.

DiskBHPopulation bundles everything the event-rate calculation needs to know
about the disk BHs: expected number, pdfs of mass, spin and age, the velocity
field, and the spatial density with the observer position.

Every pdf is normalized to 1 over its range, so the number density of BHs per
unit (M, chi, age, position) is

    normalization * mass_pdf(M) * spin_pdf(chi) * age_pdf(age) * surface_density(rho)
"""

import numpy as np

from constants import kpc_cm


class DiskBHPopulation:
    """
    Parameters (all optional; defaults are the fiducial disk model)
    ----------
    n_total        : number of BHs in the Galaxy
    disk_fraction  : fraction of them in the disk
    m_min, m_max   : BH mass range [Msun]
    mass_index     : dN/dM ∝ M^-mass_index  (2.35 is Salpeter)
    chi_min, chi_max : flat spin distribution range
    age_min_gyr, age_max_gyr : flat age distribution range [Gyr]
    r_d_kpc        : exponential disk scale length [kpc]
    r_obs_kpc      : observer Galactocentric radius, in the disk plane [kpc]
    sigma_kms      : isotropic Gaussian velocity dispersion of the BHs [km/s]
    v_phi_obs_kms  : observer's circular velocity [km/s]
    """

    def __init__(self,
                 n_total=1e8, disk_fraction=0.85,
                 m_min=5.0, m_max=20.0, mass_index=2.35,
                 chi_min=0.0, chi_max=1.0,
                 age_min_gyr=0.0, age_max_gyr=10.0,
                 r_d_kpc=2.15, r_obs_kpc=8.0,
                 sigma_kms=float(np.sqrt(np.pi / 8.0) * 50.0), v_phi_obs_kms=240.0):
        self.n_total       = n_total
        self.disk_fraction = disk_fraction
        self.m_min, self.m_max, self.mass_index = m_min, m_max, mass_index
        self.chi_min, self.chi_max = chi_min, chi_max
        self.age_min_gyr, self.age_max_gyr = age_min_gyr, age_max_gyr
        self.r_d_kpc, self.r_obs_kpc = r_d_kpc, r_obs_kpc
        self.sigma_kms, self.v_phi_obs_kms = sigma_kms, v_phi_obs_kms

    # ------------------------------------------------------------------
    # Normalization and derived geometry
    # ------------------------------------------------------------------
    @property
    def normalization(self):
        """Expected number of BHs in the disk."""
        return self.n_total * self.disk_fraction

    @property
    def r_d_cm(self):
        return self.r_d_kpc * kpc_cm

    @property
    def r_obs_cm(self):
        return self.r_obs_kpc * kpc_cm

    @property
    def r_tilde_obs(self):
        """Observer radius in units of the disk scale length."""
        return self.r_obs_kpc / self.r_d_kpc

    # ------------------------------------------------------------------
    # Distributions
    # ------------------------------------------------------------------
    def mass_pdf(self, M):
        """Normalized pdf of the BH mass [Msun^-1]."""
        M = np.asarray(M, dtype=float)
        k = self.mass_index - 1.0
        norm = k / (self.m_min**-k - self.m_max**-k)
        return np.where((M >= self.m_min) & (M <= self.m_max), norm * M**-self.mass_index, 0.0)

    def spin_pdf(self, chi):
        """Normalized flat pdf of the BH spin."""
        chi = np.asarray(chi, dtype=float)
        return np.where((chi >= self.chi_min) & (chi <= self.chi_max),
                        1.0 / (self.chi_max - self.chi_min), 0.0)

    def age_pdf(self, age_gyr):
        """Normalized flat pdf of the BH age [Gyr^-1] (constant formation rate)."""
        age = np.asarray(age_gyr, dtype=float)
        return np.where((age >= self.age_min_gyr) & (age <= self.age_max_gyr),
                        1.0 / (self.age_max_gyr - self.age_min_gyr), 0.0)

    def surface_density(self, rho_kpc):
        """Normalized exponential-disk surface density [kpc^-2]; integrates to 1 over the plane."""
        rho = np.asarray(rho_kpc, dtype=float)
        return np.exp(-rho / self.r_d_kpc) / (2.0 * np.pi * self.r_d_kpc**2)

    @staticmethod
    def rotation_velocity(rho_kpc):
        """Mean azimuthal BH velocity [km/s] at Galactocentric radius rho [kpc] (Eq. 10)."""
        rho = np.asarray(rho_kpc, dtype=float)
        return np.where(rho < 0.2,
                        265.0 - 1875.0 * (rho - 0.2)**2,
               np.where(rho < 1.8,
                        225.0 + 15.625 * (rho - 1.8)**2,
               np.where(rho < 5.8,
                        225.0 + 3.75 * (rho - 1.8),
                        240.0)))

    # ------------------------------------------------------------------
    def summary(self):
        return "\n".join([
            "DiskBHPopulation",
            f"  normalization : {self.normalization:.3e} BHs "
            f"({self.n_total:.1e} x {self.disk_fraction})",
            f"  mass          : dN/dM ∝ M^-{self.mass_index} on [{self.m_min}, {self.m_max}] Msun",
            f"  spin          : flat on [{self.chi_min}, {self.chi_max}]",
            f"  age           : flat on [{self.age_min_gyr}, {self.age_max_gyr}] Gyr",
            f"  velocity      : rotation curve, sigma = {self.sigma_kms:.1f} km/s, "
            f"observer v_phi = {self.v_phi_obs_kms} km/s",
            f"  spatial       : exponential disk, r_d = {self.r_d_kpc} kpc, "
            f"observer at {self.r_obs_kpc} kpc",
        ])

    def __repr__(self):
        return f"DiskBHPopulation(normalization={self.normalization:.3e})"
