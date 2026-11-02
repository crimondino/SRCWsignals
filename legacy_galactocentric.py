"""
Legacy line-of-sight velocity functions of the disk BHs in Galactocentric coordinates (rho, phi), kept as a reference.
The calculations use the observer-centred coordinates (d, alpha): DiskBHPopulation.los_velocity, los_velocity_pdf and
los_velocity_pdf_sym. All the functions take the population `pop` (a DiskBHPopulation) as their first argument.

Units: distances in kpc, velocities in km/s.
"""

import numpy as np

from constants import r_obs_kpc, v_phi_obs_kms


def los_velocity_galactocentric(pop, rho_kpc, phi, d_kpc=None):
    """
    Mean line-of-sight velocity of the disk BHs relative to the observer [km/s], at Galactocentric radius rho [kpc]
    and Galactocentric azimuthal angle phi (d_kpc, the distance to the observer, is computed if not given).
    """
    rho = np.asarray(rho_kpc, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if d_kpc is None:
        d_kpc = np.sqrt(np.maximum(rho**2 + r_obs_kpc**2 - 2.0 * rho * r_obs_kpc * np.cos(phi), 1e-30))
    return (v_phi_obs_kms * rho - pop.rotation_velocity(rho) * r_obs_kpc) * np.sin(phi) / d_kpc


def los_velocity_pdf_galactocentric(pop, v_los_kms, rho_kpc, phi, d_kpc=None):
    """Normalized pdf of the line-of-sight velocity distribution [(km/s)^-1] (Galactocentric angle phi)."""
    v_los = np.asarray(v_los_kms, dtype=float)
    dv = v_los - los_velocity_galactocentric(pop, rho_kpc, phi, d_kpc)
    return np.exp(-0.5 * (dv / pop.sigmav_kms)**2) / (np.sqrt(2.0 * np.pi) * pop.sigmav_kms)


def los_velocity_pdf_sym_galactocentric(pop, v_los_kms, rho_kpc, phi, d_kpc=None):
    """Symmetrized line-of-sight velocity pdf [(km/s)^-1], the average of the pdf at v_los and -v_los (Galactocentric angle phi)."""
    v_los = np.asarray(v_los_kms, dtype=float)
    return 0.5 * (los_velocity_pdf_galactocentric(pop, v_los, rho_kpc, phi, d_kpc)
                  + los_velocity_pdf_galactocentric(pop, -v_los, rho_kpc, phi, d_kpc))
