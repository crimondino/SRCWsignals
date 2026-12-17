"""
Ingredients of the kinetic-mixing coupling epsilon of a vector (dark photon) cloud.

The coupling only matters where the electric field of the cloud is strong enough for photon-assisted Schwinger pair
production to be faster than the growth of the cloud: Gamma_pair / (alpha mu) >= 1 (Gamma_pair_fn). Where it is,
the cloud also loses mass by electromagnetic emission, with the decay time tau_EM = M / (eps^2 F(alpha)) (F_alpha,
tau_em) and the cloud mass of Mc_eps_full. These are used by strain_distribution_kinetic_mixing.py (m = 1 level) and
strain_distribution_auger.py (m = 2 level, where the cloud is disrupted instead).

Units: BH masses in Msun, times in seconds; natural units (eV) for the pair production.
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

from constants import alpha_em, e_charge, m_electron_eV

ALPHA_FIT_MAX = 0.5          # the fit of F(alpha) is valid up to about this alpha


# %% Cloud mass evolution
def F_alpha(alpha):
    """Kinetic-mixing electromagnetic emission efficiency (fit valid for alpha <~ 0.5)."""
    return 0.131 * alpha - 0.188 * alpha**2


def tau_em(alpha, t_M, eps):
    """tau_EM = Mc / L_EM = M / (eps^2 F(alpha)) [s]; t_M = G M / c^3 of the initial BH [s]."""
    return t_M / (eps**2 * F_alpha(alpha))


def Mc_eps_full(t, tgw, tau_em, Mc_sat=1.0):
    """Cloud mass at the time t after saturation with GW and electromagnetic emission (written with e^(-t/tau_EM) and
    expm1 for numerical stability)."""
    t = np.asarray(t, dtype=float)
    return Mc_sat * tgw * np.exp(-t / tau_em) / (tgw - tau_em * np.expm1(-t / tau_em))


# %% Pair production
def Efield_fn(epsilon, alpha, mu, Nocc):
    """Electric field [eV^2] of the superradiance cloud (mu in eV, Nocc the number of bosons in the cloud)."""
    return 1.0 / np.sqrt(np.pi) * epsilon * alpha**1.5 * mu**2 * np.sqrt(Nocc)


def Gamma_pair_fn(epsilon, mu, alpha, Nocc):
    """Pair production rate [eV] from photon-assisted Schwinger production."""
    E_field = Efield_fn(epsilon, alpha, mu, Nocc)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        exp_factor = 4.0 * m_electron_eV**6 * mu**2 / (e_charge * E_field)**4
        return alpha_em / (2.0 * np.pi) * e_charge * E_field / m_electron_eV * np.exp(-exp_factor)
