"""
Example use of the SRCWsignals classes. Run it cell by cell in VS Code
(Run Cell / Shift+Enter on the '# %%' markers) or as a plain script.
"""

# %% Imports
import sys
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = Path.cwd() / "dev" if (Path.cwd() / "dev").is_dir() else Path.cwd()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import matplotlib.pyplot as plt

from bh_population import DiskBHPopulation

# %% Build the disk BH population (any parameter can be overridden, e.g. m_max=30)
pop = DiskBHPopulation()
print(pop.summary())

# %% Sanity check: every pdf integrates to 1
M    = np.logspace(np.log10(pop.m_min), np.log10(pop.m_max), 20001)
chi  = np.linspace(pop.chi_min, pop.chi_max, 2001)
age  = np.linspace(pop.age_min_gyr, pop.age_max_gyr, 2001)
rho  = np.linspace(0.0, 60.0 * pop.r_d_kpc, 200001)

print(f"∫ p(M) dM         = {np.trapezoid(pop.mass_pdf(M), M):.6f}")
print(f"∫ p(chi) dchi     = {np.trapezoid(pop.spin_pdf(chi), chi):.6f}")
print(f"∫ p(age) dage     = {np.trapezoid(pop.age_pdf(age), age):.6f}")
print(f"∫ n(rho) d^2x     = {np.trapezoid(pop.surface_density(rho) * 2 * np.pi * rho, rho):.6f}")

# %% Look at the components
fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
ax[0].loglog(M, pop.mass_pdf(M));                         ax[0].set(xlabel="M [Msun]", ylabel="p(M)")
ax[1].plot(chi, pop.spin_pdf(chi));                       ax[1].set(xlabel="chi", ylabel="p(chi)")
ax[2].plot(age, pop.age_pdf(age));                        ax[2].set(xlabel="age [Gyr]", ylabel="p(age)")
r = np.linspace(0.0, 15.0, 500)
ax[3].plot(r, pop.rotation_velocity(r));         ax[3].set(xlabel="rho [kpc]", ylabel="v_phi [km/s]")
ax[3].axvline(pop.r_obs_kpc, ls=":", c="gray")
fig.tight_layout()
plt.show()
