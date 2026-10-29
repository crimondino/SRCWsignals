"""Physical constants and unit conversions (cgs unless noted)."""

G_cgs     = 6.674e-8
c_cgs     = 2.998e10
c_kms     = 2.998e5
eV_to_g   = 1.783e-33
M_sun     = 1.989e33
kpc_cm    = 3.086e21
yr_s      = 3.156e7
Gyr_s     = 1e9 * yr_s
hbar_eV_s = 6.582119569e-16           # hbar [eV s] (CODATA 2018)
c_kpc_s   = c_cgs / kpc_cm            # speed of light [kpc/s]
m_electron_eV = 0.51099895e6          # electron mass [eV]
alpha_em      = 1.0 / 137.035999      # fine-structure constant
e_charge      = (4.0 * 3.141592653589793 * alpha_em) ** 0.5   # electron charge in natural (Heaviside-Lorentz) units
M_sun_eV      = M_sun / eV_to_g       # solar mass [eV]
r_obs_kpc   = 8.0 # SSB distance from Galactic center [kpc]
v_phi_obs_kms = 240.0 # SSB azimuthal velocity [km/s]
v_escape_MW_kms = 550.0 # Milky Way escape velocity [km/s]

# Exact constants used to make SuperRad's unit conversions consistent (see superrad_units.py).
GMsun_over_c3_s = 4.925490947e-6       # G Msun / c^3 [s] (nominal GM_sun = 1.32712440018e20 m^3/s^2, c = 299792458 m/s)
eV_over_hbar_s  = 1.0 / hbar_eV_s       # eV / hbar [1/s]
