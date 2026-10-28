"""Physical constants and unit conversions (cgs unless noted)."""

G_cgs     = 6.674e-8
c_cgs     = 2.998e10
c_kms     = 2.998e5
hbar      = 1.055e-27
eV_to_g   = 1.783e-33
M_sun     = 1.989e33
kpc_cm    = 3.086e21
yr_s      = 3.156e7
Gyr_s     = 1e9 * yr_s
hbar_eV_s = hbar / (eV_to_g * c_cgs**2)
c_kpc_s   = c_cgs / kpc_cm            # speed of light [kpc/s]
m_electron_eV = 0.51099895e6          # electron mass [eV]
alpha_em      = 1.0 / 137.035999      # fine-structure constant
e_charge      = (4.0 * 3.141592653589793 * alpha_em) ** 0.5   # electron charge in natural (Heaviside-Lorentz) units
M_sun_eV      = M_sun / eV_to_g       # solar mass [eV]
r_obs_kpc   = 8.0 # SSB distance from Galactic center [kpc]
v_phi_obs_kms = 240.0 # SSB azimuthal velocity [km/s]
v_escape_MW_kms = 550.0 # Milky Way escape velocity [km/s]

# SuperRad (superrad/units.py) converts a boson mass in eV to a GW frequency in Hz with muunit / tunit, where
# muunit = 7.48548859e9 is meant to be (eV/hbar) G Msun / c^3 and tunit = 4.920551932748678e-06 s is meant to be
# G Msun / c^3. The two are not mutually consistent (tunit is 0.10% below G Msun / c^3 = 4.925490947e-06 s and muunit
# is 0.03% above its exact value), so SuperRad's boson-at-rest frequency, mu muunit / (pi tunit), differs from
# mu / (pi hbar_eV_s) by this factor. Multiply the bare frequency nu_0 = mu / (pi hbar_eV_s) by it to compare with
# SuperRad's frequencies (fgw_static, fgw_dyn0, fgw_dot), which are all computed with these constants.
SUPERRAD_MUUNIT = 7.48548859e9 # [eV/hbar]
SUPERRAD_TUNIT  = 4.920551932748678e-06   # [s]
freq_unit_conversion = SUPERRAD_MUUNIT / SUPERRAD_TUNIT * hbar_eV_s
