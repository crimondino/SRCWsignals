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
r_obs_kpc   = 8.0 # SSB distance from Galactic center [kpc]
v_phi_obs_kms = 240.0 # SSB azimuthal velocity [km/s]
