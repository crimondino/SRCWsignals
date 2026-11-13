"""
Maximum time t_lambda after saturation allowed by the axion decay constant f_a for a scalar (axion) cloud.

The self-interaction of the axion field (the coupling lambda ~ mu^2 / f_a^2) makes the cloud lose mass by the bosenova-like
processes faster than the gravitational-wave emission alone when f_a is small. The cloud keeps its usual evolution (the one of the
GW emission) for a time

    t_lambda = tau_GW / (A_m (M_Pl / f_a)^4 - 1),

    A_m = a_m alpha^9 (1 + sqrt(1 - chi^2)) (tau_GW mu c^2 / hbar) (M_c^s / M)^2 / log(M^2 / M_Pl^2),

    with a_1 = 4e-7 for the m = 1 level and a_2 = 1.9e-9 for the m = 2 level,

with alpha = G M mu / (hbar c) the gravitational coupling, tau_GW the GW decay time of the cloud, M the initial BH mass, M_c^s the mass of the cloud at
saturation and A a dimensionless constant that depends on the BH mass and spin through these quantities. t_lambda is only defined for
f_a < A_m^(1/4) M_Pl: for larger decay constants the cloud is not disrupted at any time and t_lambda is infinite.

f_a is given in units of M_Pl = G^(-1/2) = sqrt(hbar c / G) = 1.22e19 GeV (hbar = c = 1), so that (M_Pl / f_a)^4 is the inverse fourth power of the number given.
M^2 / M_Pl^2 = G M^2 / (hbar c); the logarithm is the natural one.

Units: BH masses in Msun, times in seconds; natural units (eV) for mu.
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

from constants import G_cgs, M_sun, c_cgs, eV_to_g, hbar_eV_s

A_PREFACTOR = {1: 4e-7, 2: 1.9e-9}                          # the numerical constant in A of each level m
hbar_cgs = hbar_eV_s * eV_to_g * c_cgs**2                   # hbar [erg s] (1 eV = eV_to_g c^2 erg)
M_Pl_GeV = np.sqrt(hbar_cgs * c_cgs / G_cgs) / eV_to_g * 1e-9   # the unit of fa, G^(-1/2) = sqrt(hbar c / G) [GeV]


# %% Dimensionless constant A
def A_scalar(clouds):
    """
    The dimensionless constant A of the cloud at every (M, chi) of the grid of a populated SuperRadCloudPop `clouds` of a scalar boson (m = 1 or 2),
    an array with shape (n_M, n_chi): NaN at the pairs without a cloud. f_a < A^(1/4) in units of G^(-1/2) is the condition for t_lambda to be finite.
    """
    if clouds.spin != 0:
        raise ValueError("t_lambda_scalar is for scalar bosons (spin = 0)")
    mu = clouds.mu_eV
    M = clouds.M_mid[:, None]                                       # initial BH mass [Msun], (n_M, 1)
    chi = clouds.chi_mid[None, :]                                   # (1, n_chi)
    valid = clouds.valid
    alpha = (G_cgs * M * M_sun / c_cgs**3) * mu / hbar_eV_s         # G M mu / (hbar c), (n_M, 1)
    log_GM2 = np.log(G_cgs * (M * M_sun)**2 / (hbar_cgs * c_cgs))   # log(G M^2 / (hbar c)) = 2 log(M / M_Planck), (n_M, 1)
    tgw_mu = np.where(valid, clouds.tgw, np.nan) * mu / hbar_eV_s   # tau_GW mu c^2 / hbar (mu = the rest energy in eV), (n_M, n_chi)
    cloud_fraction = np.where(valid, clouds.Mc0, np.nan) / M        # M_c / M at saturation, (n_M, n_chi)
    return A_PREFACTOR[clouds.m] * alpha**9 * (1.0 + np.sqrt(1.0 - chi**2)) * tgw_mu * cloud_fraction**2 / log_GM2


# %% Threshold time
def t_lambda_scalar(clouds, fa):
    """
    t_lambda [s] for the decay constants fa [G^(-1/2)] (scalar or 1D array) on the (M, chi) grid of a populated SuperRadCloudPop `clouds` of a
    scalar boson in the m = 1 or m = 2 level. Returns an array with shape (n_M, n_chi) for a scalar fa, or (n_fa, n_M, n_chi) for an array of
    decay constants (the shape that strain_distribution takes for t_lambda).

    t_lambda = tau_GW / (A / fa^4 - 1) where fa < A^(1/4), infinite where fa >= A^(1/4) (the coupling does not disrupt the cloud; also for
    fa = inf, no coupling), and NaN at the (M, chi) pairs without a cloud. A small decay constant (a strong coupling) gives a short t_lambda,
    which goes to zero with fa.
    """
    fa_arr = np.asarray(fa, dtype=float)
    if np.any(~(fa_arr > 0)):
        raise ValueError("fa must be positive (in units of G^(-1/2); inf means no coupling)")
    A = A_scalar(clouds)                                            # (n_M, n_chi)
    fa4 = (fa_arr**4).reshape(fa_arr.shape + (1, 1))                # (..., 1, 1)
    tgw = np.where(clouds.valid, clouds.tgw, np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = A / fa4                                             # A_m (M_Pl / f_a)^4, (..., n_M, n_chi)
        t_lam = np.where(ratio > 1.0, tgw / (ratio - 1.0), np.inf)
    return np.where(clouds.valid, t_lam, np.nan)


# %% Example
if __name__ == "__main__":
    from superrad_cloud_pop import SuperRadCloudPop

    M_edges = np.geomspace(3.0, 30.0, 11)
    chi_edges = np.linspace(0.0, 1.0, 9)
    clouds = SuperRadCloudPop(1, 8e-13, 0, M_edges, chi_edges).populate()
    print(clouds.summary())
    A = A_scalar(clouds)
    i, j = 5, 4
    print(f"M = {clouds.M_mid[i]:.2f} Msun, chi = {clouds.chi_mid[j]:.3f}, tau_GW = {clouds.tgw[i, j]:.3e} s, A = {A[i, j]:.3e}, A^(1/4) = {A[i, j]**0.25:.3e} G^(-1/2)")
    fa = A[i, j]**0.25 * np.array([0.1, 0.5, 0.9, 0.99, 1.0, 2.0])
    t_lam = t_lambda_scalar(clouds, fa)
    print("t_lambda shape:", t_lam.shape)
    for f, t in zip(fa, t_lam[:, i, j]):
        print(f"   fa = {f:.3e} G^(-1/2): t_lambda = {t:.3e} s")

    # fa vs mu for t_lambda = 1e10 yr, for a BH of 10 Msun and spin 0.9 (a single narrow (M, chi) cell around the point)
    import matplotlib.pyplot as plt
    from constants import yr_s                                      # seconds in a year
    t_target = 1e10 * yr_s
    mus = np.geomspace(1e-13, 9e-12, 40)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for m, color in ((1, "C0"), (2, "C1")):
        inv_fa = np.full(mus.size, np.nan)                          # 1/fa [GeV^-1]
        for k, mu in enumerate(mus):
            c = SuperRadCloudPop(m, mu, 0, [9.99, 10.01], [0.899, 0.901]).populate()
            if c.valid[0, 0]:
                A, tgw = A_scalar(c)[0, 0], c.tgw[0, 0]
                inv_fa[k] = 1.0 / ((A / (1.0 + tgw / t_target))**0.25 * M_Pl_GeV)   # t_lambda = t_target  <=>  fa^4 = A / (1 + tau_GW / t_target)
        ax.plot(mus, inv_fa, color=color, label=f"$m = {m}$")
    ax.set(xscale="log", yscale="log", xlim=(1e-13, 9e-12), ylim=(0.5e-20, 1e-10), xlabel=r"$\mu$ [eV]", ylabel=r"$1/f_a$ [GeV$^{-1}$]",
           title=r"$t_\lambda = 10^{10}$ yr, $M = 10\,M_\odot$, $\chi = 0.9$")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.legend(title="$f_{AB}$ line", loc="upper right")
    plt.show()

# %%
