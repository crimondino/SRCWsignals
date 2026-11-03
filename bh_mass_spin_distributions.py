"""
Mass and spin distributions of the black holes of a population, and the types of population (BH_POPULATION_TYPES).

A distribution is an immutable object that is normalized to 1 over its range when it is created. Every mass and spin
distribution has the interface of MassSpinDistribution: the ranges m_range [Msun] and chi_range, the pdfs mass_pdf(M) and
spin_pdf(chi) (the marginals, if the mass and spin are correlated), the joint pdf(M, chi), the weights of the cells of
a grid in the integrals over the mass and spin, and a description for the summary of the population.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# %% Mass and spin distributions that are independent
@dataclass(frozen=True)
class PowerLawMass:
    """Mass pdf dN/dM ∝ M^-index on [m_min, m_max] [Msun] (index = 2.35 is Salpeter)."""
    m_min: float
    m_max: float
    index: float
    _norm: float = field(init=False, repr=False)

    def __post_init__(self):
        if not 0 < self.m_min < self.m_max:
            raise ValueError(f"need 0 < m_min < m_max, got m_min={self.m_min}, m_max={self.m_max}")
        if self.index == 1:
            raise ValueError("index = 1 is not supported (the mass pdf normalization diverges)")
        k = self.index - 1.0
        object.__setattr__(self, "_norm", k / (self.m_min**-k - self.m_max**-k))

    @property
    def m_range(self):
        return self.m_min, self.m_max

    def pdf(self, M):
        """Normalized pdf of the BH mass [Msun^-1]."""
        M = np.asarray(M, dtype=float)
        return np.where((M >= self.m_min) & (M <= self.m_max), self._norm * M**-self.index, 0.0)

    @property
    def mean_mass(self):
        """Mean BH mass [Msun]."""
        k = 2.0 - self.index
        integral = np.log(self.m_max / self.m_min) if k == 0 else (self.m_max**k - self.m_min**k) / k
        return self._norm * integral

    def describe(self):
        return f"dN/dM ∝ M^-{self.index} on [{self.m_min}, {self.m_max}] Msun"


@dataclass(frozen=True)
class FlatSpin:
    """Flat spin pdf on [chi_min, chi_max]."""
    chi_min: float
    chi_max: float
    _norm: float = field(init=False, repr=False)

    def __post_init__(self):
        if not 0 <= self.chi_min < self.chi_max <= 1:
            raise ValueError(f"need 0 <= chi_min < chi_max <= 1, got chi_min={self.chi_min}, chi_max={self.chi_max}")
        object.__setattr__(self, "_norm", 1.0 / (self.chi_max - self.chi_min))

    @property
    def chi_range(self):
        return self.chi_min, self.chi_max

    def pdf(self, chi):
        """Normalized pdf of the BH spin."""
        chi = np.asarray(chi, dtype=float)
        return np.where((chi >= self.chi_min) & (chi <= self.chi_max), self._norm, 0.0)

    @property
    def mean_spin(self):
        """Mean BH spin."""
        return 0.5 * (self.chi_min + self.chi_max)

    def describe(self):
        return f"flat on [{self.chi_min}, {self.chi_max}]"


# %% Tabulated mass and spin distributions
class _Tabulated:
    """Pdf given by its values `pdf` at the increasing points `x` (linear interpolation between them, zero outside), normalized to 1 on creation."""

    def __init__(self, x, pdf):
        x, pdf = np.array(x, dtype=float), np.array(pdf, dtype=float)
        if x.ndim != 1 or x.shape != pdf.shape or x.size < 2 or np.any(np.diff(x) <= 0) or np.any(pdf < 0):
            raise ValueError("need 1D arrays of the same length (at least 2) with increasing x and a non-negative pdf")
        norm = np.trapezoid(pdf, x)                       # exact for the linear interpolation
        if not norm > 0:
            raise ValueError("the pdf is zero everywhere")
        self._x, self._pdf = x, pdf / norm
        self._x.setflags(write=False)
        self._pdf.setflags(write=False)

    def _pdf_at(self, x):
        x = np.asarray(x, dtype=float)
        return np.interp(x, self._x, self._pdf, left=0.0, right=0.0)

    @property
    def _mean(self):
        # exact integral of x * pdf(x) for the linear interpolation: on each segment [a, b], (b - a) [(2a + b) f_a + (a + 2b) f_b] / 6
        a, b, fa, fb = self._x[:-1], self._x[1:], self._pdf[:-1], self._pdf[1:]
        return float(np.sum((b - a) * ((2 * a + b) * fa + (a + 2 * b) * fb)) / 6.0)


class TabulatedMass(_Tabulated):
    """Mass pdf tabulated at the masses `mass` [Msun], on [mass[0], mass[-1]]."""

    @property
    def m_range(self):
        return float(self._x[0]), float(self._x[-1])

    def pdf(self, M):
        """Normalized pdf of the BH mass [Msun^-1]."""
        return self._pdf_at(M)

    @property
    def mean_mass(self):
        """Mean BH mass [Msun]."""
        return self._mean

    def describe(self):
        return f"tabulated ({self._x.size} points) on [{self._x[0]:g}, {self._x[-1]:g}] Msun"


class TabulatedSpin(_Tabulated):
    """Spin pdf tabulated at the spins `spin`, on [spin[0], spin[-1]]."""

    def __init__(self, x, pdf):
        super().__init__(x, pdf)
        if not (0 <= self._x[0] and self._x[-1] <= 1):
            raise ValueError("the spins must be in [0, 1]")

    @property
    def chi_range(self):
        return float(self._x[0]), float(self._x[-1])

    def pdf(self, chi):
        """Normalized pdf of the BH spin."""
        return self._pdf_at(chi)

    @property
    def mean_spin(self):
        """Mean BH spin."""
        return self._mean

    def describe(self):
        return f"tabulated ({self._x.size} points) on [{self._x[0]:g}, {self._x[-1]:g}]"


# %% Joint distributions of the mass and spin
class MassSpinDistribution:
    """
    Base of the joint distributions of the BH mass and spin. A subclass sets m_range and chi_range and implements pdf(M, chi),
    the joint pdf (M and chi broadcast against each other), mass_pdf(M) and spin_pdf(chi), its marginals, and describe(), the
    list of (name, text) pairs that describe the distribution.
    """

    @property
    def mean_mass(self):
        """Mean BH mass [Msun], integrated numerically from mass_pdf (a subclass can provide the exact value)."""
        M = np.geomspace(*self.m_range, 20001)
        return float(np.trapezoid(M * self.mass_pdf(M), M))

    @property
    def mean_spin(self):
        """Mean BH spin, integrated numerically from spin_pdf (a subclass can provide the exact value)."""
        chi = np.linspace(*self.chi_range, 20001)
        return float(np.trapezoid(chi * self.spin_pdf(chi), chi))

    def cell_weights(self, M_mid, dM, chi_mid, dchi):
        """Weights of the cells with midpoints M_mid, chi_mid and widths dM, dchi (1D arrays) in the integrals over the mass
        and spin: the joint pdf at the midpoint times the area of the cell, shape (n_M, n_chi)."""
        return self.pdf(M_mid[:, None], chi_mid[None, :]) * dM[:, None] * dchi[None, :]


class Independent(MassSpinDistribution):
    """Independent mass and spin: the joint pdf is the product of the mass pdf of `mass` and the spin pdf of `spin`."""

    def __init__(self, mass, spin):
        self._mass, self._spin = mass, spin
        self.m_range, self.chi_range = mass.m_range, spin.chi_range

    def mass_pdf(self, M):
        return self._mass.pdf(M)

    def spin_pdf(self, chi):
        return self._spin.pdf(chi)

    def pdf(self, M, chi):
        return self._mass.pdf(M) * self._spin.pdf(chi)

    @property
    def mean_mass(self):
        return self._mass.mean_mass

    @property
    def mean_spin(self):
        return self._spin.mean_spin

    def cell_weights(self, M_mid, dM, chi_mid, dchi):
        return (self._mass.pdf(M_mid) * dM)[:, None] * (self._spin.pdf(chi_mid) * dchi)[None, :]

    def describe(self):
        return [("mass", self._mass.describe()), ("spin", self._spin.describe())]


# %% Types of population
SALPETER_INDEX = 2.35      # dN/dM ∝ M^-2.35

DATA_DIR = Path(__file__).resolve().parent / "data"


def default_bbh_gwtc5():
    """Mass and spin distributions of a single BH from the Default BBH model of GWTC-5.0 (central values at z = 0, masses cut to 5-40 Msun),
    read from data/LVK_BH_population/gwtc5_default_bbh_mass_spin.npz, which is written by dev/LVK_BH_population/reproduce_lvk_central_values.ipynb.
    The mass and the spin are independent in this model."""
    with np.load(DATA_DIR / "LVK_BH_population" / "gwtc5_default_bbh_mass_spin.npz") as f:
        return Independent(TabulatedMass(f["mass"], f["mass_pdf"]), TabulatedSpin(f["spin"], f["spin_pdf"]))


# The distribution of each type of BH population, as a function without arguments that creates it.
BH_POPULATION_TYPES = {
    "reference":              lambda: Independent(PowerLawMass(5.0, 20.0, SALPETER_INDEX), FlatSpin(0.0, 1.0)),
    "medium spin":            lambda: Independent(PowerLawMass(5.0, 20.0, SALPETER_INDEX), FlatSpin(0.0, 0.5)),
    "low spin":               lambda: Independent(PowerLawMass(5.0, 20.0, SALPETER_INDEX), FlatSpin(0.0, 0.3)),
    "high mass":              lambda: Independent(PowerLawMass(5.0, 30.0, SALPETER_INDEX), FlatSpin(0.0, 1.0)),
    "high mass, medium spin": lambda: Independent(PowerLawMass(5.0, 30.0, SALPETER_INDEX), FlatSpin(0.0, 0.5)),
    "Default BBH, GWTC-5.0":  default_bbh_gwtc5,
}
