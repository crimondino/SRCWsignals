"""
Consistent unit constants for SuperRad.

superrad/units.py defines, for units="physical", tunit = 4.920551932748678e-06 s (meant to be G Msun / c^3) and
muunit = 7.48548859e9 (meant to be (eV / hbar) G Msun / c^3). They are not mutually consistent: tunit is 0.10% below
G Msun / c^3 = 4.925490947e-06 s and muunit is 0.03% above its exact value, so SuperRad's boson-at-rest GW frequency
mu muunit / (pi tunit) is 0.13% above mu / (pi hbar), and the coupling alpha = mu muunit M is 0.03% too large. For
units="physical+alpha" only tunit enters, and it shifts the times and frequencies by 0.10%.

Importing this module replaces `set_units` in every SuperRad module that uses it by a version that takes
tunit = G Msun / c^3 and muunit = (eV / hbar) tunit from constants.py, leaving all other constants as they are.
It is applied by compute_superrad.py, which must be imported before any SuperRad object is built. The growth-time
tables in data/ were computed with SuperRad's original tunit, so their times are 0.10% short.
"""

import sys
from pathlib import Path

try:
    _HERE = Path(__file__).resolve().parent
except NameError:                                  # interactive window without __file__
    _HERE = Path.cwd() / "dev" if (Path.cwd() / "dev").is_dir() else Path.cwd()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from constants import eV_over_hbar_s, GMsun_over_c3_s

import superrad.units
import superrad.boson_couplings
import superrad.full_evo_waveform
import superrad.matched_waveform
import superrad.spin_down

_SUPERRAD_MODULES = (superrad.boson_couplings, superrad.full_evo_waveform, superrad.matched_waveform,
                     superrad.spin_down)
_set_units_original = superrad.units.set_units


def set_units_consistent(units, Mbh0):
    """superrad.units.set_units with tunit = G Msun / c^3 and muunit = (eV / hbar) G Msun / c^3."""
    tunit, Punit, dunit, hbar, muunit = _set_units_original(units, Mbh0)
    if units in ("physical", "physical+alpha"):
        tunit = GMsun_over_c3_s
        if units == "physical":
            muunit = eV_over_hbar_s * GMsun_over_c3_s
    return tunit, Punit, dunit, hbar, muunit


def apply():
    """Use the consistent constants in SuperRad (idempotent)."""
    superrad.units.set_units = set_units_consistent
    for module in _SUPERRAD_MODULES:
        module.set_units = set_units_consistent


apply()
