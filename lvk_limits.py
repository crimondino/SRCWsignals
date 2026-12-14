"""Population-averaged 95% strain limits for the event-count analyses."""
from pathlib import Path

import numpy as np
import dn_dhdf_binned as dhb

UL_DIR = Path(__file__).resolve().parent / "data" / "LVK_strain_UL"
# File, strain column (frequency is column 0), width, lower and upper edges in Hz.
UL_SPECS = (
    (UL_DIR / "ULTable_EAH_O3AS1_subBins_noDistSubBins.txt", 5, "0.05", 20, 800),
    (UL_DIR / "ULTable_EAH_O3ASHi_subBins_noDistSubBins.txt", 5, "0.05", 800, 1686),
    (UL_DIR / "hf_2201.00697_fig15_FH.txt", 1, "1.0", 10, 2048),
    (UL_DIR / "hf_2201.00697_fig15_SH.txt", 1, "0.025", 65, 350),
    (UL_DIR / "uls_powerflux_popave.txt", 1, "auto", 20, 2000),
)
EDGE_DECIMALS = 6


def load_ul(path, col, width, fmin, fmax):
    """(bin starts, h0_min, widths) of one table, restricted to starts in [fmin, fmax)."""
    freq, h0 = dhb.load_h0_min_table(path, col=col)
    widths = dhb.resolve_bin_widths(freq, width)
    if Path(path).name == "uls_powerflux_popave.txt":
        # The last row marks 2000 Hz. Do not extrapolate beyond the search.
        fmax = min(fmax, 2000.)
        expected = np.where(freq < 475, 0.0625, np.where(freq < 1475, 0.125, 0.25))
        if not np.array_equal(widths, expected):
            raise ValueError("Unexpected O4a PowerFlux bin widths or gaps")
    keep = (freq >= fmin) & (freq < fmax)
    return freq[keep], h0[keep], widths[keep]


def combine_ul(tables):
    """One (starts, h0_min, widths) table: lowest h0_min of all tables on every sub-interval."""
    edges = np.unique(np.round(np.concatenate([np.concatenate((s, s + w)) for s, _, w in tables]),
                           EDGE_DECIMALS))
    mids = 0.5 * (edges[:-1] + edges[1:])
    h0 = np.full(len(mids), np.inf)
    for s, h, w in tables:
        h_t = dhb.lookup_h0_min(mids, s, h, w)
        h0 = np.where(np.isfinite(h_t), np.minimum(h0, h_t), h0)
    covered = np.isfinite(h0)
    return edges[:-1][covered], h0[covered], np.diff(edges)[covered]
