"""
Helpers for the strain upper limits of the CW searches: load a tabulated frequency-dependent upper limit h0_min,
look up the threshold at a frequency, and integrate a dn/(dlogh dnu) distribution above it. They are used to count
the signals above the upper limits (lvk_limits.py, rescale_Nev.py, plot_Nev_vs_mass.ipynb).
"""

import numpy as np


def load_h0_min_table(path, col=1):
    """
    Load a frequency-dependent h0 threshold table (freq [Hz], strain...). `col` is the 1-indexed data
    column after the frequency column to use as the threshold. Comment lines may start with '#' or '%'.
    """
    data = np.loadtxt(path, comments=("%", "#"), delimiter=None)
    if data.ndim == 1:
        data = data[None, :]
    order = np.argsort(data[:, 0], kind="stable")
    return data[order, 0], data[order, col]


def resolve_bin_widths(freqs, bin_width_arg):
    """
    Per-entry bin width [Hz] for a sorted tabulated-frequency array. bin_width_arg is a constant float
    (every entry gets that width) or "auto" (each entry's width is the gap to the next tabulated
    frequency; the last entry reuses the preceding gap).
    """
    freqs = np.asarray(freqs)
    if bin_width_arg == "auto":
        if len(freqs) < 2:
            return np.full(len(freqs), 1.0)
        diffs = np.diff(freqs)
        widths = np.empty(len(freqs))
        widths[:-1] = diffs
        widths[-1] = diffs[-1]
        return widths
    return np.full(len(freqs), float(bin_width_arg))


def lookup_h0_min(freq_arr, table_freq, table_h0min, bin_widths):
    """
    Per-point frequency-dependent h0_min lookup for freq_arr. table_freq entries are the lower edge of a
    bin bin_widths[i] Hz wide: bin i covers [table_freq[i], table_freq[i] + bin_widths[i]). freq_arr
    points that fall in a gap between tabulated bins get NaN (no search sensitivity there).
    """
    idx = np.searchsorted(table_freq, freq_arr, side="right") - 1
    idx = np.clip(idx, 0, len(table_freq) - 1)
    in_bin = (freq_arr >= table_freq[idx]) & (freq_arr < table_freq[idx] + bin_widths[idx])
    return np.where(in_bin, table_h0min[idx], np.nan)


def _trapz_edges(x_arr, y_arr, lo, hi):
    """Trapezoidal integral of y_arr(x_arr) restricted to [lo, hi], with linearly interpolated values at
    the (possibly non-grid-aligned) edges."""
    lo, hi = max(lo, x_arr[0]), min(hi, x_arr[-1])
    if hi <= lo:
        return 0.0
    inside = x_arr[(x_arr > lo) & (x_arr < hi)]
    x = np.concatenate(([lo], inside, [hi]))
    y = np.concatenate(([np.interp(lo, x_arr, y_arr)], np.interp(inside, x_arr, y_arr), [np.interp(hi, x_arr, y_arr)]))
    return float(np.trapezoid(y, x=x))


def integrate_over_h0_variable(freq_arr, h0_arr, result, h0_min_arr, h0_max):
    """
    dN/dnu(freq) [1/Hz]: at each freq_arr point, integrate result(freq, h0) over log(h0) from that point's
    (possibly NaN) h0_min_arr threshold up to h0_max. NaN/out-of-range entries contribute zero.
    """
    log_h0, log_h0_max = np.log(h0_arr), np.log(h0_max)
    dNdnu = np.zeros(len(freq_arr))
    for i, h0_min_i in enumerate(h0_min_arr):
        if np.isfinite(h0_min_i) and h0_min_i < h0_max:
            dNdnu[i] = _trapz_edges(log_h0, result[i, :], np.log(h0_min_i), log_h0_max)
    return dNdnu
