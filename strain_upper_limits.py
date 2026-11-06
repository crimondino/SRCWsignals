"""
Strain upper limits of the CW searches, as a function of the GW frequency.

The files of an upper-limit folder (e.g. data/LVK_strain_UL) have comment lines starting with '#' (or '%') and rows with the frequency of the bin in the
first column and the upper limit h in another column: the column named 'h0_95' if a comment line lists the names of the columns, the second column
otherwise. The width of the frequency bins is given by a comment line ('## 1 Hz bins') or, if there is none, it is the spacing of the frequencies in the
file. The frequency is the center of the bin if the frequencies are offset by half a bin from a grid of multiples of the bin width (21.5 Hz for 1 Hz
bins), and the lower edge of the bin if they are on the grid (65.025 Hz for 0.025 Hz bins, 23.05 Hz for 0.05 Hz bins).

Units: frequencies in Hz.
"""

# %% Setup
import re
from pathlib import Path

import numpy as np


# %% Upper limits
def load_strain_upper_limits(folder):
    """
    The upper limits of every .txt file of `folder`, as a dictionary {file name: (f_lo, f_hi, h_ul)} with the lower and upper edges of the frequency
    bins [Hz] and the strain upper limits, 1D arrays (the bins that are not in the file, e.g. the excluded bands, are not covered).
    """
    out = {}
    for path in sorted(Path(folder).glob("*.txt")):
        text = path.read_text().splitlines()
        width, names = None, []
        for line in text:
            match = re.match(r"\s*#+\s*([0-9.eE+-]+)\s*Hz\s+bins", line)
            if match:
                width = float(match.group(1))
            if line.lstrip()[:1] in ("#", "%") and "h0_95" in line.split():           # the line with the names of the columns
                names = line.lstrip("#% \t").split()
        h_col = names.index("h0_95") if names else 1
        data = np.loadtxt(path, comments=("#", "%"), usecols=(0, h_col), ndmin=2)
        f, h = data[:, 0], data[:, 1]
        if width is None:                                                             # no width in the header: the spacing of the frequencies
            width = float(np.round(np.median(np.diff(np.unique(f))), 9))
        phase = np.abs(f / width - np.round(f / width))                              # distance to the nearest multiple of the bin width, in units of the width
        offset = np.median(phase)
        if np.isclose(offset, 0.5, atol=1e-6):
            lo = f - 0.5 * width                      # the frequency is the center of the bin
        elif np.isclose(offset, 0.0, atol=1e-6):
            lo = f                                    # the frequency is the lower edge of the bin
        else:
            raise ValueError(f"the frequencies of '{path}' are not at the centers or the lower edges of bins of {width} Hz")
        out[path.name] = (lo, lo + width, h)
    return out


def strongest_upper_limit(upper_limits, freq):
    """
    The smallest strain upper limit (the strongest) among the bins that contain the frequency `freq` [Hz] in all the files of `upper_limits` (the output of
    load_strain_upper_limits); NaN if no file has a bin that contains it.
    """
    values = [h[(lo <= freq) & (freq < hi)] for lo, hi, h in upper_limits.values()]
    values = np.concatenate(values) if values else np.array([])
    return float(values.min()) if values.size else np.nan


# %% Example
if __name__ == "__main__":
    upper_limits = load_strain_upper_limits(Path(__file__).resolve().parent / "data" / "LVK_strain_UL")
    for name, (lo, hi, h) in upper_limits.items():
        print(f"{name}: {len(h)} bins of {hi[0] - lo[0]:g} Hz in [{lo[0]:g}, {hi[-1]:g}] Hz, h_UL in [{h.min():.3e}, {h.max():.3e}]")
    for freq in (48.36, 200.0, 425.57, 1934.39, 5000.0):
        print(f"  strongest upper limit at {freq:g} Hz: {strongest_upper_limit(upper_limits, freq):.3e}")
