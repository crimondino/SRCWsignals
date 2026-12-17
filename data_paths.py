"""
Where the data that is not in this repository is: the outputs of the cluster scans, published on Zenodo
(https://doi.org/10.5281/zenodo.25290265).

Download the archives of the record and unzip them in the folder scan_data/ of this repository (it is ignored by git), so
that it contains scan_output_1d/ and scan_output_2d/. The notebooks that use the scans import their folders from here;
see "Data" in the README.
"""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "scan_data"
SCAN_1D = DATA_DIR / "scan_output_1d"
SCAN_2D = DATA_DIR / "scan_output_2d"

if not (SCAN_1D.is_dir() and SCAN_2D.is_dir()):
    raise FileNotFoundError(
        f"the scan data is not in '{DATA_DIR}' (it needs scan_output_1d/ and scan_output_2d/): download the record "
        "https://doi.org/10.5281/zenodo.25290265 and unzip its archives there, see 'Data' in the README")
