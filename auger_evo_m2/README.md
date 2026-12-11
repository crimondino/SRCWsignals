# auger_evo_m2/

Self-contained folder for the strain distribution of the vector **m = 2 (2122) level with self-gravity (Auger)
mixing** with the 3233 level, Eq. (74) with the time evolution of App. B 1 of the draft
(`CW_superradiance_limits-draft-11-12-26.pdf`). Everything the code needs (the relevant `dev/` modules and data files)
is vendored here, so copying this folder alone, e.g. to a cluster, is enough.

## Contents

| File | Content |
|---|---|
| `strain_distribution_auger.py` | The Auger code: rates, balance timescales (`compute_auger_m2`), time evolution in balance, distance limits (`compute_distance_limits_balanced`), weighted spatial integral, the 1D (`strain_distribution_auger`) and 2D (`strain_freq_distribution_auger`) distributions, and the 2122-after-1011 clouds (`SuperRadCloudPopM1First`). Run it directly for a quick self-check. |
| `strain_distribution_auger_m2_m1first.ipynb` | 1D distribution with 2122 grown from the BH after 1011 saturation (the setup of the draft), with tests and plots. |
| `strain_freq_distribution_auger_m2.ipynb` | Same setup, plus the 2D strain–frequency distribution. |
| `vector_time_evolution.ipynb` | Time evolution of the 1011, 2122, 3233 levels with self-gravity (Sec. II B, Fig. 1 of the draft); source of the Auger coefficients. Saves its figure to `plots/` in this folder. |
| `sync_from_dev.sh` | Re-copies the vendored modules and data files below from `../` (`dev/`); rerun it in the repo after changing any of them, before copying this folder again. |
| `requirements.txt` | Python packages (`numpy`, `scipy`, `superrad`; `matplotlib` and `jupyter` for the notebooks). |
| `constants.py`, `plot_settings.py`, `superrad_units.py`, `bh_mass_spin_distributions.py`, `bh_population.py`, `t_lambda_scalar.py`, `t_lambda_vector.py`, `compute_distance_limits.py`, `compute_superrad.py`, `superrad_cloud_pop.py`, `strain_distribution.py`, `strain_freq_distribution.py` | Vendored copies of the `dev/` modules. **Do not edit them here**: edit them in `dev/` and rerun `sync_from_dev.sh`. |
| `data/*.npz` | Vendored copies of the tables: the disk spatial integral, the vector m = 2, 3 growth times and the GWTC-5.0 BH mass–spin distributions. The kinetic-mixing spatial-integral table is not included (the Auger code does not use it). |

`strain_distribution_auger.py` and the notebooks live only here: they are not copies, so edit them in this folder.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`plot_settings.py` (imported by the notebooks) uses LaTeX for the figure text (`text.usetex = True`); on a machine
without LaTeX, skip that import or set `matplotlib.rcParams["text.usetex"] = False`. The module itself does not plot.

## Running

```bash
python3 strain_distribution_auger.py        # self-check: Auger switched off reproduces strain_distribution
```

From Python, with this folder as the working directory (or on `sys.path`):

```python
from bh_population import DiskBHPopulation
from strain_distribution_auger import SuperRadCloudPopM1First, compute_auger_m2, strain_distribution_auger, fgw_dot_max_of
```

The notebooks find this folder whether they are opened from it, from `dev/` or from the repo root.
