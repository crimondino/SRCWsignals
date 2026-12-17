# SRCWsignals

Continuous gravitational-wave (CW) signals from boson clouds around the Galactic population of stellar-mass black holes (BHs).
Ultralight bosons (scalar or vector) grow a cloud around a spinning BH by superradiance, and the cloud radiates monochromatic GWs.
This code computes the **ensemble of such signals** expected from the Milky Way disk, as a function of the boson mass:

- the **strain distribution** `dn/dlog h`: the number of signals per logarithmic strain interval and the cumulative number above a strain `h`;
- the **strain–frequency distribution** `dn/(dlog h dν)`, including the frequency spread from the BH velocities and the gravitational shift of the signal frequency.

The physical model, the equations and the results are described in the accompanying paper; this file only explains how the code is organised and used.

## Citation

If you use this code or the data of the Zenodo record, please cite our paper:

> *Constraints on dark photons from continuous wave superradiance searches*, Masha Baryakhtar, Ella Henry and Cristina Mondino. 

```bibtex
% BibTeX entry to be added once the paper is available
```

## Requirements

- Python 3 with `numpy`, `scipy` and `matplotlib`, and `jupyterlab` for the notebooks (`pip install -r requirements.txt`)
- [`superrad`](https://pypi.org/project/superrad/) for the cloud and waveform model
- a LaTeX installation, only for the plots (the style in `plot_settings.py` in the repository root uses it)

There is nothing to install: the modules in this folder import each other, so run Python from this folder or add it to `sys.path`.

## Data

The outputs of the cluster scans (the 1D and 2D strain distributions of every boson mass, about 35,000 `.npz` files, 528 MB zipped) are
not in this repository: they are in the Zenodo record [10.5281/zenodo.25290265](https://doi.org/10.5281/zenodo.25290265), which also describes their format.
The notebooks that plot them (`notebook_examples/example_strain_distribution.ipynb` with `SOURCE = "cluster"`,
`notebook_examples/example_strain_freq_distribution.ipynb`, `notebook_examples/plot_Nev_vs_mass.ipynb`) read them from the folder **`scan_data/`** in the root of this repository:

```
SRCWsignals/                 this repository
└── scan_data/               the data of the Zenodo record (ignored by git)
    ├── scan_output_1d/
    └── scan_output_2d/
```

To build it, download all the archives of the record, create `scan_data/` in the repository root and unzip them there (each one adds its folders to `scan_output_1d/` or `scan_output_2d/`):

```bash
mkdir scan_data
for f in /path/to/downloaded/scan_output_*.zip; do unzip -q "$f" -d scan_data; done
```

The location is set in `data_paths.py`; the notebooks stop with an error that says what is missing if the folder is not there.
Computing a distribution with the code needs no data from Zenodo.

## Quick start

```python
import numpy as np
from bh_population import DiskBHPopulation
from superrad_cloud_pop import SuperRadCloudPop
from strain_distribution import strain_distribution
from strain_freq_distribution import strain_freq_distribution

pop = DiskBHPopulation()                                  # fiducial ('reference') disk population; see below for the other types
M_edges = np.geomspace(pop.m_min, pop.m_max, 31)          # grid of cells in BH mass and spin that covers the population
chi_edges = np.linspace(pop.chi_min, pop.chi_max, 17)

# clouds of a vector boson of mass 8e-13 eV in the m = 1 level: runs SuperRad on the grid
clouds = SuperRadCloudPop(m=1, mu_eV=8e-13, spin=1, M_edges=M_edges, chi_edges=chi_edges).populate()

h = np.logspace(-26, -23, 20)                             # strains
dn_dlogh, nu0 = strain_distribution(pop, clouds, h, fgw_dot_max=2e-12)             # 1D distribution, bare frequency nu0 [Hz]
dn_dlogh_dnu, freq = strain_freq_distribution(pop, clouds, h, fgw_dot_max=2e-12)   # 2D distribution [1/Hz], frequency grid [Hz]
```

`strain_distribution(..., cumulative="both")` also returns the cumulative number of signals above each `h`.
`fgw_dot_max` is the maximum frequency drift of the search; leave it out for no cut.
The notebooks listed below show complete examples with plots.

## Layout

| File | Content |
|---|---|
| `bh_population.py` | `DiskBHPopulation`: number, mass, spin and age distributions, spatial density and velocity field of the disk BHs, and the observer. The mass and spin distributions follow the population type `bh_type` (`BH_POPULATION_TYPES`, see `bh_mass_spin_distributions.py`). |
| `bh_mass_spin_distributions.py` | The mass and spin distributions of the BHs (independent or joint) and the registry of population types, `BH_POPULATION_TYPES`. |
| `superrad_cloud_pop.py` | `SuperRadCloudPop`: the SuperRad quantities of the cloud (strain, GW and growth times, frequencies, ...) on a grid of BH masses and spins, for one boson (mass, spin, level `m = 1, 2`). |
| `compute_superrad.py` | The SuperRad calls behind `SuperRadCloudPop`, and the growth time of the next level, which limits the signals of the level below. |
| `compute_distance_limits.py` | The range of distances from which a signal is observable, from the age of the BHs, the cloud and GW times and the frequency drift. |
| `strain_distribution.py` | `strain_distribution`: the 1D strain distribution, optionally with a non-gravitational coupling. |
| `strain_distribution_kinetic_mixing.py` | `strain_distribution_kinetic_mixing`: an alternative 1D distribution of a vector boson, with the kinetic-mixing coupling `ε` included directly in the spatial integral (table `data/disk_spatial_integral_kinetic_mixing.npz`) instead of through the cutoff of `t_lambda_vector.py`. |
| `strain_freq_distribution.py` | `strain_freq_distribution`: the 2D distribution; `strain_freq_distribution_scan` runs a series of boson masses in parallel; `save_distribution` / `load_distribution` write and read the results (`.npz`). |
| `strain_distribution_auger.py` | The `m = 2` (2122) level of a vector boson in its self-gravity ("Auger") balanced phase with the 3233 level: the 2122 clouds grown after 1011 saturation (`SuperRadCloudPopM1First`), the balance timescales (`compute_auger_m2`), the 1D (`strain_distribution_auger`) and 2D (`strain_freq_distribution_auger`) distributions, and the 1D distribution at finite kinetic mixing (`strain_distribution_auger_kinetic_mixing`). Run it directly for a quick self-check. |
| `strain_upper_limits.py` | The strongest strain upper limit of the CW searches (files in `data/LVK_strain_UL`) in the frequency bin of a given GW frequency. |
| `lvk_limits.py` | The population-averaged strain upper limits used for the event counts (`UL_SPECS`), read with `load_ul` and merged into one table with `combine_ul`. |
| `dn_dhdf_binned.py` | Look-up of an upper limit at the frequencies of a 2D distribution (`lookup_h0_min`) and the integral of the distribution above it (`integrate_over_h0_variable`). |
| `rescale_Nev.py` | N_events as a function of the boson mass for any BH population and kinetic-mixing coupling, from the 2D scan of the reference population reweighted with the 1D scans (`n_events_scan`). |
| `t_lambda_vector.py` | Maximum cloud lifetime allowed by the kinetic-mixing coupling of a vector boson (used by `strain_distribution` through `coupling=`). |
| `precompute_disk_spatial_integral.py` | Writes the table of the spatial integral that `DiskBHPopulation` reads; only needed to regenerate `data/disk_spatial_integral_collapsed.npz`. |
| `precompute_disk_spatial_integral_kinetic_mixing.py` | The same for the spatial integral with kinetic mixing of `strain_distribution_kinetic_mixing.py` (`data/disk_spatial_integral_kinetic_mixing.npz`). |
| `precompute_disk_spatial_integral_thickness.py` | The same for a disk of finite thickness (`data/disk_spatial_integral_thickness.npz`), and `ThickDiskBHPopulation`, the population that reads it. |
| `superrad_units.py` | Makes the unit constants of SuperRad consistent (see below); imported by `compute_superrad.py`. |
| `constants.py` | Physical constants and the observer (position, velocity, Galactic escape velocity). |
| `data_paths.py` | The location of the data of the Zenodo record, `scan_data/` (see "Data" above). |
| `plot_settings.py` | The matplotlib style and the figure sizes of the plots. |

Notebooks, all in `notebook_examples/` (they find the modules, `data/` and `plots/` in the repository root themselves):
`example_strain_distribution.ipynb` (1D distributions), `example_finite_coupling.ipynb` (vector bosons with kinetic mixing),
`example_strain_freq_distribution.ipynb` (2D distributions), `example_disk_thickness.ipynb` (1D distributions for a disk of finite thickness),
`vector_time_evolution.ipynb` (time evolution of the 1011, 2122 and 3233 levels with self-gravity, the source of the Auger coefficients) and
`plot_Nev_vs_mass.ipynb` (N_events as a function of the boson mass, and in the plane of the boson mass and the kinetic mixing, from the scans).
They save their figures in `plots/`.

`mass_scan/` has the scripts that compute the distributions for many boson masses, one file per mass: the scans of the Zenodo record
(see `mass_scan/README.md`), and those of the `m = 2` level of `strain_distribution_auger.py`.

`data/` holds the pre-computed spatial integrals (`disk_spatial_integral_*.npz`: the thin disk, with kinetic mixing and for a disk of finite thickness),
the growth-time tables of the `m = 2` and `m = 3` levels (computed with SuperRad over a grid of `α` and BH spin), the GWTC-5.0 BH mass and spin distributions
(`LVK_BH_population/`, see "Population types"), the strain upper limits of the CW searches (`LVK_strain_UL/`), the existing dark-photon limits
(`dark_photon_limits/`) and, as examples, a few saved 2D distributions (`strain_freq_distribution/`).

## Population types

`DiskBHPopulation(bh_type=...)` selects the mass and spin distributions of the BHs; the age, spatial and velocity distributions are the same for all the types.
The types are the keys of `BH_POPULATION_TYPES` in `bh_mass_spin_distributions.py`. The first eleven have a power-law mass distribution (Salpeter, `dN/dM ∝ M^-2.35`)
and a flat spin distribution on the following ranges; the last two are tabulated.

| `bh_type` | mass range [M☉] | spin |
|---|---|---|
| `'reference'` (default) | 5–20 | flat, 0–1 |
| `'medium spin'` | 5–20 | flat, 0–0.5 |
| `'low spin'` | 5–20 | flat, 0–0.3 |
| `'spin02'` | 5–20 | flat, 0–0.2 |
| `'spin01'` | 5–20 | flat, 0–0.1 |
| `'spin005'` | 5–20 | flat, 0–0.05 |
| `'spin003'` | 5–20 | flat, 0–0.03 |
| `'spin002'` | 5–20 | flat, 0–0.02 |
| `'merger remnants'` | 5–20 | flat, 0.6–0.8 |
| `'high mass'` | 5–30 | flat, 0–1 |
| `'high mass, medium spin'` | 5–30 | flat, 0–0.5 |
| `'Default BBH, GWTC-5.0'` | 3–100 | tabulated, independent of the mass |
| `'Isolated Peak, GWTC-5.0'` | 3–100 | tabulated, correlated with the mass |

The number of BHs in the disk, `n_total`, is `1e8 × 0.85 = 8.5e7` (1e8 BHs in the Galaxy, 85% of them in the disk) for every type except `'merger remnants'`, the remnants of BH mergers,
which has `4e4`. These are the defaults, set in `bh_mass_spin_distributions.py` (`N_TOTAL_DISK`, `BH_POPULATION_N_TOTAL`); `DiskBHPopulation(..., n_total=...)` overrides them.

`'Default BBH, GWTC-5.0'` uses the mass and spin distributions of a single BH from the Default BBH model of the LVK GWTC-5.0 population analysis (central values at `z = 0`,
independent mass and spin), tabulated in `data/LVK_BH_population/gwtc5_default_bbh_mass_spin.npz`. The notebook `LVK_BH_population/reproduce_lvk_central_values.ipynb`
derives this file from the public popsummary files of the release (not included here); the packages that the notebooks of that folder need are in `LVK_BH_population/requirements.txt`.

`'Isolated Peak, GWTC-5.0'` is the single-BH distribution of the Isolated Peak model of the same analysis (a mixture of the ~10 M☉ peak and the continuum, central values), tabulated as a joint
distribution `f(M, χ)` on a grid in `data/LVK_BH_population/gwtc5_isolated_peak_mass_spin.npz`, derived in the same notebook. Unlike the other types the mass and the spin are **correlated** (the two
subpopulations have different spin distributions), so the joint pdf is not the product of its marginals.

The grid of the clouds must cover the mass and spin ranges of the chosen type.

## Conventions

- Units: BH masses in solar masses, distances in kpc, times in seconds, frequencies in Hz, boson masses in eV, velocities in km/s.
- `DiskBHPopulation` and `SuperRadCloudPop` are immutable: parameters are fixed at construction. The cloud population is created empty and
  `populate()` runs SuperRad once, which is the slow step; the distributions are fast to evaluate afterwards.
- The grid of the clouds must cover exactly the mass and spin ranges of the population (checked by the distribution functions).
- The 2D distribution is computed without a non-gravitational coupling for both spins.

## SuperRad unit constants

The constants `tunit` and `muunit` in `superrad/units.py` are slightly inconsistent with each other (0.1% and 0.03% from their exact values), which shifts the
frequencies by 0.13% and the coupling `α` by 0.03%. `superrad_units.py` replaces them by consistent values (`G M☉/c³` and `eV/ħ`) when
`compute_superrad.py` is imported; SuperRad itself is not modified. The growth-time tables in `data/` were computed with this correction.
Code that bypasses `compute_superrad.py` and calls SuperRad directly should `import superrad_units` first.

## License

The code is released under the MIT license (see `LICENSE`). Some files come from other sources and keep their original licenses and credit: the notebooks and
style files in `LVK_BH_population/figure_scripts/` (from the LVK population data release), the strain upper limits in `data/LVK_strain_UL/` and the
dark-photon limits in `data/dark_photon_limits/`, which are taken from the papers cited in the accompanying paper.
