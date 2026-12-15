# auger_evo_m2/

Self-contained folder for the strain distribution of the vector **m = 2 (2122) level with self-gravity (Auger)
mixing** with the 3233 level, Eq. (74) with the time evolution of App. B 1 of the draft
(`CW_superradiance_limits-draft-11-12-26.pdf`). Everything the code needs (the relevant `dev/` modules and data files)
is vendored here, so copying this folder alone, e.g. to a cluster, is enough.

## Contents

| File | Content |
|---|---|
| `strain_distribution_auger.py` | The Auger code: rates, balance timescales (`compute_auger_m2`), time evolution in balance, distance limits (`compute_distance_limits_balanced`), weighted spatial integral, the 1D (`strain_distribution_auger`) and 2D (`strain_freq_distribution_auger`) distributions, the 2122-after-1011 clouds (`SuperRadCloudPopM1First`), and the 1D distribution at finite kinetic mixing (`strain_distribution_auger_kinetic_mixing`, with the pair-production condition `pair_disrupted_m2`). Run it directly for a quick self-check. |
| `strain_distribution_auger_m2.ipynb` | 1D distribution with 2122 grown from the BH after 1011 saturation (the setup of the draft), with tests and plots. |
| `strain_freq_distribution_auger_m2.ipynb` | Same setup, plus the 2D strain–frequency distribution. |
| `vector_time_evolution.ipynb` | Time evolution of the 1011, 2122, 3233 levels with self-gravity (Sec. II B, Fig. 1 of the draft); source of the Auger coefficients. Saves its figure to `plots/` in this folder. |
| `run_strain_freq_scan_auger.py` | Cluster scan: the 2D distribution of the Auger 2122 level (after 1011) for a slice of the 2000 boson masses `np.geomspace(1e-13, 5e-12, 2000)`, reference population; `--status` lists the masses still missing. See "2D scan on Hyak" below. |
| `run_strain_freq_scan_auger.slurm` | SLURM job array (UW Hyak Klone) running that scan in 200 tasks of 10 masses. |
| `run_strain_scan_1d_auger.py` | Cluster scan: the 1D distribution of the same level on the same mass grid, for one BH population (`--pop`), to rescale the 2D reference to the other populations with `rescale_Nev.py`. See "1D scans on Hyak" below. |
| `slurm_1d/run_1d_<pop>.slurm` | One SLURM job array per population of the m = 1 N_events plot (`plot_Nev_vs_mass.ipynb`), each in 200 tasks of 10 masses. |
| `slurm_1d/run_1d_reference_abs2.slurm` | The `reference` scan with the Auger absorption coefficient `AUGER_ABS_2122_3233` multiplied by 2 (`--abs-factor 2`), into `scan_output_1d/vector_m2_pop/reference_abs2/`. |
| `run_strain_scan_1d_auger_kinetic_mixing.py` | Cluster scan: the 1D distribution of the same level at finite kinetic mixing ε, for the populations of the m = 1 finite-coupling scan, all in one file per mass. See "Finite kinetic mixing" below. |
| `slurm_1d/run_1d_kinetic_mixing.slurm` | SLURM job array running that scan in 200 tasks of 10 masses. |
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

## 2D scan on Hyak

`run_strain_freq_scan_auger.py` computes, for each boson mass of `np.geomspace(1e-13, 5e-12, 2000)` (f ≈ 48–2418 Hz),
the 2D distribution `strain_freq_distribution_auger` of the 2122 level grown after 1011 (`SuperRadCloudPopM1First`),
for the reference population (`DiskBHPopulation(bh_type="reference")`: Salpeter mass pdf on [5, 20] M⊙, flat spin
pdf on [0, 1]). Settings, at the top of the script: a 40 × 36 grid of (M, χ) cells, 40 strains in [1e-26, 1e-22],
50 frequencies, and a maximum spin-up rate of 1e-12 Hz/s at all masses (as in `cluster/`).

Output, with the layout of `cluster/run_strain_freq_scan.py`:

```
scan_output_2d/vector_m2_auger/idx<NNNN>_mu<mu>eV.npz
```

one file per mass, with the keys of `save_distribution` (read it with `strain_freq_distribution.load_distribution`)
plus `setup`, `n_valid` and `n_balanced` (the number of 2122 clouds and of those with a balanced phase).

Running it: the steps are in the header of `run_strain_freq_scan_auger.slurm` (copy the folder, edit the `<-- edit`
lines, activate your Python environment, test one mass, `sbatch run_strain_freq_scan_auger.slurm` from this folder). Locally one mass
takes 11–80 s and up to ~1.5 GB of memory, so the 2000 masses are ~1 CPU-day in total. Masses already saved are
skipped, so resubmitting the same array finishes an interrupted scan; `python3 run_strain_freq_scan_auger.py --status`
lists what is missing.

## 1D scans on Hyak

`run_strain_scan_1d_auger.py` computes the 1D distribution dn/dlog h of the same 2122-after-1011 level, with the
masses, strains, (M, χ) grid size, fdot_max and file names of the 2D scan (imported from `run_strain_freq_scan_auger.py`),
for one BH population at a time: `reference`, `medium_spin`, `low_spin`, `gwtc5_default`, `spin002`, `spin003`,
`spin005`, `spin01`, `spin02`, `merger_remnants` (the populations of the m = 1 plot of `plot_Nev_vs_mass.ipynb`).
`rescale_Nev.py` turns them into N_events: it rescales the 2D reference by the ratio of each population's 1D distribution
to the reference's, so the `reference` scan is needed for all the others.

Output, one folder per population, in the format of `rescale_Nev.load_1d` (a single population per file):

```
scan_output_1d/vector_m2_pop/<pop>/idx<NNNN>_mu<mu>eV.npz
```

Running it: `sbatch slurm_1d/run_1d_<pop>.slurm` from this folder, one script per population; the steps are in the
header of each script. Locally one mass takes ~45 s (~10 s where the population has no 2122 clouds);
`python run_strain_scan_1d_auger.py --status --pop <pop>` lists what is missing.

Variations (same grids and settings, own output folder): `--abs-factor F` multiplies the Auger absorption coefficient
`AUGER_ABS_2122_3233` (default outdir `scan_output_1d/vector_m2_pop/<pop>_abs<F>`; `slurm_1d/run_1d_reference_abs2.slurm` runs F = 2 for the
reference), and `--alpha-max A` keeps only the clouds with α_f < A, α_f of the BH after 2122 saturation (default outdir
`scan_output_1d/vector_m2_pop/<pop>_alphamax<A>`). Each file records `abs_factor`, `auger_abs`, `alpha_max` and `n_alpha_cut`.

## Finite kinetic mixing (1D scan on Hyak)

At finite kinetic mixing ε, a 2122 cloud is disrupted by e+e- pair production, and gives no signals, where the
photon-assisted Schwinger pair-production rate of the saturated cloud exceeds α μ (`pair_disrupted_m2`). This is the
m = 2 condition of `t_lambda_vector.py` (`t_lambda = 0` there): it is evaluated at saturation only, with no time
dependence, and the clouds below it are unchanged. Unlike `t_lambda_vector.py`, α is that of the BH after the 2122 cloud
has grown (`compute_auger_m2`'s `alpha_f`, after 1011 and 2122 saturation), not of the BH at birth; this raises the
threshold ε by a median 1–5% (up to ~20% for the most spinning BHs). The number of bosons is that of the saturated 2122
cloud, as there.

`run_strain_scan_1d_auger_kinetic_mixing.py` computes `strain_distribution_auger_kinetic_mixing` on the grid of the
2D scan, for the populations of `cluster/run_strain_scan_1d_kinetic_mixing.py` (`reference`, `medium spin`,
`low spin`, `Default BBH, GWTC-5.0`, `spin01`, `spin02`) and ε = `np.geomspace(1e-13, 1e-5, 65)`. The condition
first disrupts clouds at ε ≈ 5e-13 (μ = 5e-12 eV) to ≈ 1e-7 (μ = 1e-13 eV), and none at 1e-13. Each cloud is computed
once and the disrupted ones are dropped for each ε, so the couplings add almost nothing to the run time.

Output, in the format of `cluster/run_strain_scan_1d_kinetic_mixing.py` (`dn_dlogh` of shape (n_pop, n_eps, n_h), with
`coupling`), which `rescale_Nev.load_1d` reads, plus the cloud counts (`n_valid`, `n_balanced`, `n_disrupted`):

```
scan_output_1d/vector_m2_kinetic_mixing/idx<NNNN>_mu<mu>eV.npz
```

N_events in the (μ, ε) plane, as for m = 1:

```python
rescale_Nev.n_events_scan("scan_output_2d/vector_m2_auger", "scan_output_1d/vector_m2_pop/reference",
                          "scan_output_1d/vector_m2_kinetic_mixing", table)
```

Running it: `sbatch slurm_1d/run_1d_kinetic_mixing.slurm` from this folder; the steps are in its header. Locally one
mass (all 6 populations and 65 couplings) takes 30–50 s; `python run_strain_scan_1d_auger_kinetic_mixing.py --status`
lists what is missing.
