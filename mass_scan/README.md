# mass_scan/

Scripts that compute the strain distributions of the dark-photon (vector boson) superradiant clouds for **many boson masses**,
one `.npz` file per mass. They produce the data of the [Zenodo record](https://doi.org/10.5281/zenodo.25290265) for the level `m = 1`
(1011); the scripts with `auger` in their name compute the `m = 2` (2122) level (see "`m = 2`" below). Each script is a single process that uses one CPU: the full scan is
split by mass index into independent runs, which can be run one after the other, or as separate jobs of any batch system.

## Scripts

| Script | Distribution | Output folder (inside `--outdir`) | Zenodo archive |
|---|---|---|---|
| `run_strain_freq_scan.py` | 2D `dn/(dlog h dν)`, reference BH population, 50 frequencies | `vector_m1/` | `scan_output_2d_vector_m1.zip` |
| `run_strain_freq_scan_lvk.py` | 2D, LVK BH population (GWTC-5.0 default BBH), 201 frequencies | `vector_m1_lvk/` | `scan_output_2d_vector_m1_lvk.zip` |
| `run_strain_scan_1d.py` | 1D `dn/dlog h`, several BH populations in one file | `--outdir` itself | `scan_output_1d_vector_m1_pop.zip` |
| `run_strain_scan_1d_kinetic_mixing.py` | 1D at finite kinetic mixing, several populations and couplings, full time evolution of the cloud | `vector_m1_kinetic_mixing/` | `scan_output_1d_vector_m1_kinetic_mixing.zip` |

The keys of the files are listed in the docstrings of the scripts (1D) and described in the Zenodo record (all of them).
`run_strain_freq_scan_lvk.py` and `run_strain_scan_1d_kinetic_mixing.py` import the grid from the first script of their kind,
so the four scans have the same masses, strains and `(M, χ)` grid.

The `m = 2` scripts, for the 2122 level grown after 1011 saturation in its self-gravity ("Auger") balanced phase with 3233 (`../strain_distribution_auger.py`):

| Script | Distribution | Output folder (inside `--outdir`) |
|---|---|---|
| `run_strain_freq_scan_auger.py` | 2D `dn/(dlog h dν)`, reference BH population | `vector_m2_auger/` |
| `run_strain_freq_scan_auger_lvk.py` | 2D, LVK BH population (GWTC-5.0 default BBH), computed directly instead of rescaled from the reference | `vector_m2_auger_gwtc5/` |
| `run_strain_scan_1d_auger.py` | 1D `dn/dlog h`, one BH population per run (`--pop`) | `--outdir` itself (default `scan_output_1d/vector_m2_pop/<pop>/`) |
| `run_strain_scan_1d_auger_kinetic_mixing.py` | 1D at finite kinetic mixing, several populations and couplings | `vector_m2_kinetic_mixing/` |

`run_strain_scan_1d_auger.py` and `run_strain_scan_1d_auger_kinetic_mixing.py` import the grid from `run_strain_freq_scan_auger.py`.

## Setup

From the repository root, with the packages of `requirements.txt` (the scans need `numpy`, `scipy` and `superrad`; `matplotlib` is for the notebooks):

```bash
pip install -r requirements.txt
```

The scripts import the modules of the repository, so they can be started from any folder. The scans need none of the data of the Zenodo record.

## Running

```bash
python run_strain_freq_scan.py START END [--outdir DIR]
```

`START` and `END` are indices into the grid of 2500 boson masses, `np.geomspace(1e-14, 5e-12, 2500)` eV (bare GW frequencies
from 4.8 to 2418 Hz), with `END` exclusive as in a Python slice. The same two arguments are used by all the scripts (the `m = 2` scripts have their own grid, see below). For example, the masses 0 to 49:

```bash
python run_strain_freq_scan.py 0 50 --outdir scan_output_2d
```

- **Output:** one file `idx<index>_mu<mass>eV.npz` per mass. Without `--outdir` the scripts write in this folder (`scan_output_2d/` or `scan_output_1d/`), which git ignores.
- **Resuming:** a mass whose file already exists is skipped, so a run that was killed (for example by a time limit) is started again with the same command.
- **The whole grid:** run all the slices, for example in a loop or as one job per slice:

  ```bash
  for start in $(seq 0 50 2450); do python run_strain_freq_scan.py $start $((start + 50)) --outdir scan_output_2d; done
  ```

Settings shared by the scans: vector boson, level `m = 1`, strains `np.logspace(-26, -22, 40)`, a `41 × 37` grid of edges in BH mass and spin,
and a maximum spin-up rate of 1e-12 Hz/s. They are constants at the top of `run_strain_freq_scan.py` and `run_strain_scan_1d.py`.

### Sizes used for the published data

The times are for one mass on a laptop, single process.

| Script | Slices used | Time per mass |
|---|---|---|
| `run_strain_freq_scan.py` | 250 jobs of 10 masses | ~2 minutes |
| `run_strain_freq_scan_lvk.py` | 500 jobs of 5 masses | up to ~20 minutes |
| `run_strain_scan_1d.py` | 25 jobs of 100 masses per set of populations | a few seconds |
| `run_strain_scan_1d_kinetic_mixing.py` | 50 jobs of 50 masses | ~25 s |
| `run_strain_freq_scan_auger.py` | 200 jobs of 10 masses | 11–80 s, up to ~1.5 GB of memory |
| `run_strain_freq_scan_auger_lvk.py` | 200 jobs of 10 masses | 4–50 s, up to ~1.5 GB of memory |
| `run_strain_scan_1d_auger.py` | 200 jobs of 10 masses per population | ~45 s (~10 s where the population has no 2122 clouds) |
| `run_strain_scan_1d_auger_kinetic_mixing.py` | 200 jobs of 10 masses | 30–50 s |

### 1D scan: the populations

`run_strain_scan_1d.py` computes the populations in `BH_TYPES` (at the top of the script) for every mass and saves them in the same file. The saved masses are skipped,
so **change `--outdir` together with `BH_TYPES`**. The published folders of the Zenodo record were produced in this way:

| Folder in `scan_output_1d/vector_m1_pop/` | `BH_TYPES` |
|---|---|
| `main/` | `reference`, `medium spin`, `low spin`, `Default BBH, GWTC-5.0` |
| `spin/` | `spin01`, `spin02`, `merger remnants` |
| `spin_low/` (the default `--outdir`, the current `BH_TYPES`) | `spin002`, `spin003`, `spin005` |

The populations are defined in `../bh_mass_spin_distributions.py`. Every population is computed with the number of BHs of the disk (8.5e7), except `merger remnants`, which has 4e4 BHs by default
(see "Population types" in the main README). `n_total` in a file is that number, or one number per population when they differ.

### Kinetic mixing

`run_strain_scan_1d_kinetic_mixing.py` computes the populations in `BH_TYPES` (`reference`, `medium spin`, `low spin`, `Default BBH, GWTC-5.0`, `spin01`, `spin02`)
at the 30 couplings `np.geomspace(5e-10, 3e-6, 30)`. The distribution at zero coupling, needed to rescale the 2D scan (`../rescale_Nev.py`), is that of
`run_strain_scan_1d.py`. A test of two masses:

```bash
python run_strain_scan_1d_kinetic_mixing.py 0 2 --outdir test_output
```

### `m = 2`

The `m = 2` scans run on 2000 boson masses, `np.geomspace(1e-13, 5e-12, 2000)` eV (bare GW frequencies from 48 to 2418 Hz), and
`np.geomspace(4e-14, 3e-12, 2000)` eV for `run_strain_freq_scan_auger_lvk.py` (19 to 1451 Hz): the reference population has no BHs above 20 M☉,
so its rescaling to the GWTC-5.0 population vanishes below ~2.4e-13 eV. The strains, the `(M, χ)` grid and the maximum spin-up rate are those of `m = 1`.
`--status` lists the masses that are still missing, for example:

```bash
python run_strain_freq_scan_auger.py --status --outdir scan_output_2d
```

`run_strain_scan_1d_auger.py` computes one population per run, `--pop` (`reference`, `medium_spin`, `low_spin`, `gwtc5_default`, `spin002`, `spin003`,
`spin005`, `spin01`, `spin02`, `merger_remnants`), so each population has its own folder. `../rescale_Nev.py` rescales the 2D reference by the ratio of each
population's 1D distribution to the reference's, so **the `reference` scan is needed for all the others**. Two variations, with their own default folder:
`--abs-factor F` multiplies the Auger absorption coefficient by `F` (`vector_m2_pop/<pop>_abs<F>/`), and `--alpha-max A` keeps only the clouds with
`α_f < A`, `α_f` of the BH after 2122 saturation (`vector_m2_pop/<pop>_alphamax<A>/`).

`run_strain_scan_1d_auger_kinetic_mixing.py` computes the populations in `BH_TYPES` (`reference`, `medium spin`, `low spin`, `Default BBH, GWTC-5.0`, `spin01`, `spin02`)
at the 65 couplings `np.geomspace(1e-13, 1e-5, 65)`. At `m = 2` the coupling enters only through the e+e- pair production of the saturated cloud
(`pair_disrupted_m2`): a disrupted cloud gives no signals and the others are unchanged. The distribution at zero coupling is that of
`run_strain_scan_1d_auger.py --pop reference`.

## Using the results

The notebooks of the repository read the scans from `../scan_data/` (see "Data" in the main README). To plot the files of a new scan, put its folders there
(`scan_output_1d/...` or `scan_output_2d/...`, with the names of the table above).
