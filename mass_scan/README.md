# mass_scan/

Scripts that compute the strain distributions of the dark-photon (vector boson) superradiant clouds for **many boson masses**,
one `.npz` file per mass. They produce the data of the [Zenodo record](https://doi.org/10.5281/zenodo.25290265) for the level `m = 1`
(1011); the `m = 2` (2122) scans are in `../auger_evo_m2/`. Each script is a single process that uses one CPU: the full scan is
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
from 4.8 to 2418 Hz), with `END` exclusive as in a Python slice. The same two arguments are used by the four scripts. For example, the masses 0 to 49:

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

## Using the results

The notebooks of the repository read the scans from `../scan_data/` (see "Data" in the main README). To plot the files of a new scan, put its folders there
(`scan_output_1d/...` or `scan_output_2d/...`, with the names of the table above).
