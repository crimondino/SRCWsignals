# cluster/

Self-contained folder to run the vector-boson 2D strain-frequency scan (`run_strain_freq_scan.py`) on a cluster:
everything it needs (the relevant `dev/` modules and data files) is vendored here, so copying this folder alone is
enough.

## Contents

| File | Content |
|---|---|
| `run_strain_freq_scan.py` | The scan: the m = 1 superradiant level of a vector boson, zero kinetic mixing, reference BH population, for one slice `[start, end)` of the fixed logarithmically spaced boson-mass grid. |
| `run_strain_scan_1d.py` | The 1D scan: strain distributions of the m = 1 level of a vector boson for the BH populations in `BH_TYPES`, on the same mass grid; see "1D strain scan" below. |
| `run_task_1d.sh`, `submit_strain_scan_1d.sub` | HTCondor job wrapper and submit file of the 1D scan. |
| `run_strain_scan_1d_kinetic_mixing.py` | The 1D scan at finite kinetic mixing (full time evolution, `strain_distribution_kinetic_mixing.py`); see "1D strain scan at finite kinetic mixing" below. |
| `run_task_1d_km.sh`, `submit_strain_scan_1d_km.sub` | HTCondor job wrapper and submit file of that scan. |
| `run_strain_freq_scan_lvk.py` | The 2D scan of `run_strain_freq_scan.py` with the LVK BH population (GWTC-5.0 default BBH), saved in `scan_output_2d/vector_m1_lvk/`; see "2D scan of the LVK BH population" below. |
| `run_task_2d_lvk.sh`, `submit_strain_freq_scan_lvk.sub` | HTCondor job wrapper and submit file of that scan. |
| `run_task.sh` | HTCondor job wrapper: `cd`s to the EOS copy of this folder (`EOS_DIR`, hardcoded at the top), computes its own mass-index slice from `$(Process)` and `N_TASKS`, then runs `run_strain_freq_scan.py` there. Lives off EOS (e.g. on AFS), together with the `.sub` file — see "Submitting on CERN HTCondor" below. |
| `submit_strain_freq_scan.sub` | HTCondor submit file: `queue N_TASKS` jobs, one per slice. |
| `sync_from_dev.sh` | Re-copies the modules and data files below from `../` (`dev/`) into this folder; rerun it (in the repo, not on the cluster) after changing any of them, before copying `cluster/` again. |
| `requirements.txt` | Python packages needed (`numpy`, `scipy`, `superrad`). |
| `constants.py`, `bh_mass_spin_distributions.py`, `bh_population.py`, `compute_distance_limits.py`, `superrad_units.py`, `compute_superrad.py`, `superrad_cloud_pop.py`, `strain_freq_distribution.py`, `t_lambda_vector.py`, `strain_distribution.py`, `strain_distribution_kinetic_mixing.py` | Vendored copies of the `dev/` modules the scan imports. |
| `data/*.npz` | Vendored copies of the tables these modules need: the disk spatial integral (without and with the kinetic-mixing weight), the vector m = 2, 3 growth-time tables and the GWTC-5.0 BBH distribution. |
| `scan_output_2d/vector_m1/` | Default output directory (must exist; the script does not create it). |

## Setup on the cluster

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

(or the cluster's equivalent conda/module-based environment with the same three packages).

## Running

Directly (single-core; the script has no multiprocessing):

```bash
python3 run_strain_freq_scan.py 0 50 --outdir scan_output_2d
```

As an HTCondor job batch (after editing the `<-- edit` lines in `run_task.sh` — `EOS_DIR`, `N_TASKS`, environment
activation — and in `submit_strain_freq_scan.sub` — `request_memory`/`request_disk`, `queue N_TASKS`; `N_TASKS`
must match in both files):

```bash
condor_submit submit_strain_freq_scan.sub
```

A mass already saved in `scan_output_2d/vector_m1/` is skipped, so a killed or resubmitted task
picks up where it left off.

### Submitting on CERN HTCondor

CERN's standard schedds reject `/eos` paths used directly in a submit file (`executable`, `log`, `output`, `error`).
So this folder (code, `data/`, `venv/`, `scan_output_2d/`) stays on EOS, but `run_task.sh`/`test_task.sh`, the two
`.sub` files, and the `output/`, `error/`, `log/` directories they write to must live off EOS instead — e.g. on AFS.
`run_task.sh`/`test_task.sh` `cd` to the EOS copy (`EOS_DIR`, hardcoded at the top of each) once they start running,
which works fine since the restriction is only on the submit file's own fields, not on what the running job does.

## 1D strain scan

25 jobs of 100 masses each, saved in `scan_output_1d/vector_m1_pop/spin_low/` (one `.npz` per mass with all the populations; the
content is listed at the top of `run_strain_scan_1d.py`). The populations now run are `spin002`, `spin003` and
`spin005` (maximum spin 0.02, 0.03, 0.05). Earlier runs: `reference`, `medium spin`, `low spin`, `Default BBH, GWTC-5.0`
in `scan_output_1d/vector_m1_pop/main/`; `spin01`, `spin02`, `merger remnants` in `scan_output_1d/vector_m1_pop/spin/`. Masses already saved are skipped, so change the output folder (`OUTDIR` in `run_task_1d.sh`) together
with `BH_TYPES`. Quick test, in this folder with the environment active:

```bash
python3 run_strain_scan_1d.py 600 602
```

Submission, from an AFS folder holding `run_task_1d.sh`, `submit_strain_scan_1d.sub`, `output/`, `error/` and `log/`:

```bash
condor_submit submit_strain_scan_1d.sub
```

## 1D strain scan at finite kinetic mixing

50 jobs of 50 masses each, saved in `scan_output_1d/vector_m1_kinetic_mixing/`: one `.npz` per mass, with the same
file names as the zero-coupling scans, holding all the populations and couplings (content listed at the top of
`run_strain_scan_1d_kinetic_mixing.py`). Populations: `reference`, `medium spin`, `low spin`, `Default BBH, GWTC-5.0`,
`spin01`, `spin02`; couplings: 30 values, `np.geomspace(5e-10, 3e-6, 30)`. All the 2500 masses are run. The strain distributions at zero
coupling needed to rescale the 2d reference are those of the zero-coupling scans. About 10 s per mass in a single
thread. Quick test, in this folder with the environment active:

```bash
python3 run_strain_scan_1d_kinetic_mixing.py 0 2 --outdir test_output
```

Submission, from an AFS folder holding `run_task_1d_km.sh`, `submit_strain_scan_1d_km.sub`, `output/`, `error/` and
`log/` (`N_TASKS` in `run_task_1d_km.sh` must match the `queue` line of the submit file):

```bash
condor_submit submit_strain_scan_1d_km.sub
```

## Keeping this folder in sync with dev/

`dev/` is the source of truth; this folder holds plain copies, not symlinks (so it is a self-contained unit to
copy elsewhere). If any of the vendored files change, run `./sync_from_dev.sh` from inside the repo and copy
`cluster/` to the cluster again.

## 2D scan of the LVK BH population

`run_strain_freq_scan_lvk.py`: the m = 1 level at zero kinetic mixing, population `Default BBH, GWTC-5.0`, all 2500 masses,
with the strains and maximum spin-up rate of the reference scan, saved in `scan_output_2d/vector_m1_lvk/`. It uses 201
frequencies per mass instead of 50 (the wider frequency range of this population is not resolved with 50). It takes up to
~20 minutes per mass, much longer than for the reference population, hence 500 jobs of 5 masses (`workday` queue). Submission, from an AFS
folder holding `run_task_2d_lvk.sh`, `submit_strain_freq_scan_lvk.sub`, `output/`, `error/` and `log/`:

```bash
condor_submit submit_strain_freq_scan_lvk.sub
```
