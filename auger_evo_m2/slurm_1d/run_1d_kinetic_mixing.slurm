#!/bin/bash
# slurm_1d/run_1d_kinetic_mixing.slurm
#
# SLURM job array (UW Hyak Klone): 1D strain distribution dn/dlog h of the vector 2122 level with the Auger effect
# (2122 grown after 1011) at finite kinetic mixing eps (run_strain_scan_1d_auger_kinetic_mixing.py), for the BH
# populations BH_TYPES and the couplings EPS set in that script, over the 2000 boson masses of the 2d scan
# run_strain_freq_scan_auger.py, with the same strains and file names. The coupling only enters through the e+e-
# pair-production condition at saturation: clouds above it are disrupted and give no signals.
#
# N_events at finite eps (rescale_Nev.n_events_scan) also needs the 2d reference scan (run_strain_freq_scan_auger.slurm)
# and the zero-coupling 1d reference scan (slurm_1d/run_1d_reference.slurm).
#
# Output
# ------
#   OUTDIR/vector_m2_auger/idx<NNNN>_mu<mu>eV.npz     one file per mass, all populations and couplings, in the format of
#                                                     rescale_Nev.load_1d (~12 kB each, compressed)
#   logs/scan1d_km_<jobid>_<task>.out / .err          per-task log: one line per mass (cloud counts, wall time)
# A mass already saved is skipped, so a timed-out or failed task can simply be resubmitted; a mass that fails is
# logged with its traceback, the task goes on, and exits nonzero at the end.
#
# Setup
# -----
#   1. Copy the whole auger_evo_m2/ folder (with slurm_1d/) to the cluster, as for run_strain_freq_scan_auger.slurm.
#   2. Edit every <-- edit line below. N_TASKS must equal the number of array tasks (--array=0-<N_TASKS - 1>).
#   3. Activate your Python environment; the job inherits it from the shell you submit from.
#   4. Test one mass first (on an interactive node: salloc -A stf -p compute -c 1 --mem=4G -t 0:30:00):
#          python run_strain_scan_1d_auger_kinetic_mixing.py 1000 1001 --outdir scan_output_1d_kinetic_mixing
#   5. Submit from the auger_evo_m2/ folder, with the environment active (so logs/ resolves there):
#          sbatch slurm_1d/run_1d_kinetic_mixing.slurm
#   6. Check progress / find missing masses:
#          python run_strain_scan_1d_auger_kinetic_mixing.py --status --outdir scan_output_1d_kinetic_mixing
#
# Timing
# ------
# Locally (Apple M-series) one mass, all 6 populations and 65 couplings, took 32-51 s on its own (the couplings add
# almost nothing: each cloud is computed once), so a task of 10 masses needs well under the --time below.

#SBATCH --job-name=scan1d_km
#SBATCH --array=0-199                     # 0 .. N_TASKS - 1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1                 # the scan has no multiprocessing
#SBATCH --mem=4G
#SBATCH --time=02:00:00                   # ~10-30 min expected for 10 masses; generous margin
#SBATCH --partition=compute               # <-- edit (e.g. ckpt-all for idle nodes; tasks resume where they stopped)
#SBATCH --account=stf                     # <-- edit
#SBATCH --output=logs/scan1d_km_%A_%a.out
#SBATCH --error=logs/scan1d_km_%A_%a.err

set -euo pipefail

AUGER_DIR=/gscratch/scrubbed/ech43/auger_evo_m2   # <-- edit: the cluster copy of auger_evo_m2/
N_TASKS=200                                       # <-- edit: must match --array=0-<N_TASKS - 1> above
OUTDIR=scan_output_1d_kinetic_mixing              # results go to $OUTDIR/vector_m2_auger/

cd "$AUGER_DIR"
mkdir -p logs "$OUTDIR"

# one CPU per task: keep NumPy/SciPy's BLAS from starting extra threads
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Environment -- pick whichever applies to your cluster
module load coenv/python/3.11.9
# source ~/.bashrc
# conda activate <ENV_NAME>                # <-- edit

TASK_ID=${SLURM_ARRAY_TASK_ID}
read -r START END <<< "$(python -c "
from run_strain_freq_scan_auger import N_MASS
n_tasks, task = int('$N_TASKS'), int('$TASK_ID')
bounds = [round(i * N_MASS / n_tasks) for i in range(n_tasks + 1)]
print(bounds[task], bounds[task + 1]) if task < n_tasks else print(0, 0)
")"

if (( START >= END )); then
    echo "Task $TASK_ID: empty slice [$START, $END) (task id >= N_TASKS?), nothing to do"
    exit 0
fi

echo "Task $TASK_ID on $(hostname): masses [$START, $END) -> $AUGER_DIR/$OUTDIR/vector_m2_auger/"
python run_strain_scan_1d_auger_kinetic_mixing.py "$START" "$END" --outdir "$OUTDIR"
