#!/bin/bash
# slurm_1d/run_1d_merger_remnants.slurm
#
# SLURM job array (UW Hyak Klone): 1D strain distribution dn/dlog h of the vector 2122 level with the Auger effect
# (2122 grown after 1011) for the BH population "merger remnants" (run_strain_scan_1d_auger.py --pop merger_remnants), over the 2000
# boson masses of the 2d scan run_strain_freq_scan_auger.py, with the same strains and file names.
#
# There is one such script per BH population of the m = 1 N_events plot of plot_Nev_vs_mass.ipynb. The 1d distributions
# rescale the 2d reference scan to each population (rescale_Nev.py divides by the reference's 1d distribution), so the
# output of run_1d_reference.slurm is needed for every other population.
#
# Output
# ------
#   OUTDIR/vector_m2_auger/idx<NNNN>_mu<mu>eV.npz     one file per mass, in the format of rescale_Nev.load_1d
#   logs/scan1d_merger_remnants_<jobid>_<task>.out / .err       per-task log: one line per mass (cloud counts, wall time)
# A mass already saved is skipped, so a timed-out or failed task can simply be resubmitted; a mass that fails is
# logged with its traceback, the task goes on, and exits nonzero at the end.
#
# Setup
# -----
#   1. Copy the whole auger_evo_m2/ folder (with slurm_1d/) to the cluster, as for run_strain_freq_scan_auger.slurm.
#   2. Edit every <-- edit line below. N_TASKS must equal the number of array tasks (--array=0-<N_TASKS - 1>).
#   3. Activate your Python environment; the job inherits it from the shell you submit from.
#   4. Test one mass first (on an interactive node: salloc -A stf -p compute -c 1 --mem=4G -t 0:30:00):
#          python run_strain_scan_1d_auger.py 600 601 --pop merger_remnants --outdir scan_output_1d/vector_m2_pop/merger_remnants
#   5. Submit from the auger_evo_m2/ folder, with the environment active (so logs/ resolves there):
#          sbatch slurm_1d/run_1d_merger_remnants.slurm
#   6. Check progress / find missing masses:
#          python run_strain_scan_1d_auger.py --status --pop merger_remnants --outdir scan_output_1d/vector_m2_pop/merger_remnants
#
# Timing
# ------
# Locally (Apple M-series) one mass took ~45 s on its own and ~150 s with 10 running at once (~10 s where the population
# has no 2122 clouds), so a task of 10 masses needs well under the --time below.

#SBATCH --job-name=scan1d_merger_remnants
#SBATCH --array=0-199                     # 0 .. N_TASKS - 1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1                 # the scan has no multiprocessing
#SBATCH --mem=4G
#SBATCH --time=02:00:00                   # ~10-25 min expected for 10 masses; generous margin
#SBATCH --partition=compute               # <-- edit (e.g. ckpt-all for idle nodes; tasks resume where they stopped)
#SBATCH --account=stf                     # <-- edit
#SBATCH --output=logs/scan1d_merger_remnants_%A_%a.out
#SBATCH --error=logs/scan1d_merger_remnants_%A_%a.err

set -euo pipefail

AUGER_DIR=/gscratch/scrubbed/ech43/auger_evo_m2   # <-- edit: the cluster copy of auger_evo_m2/
POP=merger_remnants                                         # BH population: a key of POPULATIONS in run_strain_scan_1d_auger.py
N_TASKS=200                                       # <-- edit: must match --array=0-<N_TASKS - 1> above
OUTDIR=scan_output_1d/vector_m2_pop/${POP}                      # results go to $OUTDIR/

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

echo "Task $TASK_ID on $(hostname): $POP, masses [$START, $END) -> $AUGER_DIR/$OUTDIR/"
python run_strain_scan_1d_auger.py "$START" "$END" --pop "$POP" --outdir "$OUTDIR"
