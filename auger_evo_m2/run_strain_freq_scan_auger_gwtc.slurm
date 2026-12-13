#!/bin/bash
# run_strain_freq_scan_auger_gwtc.slurm
#
# SLURM job array (UW Hyak Klone): 2D strain-frequency distributions of the vector 2122 level with the Auger effect
# (2122 grown after 1011), Default BBH population of GWTC-5.0 (LVK central values: mass on [3, 100] Msun, spin on
# [0, 1]), over the 2000 boson masses np.geomspace(4e-14, 3e-12, 2000) of run_strain_freq_scan_auger_gwtc.py.
# The GWTC-5.0 version of run_strain_freq_scan_auger.slurm (reference population): same resources and layout.
#
# The mass grid is split into N_TASKS contiguous slices; array task i runs slice i (about 2000 / N_TASKS masses),
# one mass at a time on one CPU.
#
# Output (the layout of cluster/run_strain_freq_scan.py)
# ------
#   OUTDIR/vector_m2_auger_gwtc5/idx<NNNN>_mu<mu>eV.npz   one file per mass, readable with load_distribution
#   logs/auger2d_gwtc_<jobid>_<task>.out / .err            per-task log: one line per mass (cloud counts, wall time)
# A mass already saved is skipped, so a timed-out or failed task can simply be resubmitted; a mass that fails is
# logged with its traceback, the task goes on, and exits nonzero at the end.
#
# Setup
# -----
#   1. Copy the whole auger_evo_m2/ folder to the cluster (after running ./sync_from_dev.sh in the repo), e.g. to
#      /gscratch/scrubbed/ech43/auger_evo_m2.
#   2. Edit every <-- edit line below. N_TASKS must equal the number of array tasks (--array=0-<N_TASKS - 1>).
#   3. Activate your Python environment (one with numpy, scipy and superrad; see requirements.txt). The job
#      inherits it from the shell you submit from, as run_apply_survival_2d.slurm does.
#   4. Test one mass first (on an interactive node: salloc -A stf -p compute -c 1 --mem=4G -t 0:30:00):
#          python run_strain_freq_scan_auger_gwtc.py 1000 1001 --outdir scan_output_2d
#   5. Submit from the auger_evo_m2/ folder, with the environment active (so logs/ resolves there):
#          sbatch run_strain_freq_scan_auger_gwtc.slurm
#   6. Check progress / find missing masses:
#          python run_strain_freq_scan_auger_gwtc.py --status --outdir scan_output_2d
#
# Timing
# ------
# Locally (Apple M-series, one core) one GWTC-5.0 mass took 4-50 s (the reference scan: 11-80 s) (up to ~1.5 GB of memory), so a task of 10 masses needs well under the --time
# below; check the per-mass wall times in the first task's log and adjust --time / N_TASKS.

#SBATCH --job-name=auger2d_gwtc
#SBATCH --array=0-199                     # 0 .. N_TASKS - 1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1                 # the scan has no multiprocessing
#SBATCH --mem=4G                          # peak ~1.5 GB locally
#SBATCH --time=02:00:00                   # ~15 min expected for 10 masses; generous margin
#SBATCH --partition=compute               # <-- edit (e.g. ckpt for idle nodes; tasks resume where they stopped)
#SBATCH --account=stf                     # <-- edit
#SBATCH --output=logs/auger2d_gwtc_%A_%a.out
#SBATCH --error=logs/auger2d_gwtc_%A_%a.err

set -euo pipefail

AUGER_DIR=/gscratch/scrubbed/ech43/auger_evo_m2   # <-- edit: the cluster copy of auger_evo_m2/
N_TASKS=200                                       # <-- edit: must match --array=0-<N_TASKS - 1> above
OUTDIR=scan_output_2d                             # results go to $OUTDIR/vector_m2_auger_gwtc5/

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
from run_strain_freq_scan_auger_gwtc import N_MASS
n_tasks, task = int('$N_TASKS'), int('$TASK_ID')
bounds = [round(i * N_MASS / n_tasks) for i in range(n_tasks + 1)]
print(bounds[task], bounds[task + 1]) if task < n_tasks else print(0, 0)
")"

if (( START >= END )); then
    echo "Task $TASK_ID: empty slice [$START, $END) (task id >= N_TASKS?), nothing to do"
    exit 0
fi

echo "Task $TASK_ID on $(hostname): masses [$START, $END) -> $AUGER_DIR/$OUTDIR/vector_m2_auger_gwtc5/"
python run_strain_freq_scan_auger_gwtc.py "$START" "$END" --outdir "$OUTDIR"
