#!/bin/bash
# slurm_1d/run_1d_reference_abs2.slurm
#
# SLURM job array (UW Hyak Klone): 1D strain distribution dn/dlog h of the vector 2122 level with the Auger effect
# (2122 grown after 1011) for the BH population "reference", with the Auger absorption coefficient AUGER_ABS_2122_3233
# multiplied by 2 (3.5e-2 -> 7e-2; run_strain_scan_1d_auger.py --pop reference --abs-factor 2), at zero kinetic mixing, over
# the 2000 boson masses of the 2d scan run_strain_freq_scan_auger.py, with the same strains and file names.
#
# Everything else is as in run_1d_reference.slurm (same grids, fdot_max, population and code), so dividing this scan by the
# output of run_1d_reference.slurm isolates the effect of the absorption coefficient; rescale_Nev.py turns the ratio into
# N_events by rescaling the 2d reference scan (computed with the original coefficient).
#
# Output
# ------
#   OUTDIR/vector_m2_auger/idx<NNNN>_mu<mu>eV.npz     one file per mass, in the format of rescale_Nev.load_1d, plus
#                                                     abs_factor (= 2) and auger_abs (= 0.07)
#   logs/scan1d_reference_abs2_<jobid>_<task>.out / .err   per-task log: one line per mass (cloud counts, wall time)
# A mass already saved is skipped, so a timed-out or failed task can simply be resubmitted; a mass that fails is
# logged with its traceback, the task goes on, and exits nonzero at the end. OUTDIR is its own folder: never point it at
# the folder of the original-coefficient scan (scan_output_1d/vector_m2_pop/reference), whose files would be skipped as "done".
#
# Setup
# -----
#   1. Copy the whole auger_evo_m2/ folder (with slurm_1d/) to the cluster, as for run_strain_freq_scan_auger.slurm. It
#      needs the run_strain_scan_1d_auger.py that has the --abs-factor option (a copy from before it fails at step 4 with
#      "unrecognized arguments: --abs-factor").
#   2. Edit every <-- edit line below. N_TASKS must equal the number of array tasks (--array=0-<N_TASKS - 1>).
#   3. Activate your Python environment; the job inherits it from the shell you submit from.
#   4. Test one mass first (on an interactive node: salloc -A stf -p compute -c 1 --mem=4G -t 0:30:00):
#          python run_strain_scan_1d_auger.py 1052 1053 --pop reference --abs-factor 2 --outdir scan_output_1d/vector_m2_pop/reference_abs2
#      The log line should start "reference, abs_factor 2, ..."; locally this mass (7.84e-13 eV) gave N(>h_min) = 3.19e+03
#      (9.56e+03 with the original coefficient).
#   5. Submit from the auger_evo_m2/ folder, with the environment active (so logs/ resolves there):
#          sbatch slurm_1d/run_1d_reference_abs2.slurm
#   6. Check progress / find missing masses:
#          python run_strain_scan_1d_auger.py --status --pop reference --abs-factor 2 --outdir scan_output_1d/vector_m2_pop/reference_abs2
#
# Timing
# ------
# Locally (Apple M-series) one mass took ~20 s with 5 running at once (as for the original coefficient), so a task of 10
# masses needs well under the --time below.

#SBATCH --job-name=scan1d_reference_abs2
#SBATCH --array=0-199                     # 0 .. N_TASKS - 1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1                 # the scan has no multiprocessing
#SBATCH --mem=4G
#SBATCH --time=02:00:00                   # ~10-25 min expected for 10 masses; generous margin
#SBATCH --partition=compute               # <-- edit (e.g. ckpt-all for idle nodes; tasks resume where they stopped)
#SBATCH --account=stf                     # <-- edit
#SBATCH --output=logs/scan1d_reference_abs2_%A_%a.out
#SBATCH --error=logs/scan1d_reference_abs2_%A_%a.err

set -euo pipefail

AUGER_DIR=/gscratch/scrubbed/ech43/auger_evo_m2   # <-- edit: the cluster copy of auger_evo_m2/
POP=reference                                     # BH population: a key of POPULATIONS in run_strain_scan_1d_auger.py
ABS_FACTOR=2                                      # factor multiplying AUGER_ABS_2122_3233 (3.5e-2)
N_TASKS=200                                       # <-- edit: must match --array=0-<N_TASKS - 1> above
OUTDIR=scan_output_1d/vector_m2_pop/${POP}_abs${ABS_FACTOR}     # results go to $OUTDIR/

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

echo "Task $TASK_ID on $(hostname): $POP, abs_factor $ABS_FACTOR, masses [$START, $END) -> $AUGER_DIR/$OUTDIR/"
python run_strain_scan_1d_auger.py "$START" "$END" --pop "$POP" --abs-factor "$ABS_FACTOR" --outdir "$OUTDIR"
