#!/bin/bash
# run_task.sh -- one HTCondor job: computes its own mass-index slice from $(Process) (passed as $1) and
# N_TASKS, then runs run_strain_freq_scan.py on it. Submitted by submit_strain_freq_scan.sub ("queue N_TASKS"),
# which passes each job's $(Process) (0 .. N_TASKS - 1) as this script's argument.
#
# This script itself (and the .sub file, and the output/error/log files) live off EOS -- e.g. on AFS -- because
# CERN's standard HTCondor schedds reject /eos paths directly in a submit file. Everything else (the vendored
# code, data/, venv/ and scan_output_2d/) stays on EOS at EOS_DIR below; the job just cd's there at runtime,
# which works fine since that restriction is on the submit file's own fields, not on what the running job does.

set -euo pipefail
EOS_DIR=/eos/home-c/cmondino/Projects/2026/SRCWsignals/cluster   # <-- edit if the EOS copy of cluster/ moves
cd "$EOS_DIR"

N_TASKS=250                               # <-- edit: must match "queue N_TASKS" in submit_strain_freq_scan.sub
OUTDIR=scan_output_2d                     # must already have vector_m1/ and vector_m2/ subdirectories (not created here)
TASK_ID=$1

# run_strain_freq_scan.py itself has no multiprocessing (one job = one CPU); these keep NumPy/SciPy's own BLAS
# backend from silently using more than one thread for linear-algebra calls within that single process.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Environment -- pick whichever applies to your pool
# module load python/3.x                  # <-- edit
source venv/bin/activate                  # <-- edit (or: conda activate <ENV_NAME>)

read -r START END <<< "$(python3 -c "
from run_strain_freq_scan import N_MASS
n_tasks, task = int('$N_TASKS'), int('$TASK_ID')
bounds = [round(i * N_MASS / n_tasks) for i in range(n_tasks + 1)]
print(bounds[task], bounds[task + 1])
")"

if (( START >= END )); then
    echo "Task $TASK_ID: empty slice [$START, $END) (N_TASKS > N_MASS?), nothing to do"
    exit 0
fi

echo "Task $TASK_ID: masses [$START, $END) -> $OUTDIR/"
python3 run_strain_freq_scan.py "$START" "$END" --outdir "$OUTDIR"
