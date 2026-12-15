#!/bin/bash
# run_task_1d.sh -- one HTCondor job of the 1D strain scan: computes its own mass-index slice from the task id (passed
# as $1) and N_TASKS, then runs run_strain_scan_1d.py on it. Submitted by submit_strain_scan_1d.sub. As for
# run_task.sh, this script and the .sub file live off EOS (e.g. on AFS); the code and the output stay on EOS.

set -euo pipefail
EOS_DIR=/eos/user/c/cmondino/Projects/2026/SRCWsignals/cluster   # <-- edit if the EOS copy of cluster/ moves
cd "$EOS_DIR"

N_TASKS=25                                # <-- must match the number of jobs queued in submit_strain_scan_1d.sub
OUTDIR=scan_output_1d/vector_m1_pop/spin_low
TASK_ID=$1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

source venv/bin/activate

read -r START END <<< "$(python3 -c "
from run_strain_scan_1d import N_MASS
n_tasks, task = int('$N_TASKS'), int('$TASK_ID')
bounds = [round(i * N_MASS / n_tasks) for i in range(n_tasks + 1)]
print(bounds[task], bounds[task + 1])
")"

echo "Task $TASK_ID: masses [$START, $END) -> $OUTDIR/"
python3 run_strain_scan_1d.py "$START" "$END" --outdir "$OUTDIR"
