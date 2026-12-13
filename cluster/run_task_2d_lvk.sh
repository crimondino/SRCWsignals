#!/bin/bash
# run_task_2d_lvk.sh -- one HTCondor job of the 2D scan of the LVK BH population: computes its own mass-index slice from
# the task id (passed as $1) and N_TASKS, then runs run_strain_freq_scan_lvk.py on it. Submitted by
# submit_strain_freq_scan_lvk.sub. As for run_task.sh, this script and the .sub file live off EOS (e.g. on AFS); the
# code and the output stay on EOS.

set -euo pipefail
EOS_DIR=/eos/user/c/cmondino/Projects/2026/SRCWsignals/cluster   # <-- edit if the EOS copy of cluster/ moves
cd "$EOS_DIR"

N_TASKS=500                               # <-- must match "queue" in submit_strain_freq_scan_lvk.sub
OUTDIR=scan_output_2d_lvk
TASK_ID=$1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

source venv/bin/activate

# the N_TASKS slices split the mass grid evenly
read -r START END <<< "$(python3 -c "
from run_strain_freq_scan import N_MASS
n_tasks, task = int('$N_TASKS'), int('$TASK_ID')
bounds = [round(i * N_MASS / n_tasks) for i in range(n_tasks + 1)]
print(bounds[task], bounds[task + 1])
")"

echo "Task $TASK_ID: masses [$START, $END) -> $OUTDIR/"
python3 run_strain_freq_scan_lvk.py "$START" "$END" --outdir "$OUTDIR"
