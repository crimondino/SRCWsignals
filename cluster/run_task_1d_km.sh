#!/bin/bash
# run_task_1d_km.sh -- one HTCondor job of the finite-coupling 1D strain scan: computes its own mass-index slice from the
# task id (passed as $1) and N_TASKS, then runs run_strain_scan_1d_kinetic_mixing.py on it. Submitted by
# submit_strain_scan_1d_km.sub. As for run_task.sh, this script and the .sub file live off EOS (e.g. on AFS); the code
# and the output stay on EOS.

set -euo pipefail
EOS_DIR=/eos/user/c/cmondino/Projects/2026/SRCWsignals/cluster   # <-- edit if the EOS copy of cluster/ moves
cd "$EOS_DIR"

N_TASKS=50                                # <-- must match the number of jobs queued in submit_strain_scan_1d_km.sub
OUTDIR=scan_output_1d_kinetic_mixing
TASK_ID=$1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

source venv/bin/activate

# the N_TASKS slices split the scanned indices IDX_FIRST <= idx < IDX_END (the whole grid) evenly
read -r START END <<< "$(python3 -c "
from run_strain_scan_1d_kinetic_mixing import IDX_END, IDX_FIRST
n_tasks, task = int('$N_TASKS'), int('$TASK_ID')
bounds = [round(IDX_FIRST + i * (IDX_END - IDX_FIRST) / n_tasks) for i in range(n_tasks + 1)]
print(bounds[task], bounds[task + 1])
")"

echo "Task $TASK_ID: masses [$START, $END) -> $OUTDIR/"
python3 run_strain_scan_1d_kinetic_mixing.py "$START" "$END" --outdir "$OUTDIR"
