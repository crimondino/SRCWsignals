#!/bin/bash
# test_task.sh -- single ad-hoc HTCondor test job: runs run_strain_freq_scan.py on a fixed, small index range
# given as $1 $2 (START END), bypassing the N_TASKS-based slicing in run_task.sh. For trying out the submission
# itself (environment, paths, queue) on 1-2 masses before submitting the full submit_strain_freq_scan.sub batch.
#
# This script itself (and the .sub file, and the output/error/log files) live off EOS -- e.g. on AFS -- because
# CERN's standard HTCondor schedds reject /eos paths directly in a submit file. Everything else (the vendored
# code, data/, venv/ and scan_output_2d/) stays on EOS at EOS_DIR below; the job just cd's there at runtime,
# which works fine since that restriction is on the submit file's own fields, not on what the running job does.

set -euo pipefail
EOS_DIR=/eos/home-c/cmondino/Projects/2026/SRCWsignals/cluster   # <-- edit if the EOS copy of cluster/ moves
cd "$EOS_DIR"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

source venv/bin/activate                  # <-- edit (or: conda activate <ENV_NAME>)

echo "Test job: masses [$1, $2) -> scan_output_2d/"
python3 run_strain_freq_scan.py "$1" "$2" --outdir scan_output_2d
