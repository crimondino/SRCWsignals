#!/bin/bash
# Vendors into this folder the dev/ modules and data files run_strain_freq_scan.py and run_strain_scan_1d.py need, so that cluster/ alone
# (no other part of the repo) can be copied to a cluster and run there. dev/ stays the source of truth: rerun this
# script after changing any of the files below, before copying cluster/ again.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEV="$(dirname "$HERE")"

PY_FILES=(constants.py bh_mass_spin_distributions.py bh_population.py compute_distance_limits.py
          superrad_units.py compute_superrad.py superrad_cloud_pop.py strain_freq_distribution.py
          t_lambda_vector.py strain_distribution.py strain_distribution_kinetic_mixing.py)
DATA_FILES=(disk_spatial_integral_collapsed.npz growth_time_m2_vector.npz growth_time_m3_vector.npz
            disk_spatial_integral_kinetic_mixing.npz LVK_BH_population/gwtc5_default_bbh_mass_spin.npz)

for f in "${PY_FILES[@]}"; do
    cp "$DEV/$f" "$HERE/$f"
    echo "  copied $f"
done

mkdir -p "$HERE/data"
for f in "${DATA_FILES[@]}"; do
    mkdir -p "$(dirname "$HERE/data/$f")"
    cp "$DEV/data/$f" "$HERE/data/$f"
    echo "  copied data/$f"
done

echo "Synced from '$DEV' into '$HERE'."
