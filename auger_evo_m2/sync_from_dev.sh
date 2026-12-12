#!/bin/bash
# Vendors into this folder the dev/ modules and data files that the Auger (2122 self-gravity) code needs
# (strain_distribution_auger.py and the notebooks of this folder), so that auger_evo_m2/ alone (no other part of the
# repo) can be copied to a cluster and run there. dev/ stays the source of truth for these files: rerun this script
# (in the repo, not on the cluster) after changing any of them in dev/, before copying auger_evo_m2/ again.
# strain_distribution_auger.py and the notebooks are NOT copied: this folder is their only home.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEV="$(dirname "$HERE")"

PY_FILES=(constants.py plot_settings.py superrad_units.py bh_mass_spin_distributions.py bh_population.py
          t_lambda_scalar.py t_lambda_vector.py compute_distance_limits.py compute_superrad.py superrad_cloud_pop.py
          strain_distribution.py strain_freq_distribution.py)
DATA_FILES=(disk_spatial_integral_collapsed.npz growth_time_m2_vector.npz growth_time_m3_vector.npz
            LVK_BH_population/gwtc5_default_bbh_mass_spin.npz LVK_BH_population/gwtc5_isolated_peak_mass_spin.npz)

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
