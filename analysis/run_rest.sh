#!/bin/sh
# The tail of run_all.sh from the MCMC on, plus a clean rerun of segment 1's fits.
set -e
PY="${LISA_NOISE_DIR:-$HOME/Documents/Work/Code/lisa-noise}/.venv/bin/python"
OUT="output"
run() { name="$1"; shift; echo "$(date '+%H:%M:%S') $name"; "$PY" "$@" > "$OUT/$name.log" 2>&1; }
run run_mle_segment1 run_mle.py 1
run run_mcmc_segment0 run_mcmc.py 0
run bands_chain bands.py 0
run analyse_segment0 analyse.py 0
run fig_mle_only fig_mle_only.py 0
run fig_mle_mcmc fig_mle_mcmc.py 0
run fig_corner fig_corner.py 0
run fig_sweep fig_sweep.py
run fig_pipeline fig_pipeline.py 0
run fig_response fig_response.py 0
run beta_experiment beta_experiment.py
run text_numbers text_numbers.py
echo "$(date '+%H:%M:%S') done"
