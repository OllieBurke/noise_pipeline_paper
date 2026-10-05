#!/bin/sh
# Every run and figure of the paper, in order, one process at a time so that the
# wall times written to output/ are those of an otherwise idle machine.
# Usage: cd analysis && [LISA_NOISE_BETA=5] sh run_all.sh
set -e
PY="${LISA_NOISE_DIR:-$HOME/Documents/Work/Code/lisa-noise}/.venv/bin/python"
OUT="output"
[ "${LISA_NOISE_BETA:-31}" = "31" ] || OUT="output_beta${LISA_NOISE_BETA}"
mkdir -p "$OUT"
run() { name="$1"; shift; echo "$(date '+%H:%M:%S') $name"; "$PY" "$@" > "$OUT/$name.log" 2>&1; }

for k in 0 1 2 3; do run "run_mle_segment$k" run_mle.py "$k"; done
run timings_segment0 timings.py 0
run stages_segment0 stages.py 0
run run_seed_mc_segment0 run_seed_mc.py 0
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
