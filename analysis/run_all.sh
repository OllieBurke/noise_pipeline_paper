#!/bin/sh
# Every run and figure of the paper, in order, one process at a time so that the
# wall times written to output/ are those of an otherwise idle machine.
#
# Usage:  cd analysis && sh run_all.sh                    (the paper's beta = 31 data set)
#         cd analysis && LISA_NOISE_BETA=5 sh run_all.sh  (the beta = 5 comparison)
#
# Needs the lisa-noise checkout and its virtual environment (LISA_NOISE_DIR,
# default ~/Documents/Work/Code/lisa-noise) with the processed data under its
# lisa_data/ directory; see ../README.md. Logs go to $OUT/<step>.log.
#
# Rough wall times on an M3 Max laptop are given per step. The whole script is
# about three hours, one of them the (T, n_e) grid at the end.
set -e
PY="${LISA_NOISE_DIR:-$HOME/Documents/Work/Code/lisa-noise}/.venv/bin/python"
OUT="output"
[ "${LISA_NOISE_BETA:-31}" = "31" ] || OUT="output_beta${LISA_NOISE_BETA}"
mkdir -p "$OUT"
run() { name="$1"; shift; echo "$(date '+%H:%M:%S') $name"; "$PY" "$@" > "$OUT/$name.log" 2>&1; }

# ── fits and samples ─────────────────────────────────────────────────────────
for k in 0 1 2 3; do run "run_mle_segment$k" run_mle.py "$k"; done   # single start, zoom scheme, Laplace; ~10 min each
run timings_segment0 timings.py 0            # cost of a likelihood call and its gradient; 1 min
run fig_cost fig_cost.py                     # fig_cost from the timings, fits and chain; seconds (needs run_mcmc below on a first run)
run stages_segment0 stages.py 0              # whitened residual per stage of the data model; 2 min
run fig_stages fig_stages.py                 # fig_stages_freq, fig_stages_hist from the same residuals; 1 min
run run_seed_mc_segment0 run_seed_mc.py 0    # single start from random seeds in boxes of growing width; 10 min
run fig_seed_mc fig_seed_mc.py               # fig_seed_mc from those numbers; seconds
run fig_zoom fig_zoom.py                     # re-runs the ±10 zoom scheme recording every start, then fig_zoom; 5 min
run run_mcmc_segment0 run_mcmc.py 0          # eryn chain, 80 000 cold samples; 10 min
run bands_chain bands.py 0                   # posterior bands of the spectra from the chain; 2 min

# ── figures and tables from the stored results ───────────────────────────────
run analyse_segment0 analyse.py 0            # fig_mcmc_bands_csd, fig_mle_vs_mcmc, tables_segment0.tex; 1 min
run fig_mle_only fig_mle_only.py 0           # fig_model_ingredients; 1 min
run fig_mle_mcmc fig_mle_mcmc.py 0           # fig_mle_spectra, fig_mle_X, fig_whiteness_mle; 1 min
run fig_corner fig_corner.py 0               # fig_corner_tm, fig_corner_oms; 1 min
run fig_sweep fig_sweep.py                   # fig_sweep (the four segments); 3 min
run fig_response fig_response.py 0           # fig_response; 1 min
run beta_experiment beta_experiment.py       # beta = 5 against 31 numbers (reprocesses the data once); 2 min
run fig_conditioning fig_conditioning.py     # fig_conditioning; 2 min
run text_numbers text_numbers.py             # the numbers quoted in the text; 2 min

# ── the geometry of the kernels (Sec. IV B) ──────────────────────────────────
run geometry_table geometry_table.py 0       # frozen against averaged kernels on the data; 5 min
run fig_geometry_table fig_geometry_table.py # fig_geometry_table from those numbers; seconds
run imaginary_parts imaginary_parts.py       # real-parts-only covariance model (Appendix G numbers); 3 min
run geometry_long geometry_long.py           # 14- and 28-day reprocessings and their residuals; 25 min
run geometry_grid geometry_grid.py           # the (T, n_e) grid; 1 h
run fig_geometry_grid fig_geometry_grid.py   # fig_geometry_grid from the grid; seconds
echo "$(date '+%H:%M:%S') done"
