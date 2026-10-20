# Noise inference accounting for post-processed LISA flight-like data

Source, analysis scripts and figures of the paper by Burke, Bayley, Hoy and
Nuttall. The paper fits the two secondary noise spectra of LISA (test-mass
acceleration and readout) as log-log splines, propagates them through the
second-generation TDI mixing matrix with the kernels averaged over the drift
of the constellation within a segment, and folds the conditioning of the data
(band-pass, decimation, taper) into the covariance. Everything in the paper is
produced from one 30-day simulation by the scripts in `analysis/`.

## Layout

```
main.tex, gremlins.bib      the paper (revtex4-2); build with latexmk -pdf main.tex
analysis/                   every script that produces a number, table or figure
analysis/output/            their results on the paper's data set (JSON, npz, tex)
analysis/output_beta5/      the same for the beta = 5 anti-alias filter
figures/paper/              the figures main.tex includes, written by the scripts
figures/pipeline.svg, .pdf  flow chart of the lisa-noise pipeline (documentation, not in the paper)
figures/*.gif               animations for talks (zoom scheme, drift of a zero)
archive/                    tutorial notebooks, notes and early figures; not maintained
```

## Requirements

The scripts import `lisa_noise` and read the data from a checkout of the
[lisa-noise](https://github.com/uk-lisa-gs/lisa-noise) repository, which is
not part of this one.

1. Clone `lisa-noise` and create its environment (`uv sync` installs the
   package in editable mode together with JAX, eryn, segwo and the rest).
2. The scripts look for that checkout at `~/Documents/Work/Code/lisa-noise`;
   set `LISA_NOISE_DIR` to point elsewhere. Every script is run with that
   environment's interpreter from the `analysis/` directory:

       cd analysis
       $LISA_NOISE_DIR/.venv/bin/python run_mle.py 0

3. The data live under `$LISA_NOISE_DIR/lisa_data/`:

   - `simulated_noise_30_days_L1_ext.h5`: thirty days of test-mass and
     readout noise at 4 Hz, equal levels on all six links, ESA trailing
     orbits, TDI 2.0 Michelson X, Y, Z in extended precision. Produced by
     `lisainstrument` and `pytdi` with the scripts of the `simulate_noise`
     repository (laser, clock, ranging, modulation, backlink and
     tilt-to-length noises switched off).
   - `processed_L1_30d_0p2Hz_hp5e-5_trim1d_beta31.h5`: the paper's data
     set, conditioned by [MojitoProcessor](https://github.com/OllieBurke/MojitoProcessor)
     (Butterworth band-pass 50 µHz to 0.16 Hz, decimation to 0.2 Hz with a
     401-tap Kaiser beta = 31 FIR, one day trimmed at each end, four 7-day
     segments, Tukey alpha = 0.05 taper). Table I of the paper lists the
     settings. `beta_experiment.py` writes this file from the raw one if it
     is absent, and `geometry_long.py` writes the 14- and 28-day cuts.
   - `processed_L1_30d_0p2Hz_hp5e-5_trim1d.h5`: the same with beta = 5, the
     comparison data set.

   The reprocessing steps need `MojitoProcessor` importable in the same
   environment.

## Reproducing the paper

`analysis/run_all.sh` runs every step in order and writes a log per step:

    cd analysis
    sh run_all.sh                    # the paper's data set, about three hours
    LISA_NOISE_BETA=5 sh run_all.sh  # the beta = 5 comparison, into output_beta5/

The steps, in the order the script runs them:

| script | what it produces |
|---|---|
| `run_mle.py k` | single-start and zoom-scheme maxima and the Laplace width on segment k |
| `timings.py` | cost of a likelihood call and its gradient |
| `stages.py` | whitened residual per stage of the data model |
| `run_seed_mc.py` | single starts from random seeds in boxes of growing width |
| `fig_zoom.py` | the zoom scheme re-run with every start recorded, and Fig. 9 |
| `run_mcmc.py`, `bands.py` | the eryn chain and the posterior bands of the spectra |
| `analyse.py` | the cross-spectra figure, the whiteness tests, the LaTeX table rows |
| `fig_mle_only.py`, `fig_mle_mcmc.py`, `fig_corner.py`, `fig_sweep.py` | the remaining figures |
| `beta_experiment.py`, `fig_conditioning.py` | the beta = 5 against 31 numbers, and Figs. 1, 3 and 6 |
| `text_numbers.py` | the numbers quoted in the text |
| `geometry_table.py`, `geometry_grid.py`, `geometry_long.py`, `fig_geometry_grid.py` | the frozen-against-averaged kernel tests and the (T, n_e) figure |
| `imaginary_parts.py` | the real-parts-only covariance model of Appendix E |
| `export_covariance.py` | not part of the paper: the posterior-median noise model and the conditioned data of segment 0 as one `.npz`, under `output/handoff/`, for the companion paper |
| `make_handoff_notebook.py` | not part of the paper: writes the standalone notebook (numpy and matplotlib only) that builds the covariance from that file, plots it against the data and whitens the data; `--check <dir>` runs its cells as a test |

Every figure and table caption in the paper names the script that produced
it. `common.py` holds what the scripts share: the conditioned segment, the
knots and prior box, the full data model and the compiled JAX likelihood.

The JSON, npz and tex results in `analysis/output*/` are committed, so the
figure scripts and the paper build from a clean clone without the data. The
MCMC chain (`mcmc_segment0.npz`, 60 MB) and the logs are not committed;
`run_mcmc.py` regenerates the chain in ten minutes.

Scripts that are not part of the paper, the knot-placement study `run_knots.py` and the animations for talks (`fig_zoom_gif.py`, `fig_zeros_gif.py`, `fig_zeros_data_gif.py` and their GIFs), are kept in `archive/talks/`; run them from `analysis/` with `PYTHONPATH=.` since they import the analysis modules.

## Building the paper

    latexmk -pdf main.tex

needs revtex4-2, siunitx, empheq, fontawesome5 and the figures in
`figures/paper/`.
