# analysis

Scripts that produce the numbers and figures of the paper, on the 30-day
lisainstrument/pytdi simulation processed by MojitoProcessor at 0.2 Hz
(`lisa_data/processed_L1_30d_0p2Hz_hp5e-5_trim1d.h5` in the lisa-noise checkout:
band-pass 50 µHz – 0.16 Hz, Kaiser β = 5 anti-alias FIR, 1-day trims, 7-day
segments, Tukey α = 0.05).

## Requirements

The scripts import `lisa_noise` and read the data from the `lisa-noise`
repository, which is not part of this one:

- a checkout of `lisa-noise` with its virtual environment (`uv sync` there
  installs the package editable);
- the processed data under its `lisa_data/`.

The location defaults to `~/Documents/Work/Code/lisa-noise`; set
`LISA_NOISE_DIR` otherwise. Run every script from this directory with that
environment's interpreter:

    cd analysis
    $LISA_NOISE_DIR/.venv/bin/python run_mle.py

## Layout

- `common.py` builds the objects every script shares: the conditioned
  segment, knots and prior box, the full data model (taper convolution,
  filter/decimation response, aliased power, geometry averaged over eight
  epochs, no mask) and the compiled JAX likelihood with its gradient.
- `run_*.py`, `beta_experiment.py`, `bands.py` write their results to
  `output/` as `<name>_segment<n>.json` (numbers) and `.npz` (arrays). The
  JSON, TeX and `.npz` summaries are committed so the figure scripts run
  from a clean clone; the MCMC chain (`mcmc_segment*.npz`, 63 MB) and the
  logs are not.
- `analyse.py` turns the results into `output/analysis_segment<n>.json` and
  the LaTeX tables `output/tables_segment<n>.tex`.
- `fig_*.py` render `../figures/paper/*.png`, which `main.tex` includes.

## Notebooks

`../notebooks/` holds the exploration and tutorial notebooks
(`windowed_covariance`, `conditioned_mle[_L1]`, `conditioning_tutorial[_L1]`)
and the generators that build them for another data file or segment. They use
the same `LISA_NOISE_DIR` convention. Execute one with

    cd notebooks
    uv run --project $LISA_NOISE_DIR --with nbformat,nbconvert \
        jupyter nbconvert --to notebook --execute --inplace conditioning_tutorial_L1.ipynb

The tutorials read the fitted knots `conditioned_mle*_segment_0.npz` written
by the corresponding `conditioned_mle*` notebook and write their figures to
`../figures/conditioning_tutorial*/`.
