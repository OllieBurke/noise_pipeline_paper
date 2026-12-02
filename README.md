# Noisy Pipelines I: an end-to-end pipeline to perform multivariate noise inference for LISA

Source, analysis scripts and figures of [arXiv:2610.28726](https://arxiv.org/abs/2610.28726).
The paper fits the two secondary noise spectra of LISA as splines, propagates
them through the TDI mixing matrix with the geometry averaged over each
segment, and folds the conditioning of the data (band-pass, decimation, taper)
into the covariance. Every number and figure comes from one 30-day simulation
and the scripts in `analysis/`, built on
[lisa-noise](https://github.com/uk-lisa-gs/lisa-noise).

## Layout

```
main_arxiv_sub_1.tex     the paper as posted to arXiv (revtex4-2)
main_mnras_sub_1.tex     the paper in MNRAS format (mnras.cls and mnras.bst are here)
main.tex                 the working draft, with the authors' comments
gremlins.bib             the references
figures/paper/           the figures of the paper, written by the scripts
analysis/                the scripts; output/ and output_beta5/ hold their results
```

## Requirements

Python 3.12 or later and

    pip install "lisa-noise>=0.0.3"

which installs JAX, eryn, segwo, pytdi and MojitoProcessor. The scripts use
the interface of lisa-noise release
[`paper-1`](https://github.com/uk-lisa-gs/lisa-noise/releases/tag/paper-1).

The data files are not in this repository (2.3 GB). Put them in one directory
and point `LISA_NOISE_DATA` at it:

- `simulated_noise_30_days_L1_ext.h5`: thirty days of test-mass and readout
  noise at 4 Hz on ESA trailing orbits, TDI 2.0 Michelson X, Y, Z, made with
  `lisainstrument` and `pytdi` at the settings of Table I of the paper;
- `processed_L1_30d_0p2Hz_hp5e-5_trim1d_beta31.h5`: the same conditioned by
  MojitoProcessor as in Table I (the paper's data set);
- `processed_L1_30d_0p2Hz_hp5e-5_trim1d.h5`: the same with the beta = 5
  anti-alias filter (the comparison).

`beta_experiment.py` writes the two processed files from the raw one when they
are absent.

## Reproducing the paper

    cd analysis
    export LISA_NOISE_DATA=/path/to/the/data
    sh run_all.sh                    # every step, about two hours; PYTHON selects the interpreter
    LISA_NOISE_BETA=5 sh run_all.sh  # the beta = 5 comparison

Each figure and table caption in the paper names the script that produced it;
`run_all.sh` lists them in order. The results in `analysis/output*/` are
committed, so the figure scripts and the paper build from a clean clone
without the data. Rerunning reproduces them up to the random starts and
chains, with one known difference: the seed value of the two knots at
0.1 mHz is now the parametric spectrum at exactly 0.1 mHz (−27.815 and
−16.444) where the code used for the paper took it at the first grid
frequency, 0.10086 mHz (−27.822 and −16.459).

## Building the paper

    latexmk -pdf main_arxiv_sub_1.tex    # arXiv
    latexmk -pdf main_mnras_sub_1.tex    # MNRAS

## Authors

- Ollie Burke, University of Glasgow (ollie.burke@glasgow.ac.uk)
- Joseph Bayley, University of Glasgow (joseph.bayley@glasgow.ac.uk)
- Charlie Hoy, University of Portsmouth (charlie.hoy@ligo.org)

## Citation

The scripts and results are archived at
[DOI 10.5281/zenodo.23504464](https://doi.org/10.5281/zenodo.23504464),
which resolves to the latest version.
If you use them or `lisa-noise`, please cite the paper:

```bibtex
@misc{burke2026noisypipelinesiendtoend,
  title         = {Noisy Pipelines I: An end-to-end pipeline to perform multivariate noise inference for LISA},
  author        = {Ollie Burke and Joseph Bayley and Charlie Hoy and Laura Nuttall},
  year          = {2026},
  eprint        = {2610.28726},
  archivePrefix = {arXiv},
  primaryClass  = {gr-qc},
  url           = {https://arxiv.org/abs/2610.28726},
}
```

and [MojitoProcessor](https://doi.org/10.5281/zenodo.19881845), which
conditions the data:

```bibtex
@software{mojitoprocessor,
  author    = {Burke, Ollie},
  title     = {MojitoProcessor},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.19881845},
  url       = {https://doi.org/10.5281/zenodo.19881845}
}
```
