"""Hand-off for paper II: one data file for one standalone notebook.

Evaluates the paper's noise model at the posterior-median knot values of the
chain of ``run_mcmc.py`` on segment 0 and writes ``output/handoff/segment0.npz``
with

- ``freq``                        the 60 420 bins, 1e-4 to 1e-1 Hz
- ``d_fft``                       (N_f, 3) complex, the unnormalised DFT of the
                                  conditioned, tapered segment, channels X, Y, Z;
                                  with ``N``, ``dt`` and ``t0``
- ``data_XX, data_YY, data_ZZ``   (real) and ``data_XY, data_YZ, data_ZX`` (complex):
                                  the six unique entries of the data model, Eq. (20),
                                  conditioning folded in, at the posterior-median knots
- ``inst_XX, ...``                the same six entries of the instrument covariance,
                                  Eq. (17), at the same knots
- ``S_tm, S_oms``                 the two spectra on the grid, requirement units
- ``knot_*``                      names, frequencies, injected, MLE, Fisher width,
                                  posterior median and 16th/84th percentiles of the
                                  17 knots, log10 of the spectrum in requirement units

The notebook ``noise_covariance_handoff.ipynb`` next to it needs only numpy and
matplotlib: it assembles the 3 x 3 covariance per bin, plots it against the
periodogram of the data, whitens the data with it and checks the residual. The
notebook and its README are written by ``make_handoff_notebook.py``.

Convention, as in the paper: one-sided cross-spectral matrix in (fractional
frequency)^2 / Hz; E[d_j d_j^dagger] = (N / 2 dt) Sigma(f_j) for the unnormalised
DFT d_j = sum_n d_n exp(-2 pi i j n / N), dt = 5 s, N = 120 960.

Usage: ``.venv/bin/python export_covariance.py`` (needs lisa-noise; about a minute).
"""

from __future__ import annotations

import numpy as np

from common import OUT, PAIRS, setup

HANDOFF = OUT / "handoff"


def main(segment: int = 0) -> None:
    HANDOFF.mkdir(parents=True, exist_ok=True)
    S = setup(segment)
    mc = np.load(OUT / f"mcmc_segment{segment}.npz")
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    q16, q50, q84 = np.percentile(mc["samples"], [16, 50, 84], axis=0)
    freq = S.freq
    C_data = np.asarray(S.model(freq, q50))             # (N_f, 3, 3), conditioning folded in
    C_inst = np.asarray(S.model.unwindowed(freq, q50))  # (N_f, 3, 3), instrument alone
    n_tm = S.n_free_tma
    out = dict(freq=freq, d_fft=S.data, N=S.N, dt=S.dt, t0=S.t0,
               S_tm=S.spectrum("tma", q50[:n_tm], freq), S_oms=S.spectrum("oms", q50[n_tm:], freq),
               knot_names=np.array(S.names), knot_freq=S.knot_f, knot_injected=mle["x0"],
               knot_mle=mle["x_zoom20"], knot_sigma_mle=mle["sigma_laplace"],
               knot_median=q50, knot_p16=q16, knot_p84=q84)
    for name, C in (("data", C_data), ("inst", C_inst)):
        for c, lab in enumerate("XYZ"):
            out[f"{name}_{lab}{lab}"] = np.real(C[:, c, c])
        for i, j, lab in PAIRS:
            out[f"{name}_{lab}"] = C[:, i, j]
    path = HANDOFF / f"segment{segment}.npz"
    np.savez(path, **out)
    print(f"written {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
