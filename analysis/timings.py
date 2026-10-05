"""Cost of one likelihood evaluation and of its derivatives (Table ``tab:cost``).

Times, on one segment at the injected spectra, the compiled JAX likelihood with
the instrument covariance alone, with the taper convolution alone and with the
full data model, the gradient and the finite-difference Hessian of the full
model, and the ``numpy`` likelihood of the full model, all with the data outer
product precomputed (``log_likelihood_from_data_cov``); for comparison, the
full model with the data entering every call. Each is the median of ``N_REP``
calls after a warm-up call. The set-up time, the batched cost per
walker and the inference rows of the table come from ``run_mle.py`` and
``run_mcmc.py``.

Outputs ``output/timings_segment{k}.json``.

Usage: ``.venv/bin/python timings.py [segment]``
"""

from __future__ import annotations

import sys
import time

import numpy as np

import jax
import jax.numpy as jnp

from common import (
    DATA_FILE,
    N_LTT_EPOCHS,
    OUT,
    SCIENCE_BAND,
    hessian_fd,
    save_json,
    setup,
)
from lisa_noise.io.read import load_segment
from lisa_noise.likelihood.likelihood import log_likelihood, log_likelihood_from_data_cov
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.window import build_window

N_REP = 50


def median_ms(fn, n: int = N_REP) -> float:
    fn()
    t = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter()
        fn()
        t[i] = time.perf_counter() - t0
    return float(1e3 * np.median(t))


def main(segment: int = 0) -> None:
    S = setup(segment)
    seg = load_segment(str(DATA_FILE), segment, SCIENCE_BAND)
    N, dt = S.N, S.dt
    window = build_window(seg.window_kwargs["window"], N, seg.window_kwargs.get("alpha"))
    geometry = dict(t0=S.t0, duration=N * dt, n_ltt_epochs=N_LTT_EPOCHS)
    x0 = jnp.asarray(S.x0)
    freq_j, data_j, D_j = jnp.asarray(S.freq), jnp.asarray(S.data), jnp.asarray(S.data_cov)

    def compiled(model):
        f = jax.jit(lambda p: log_likelihood_from_data_cov(p, freq_j, D_j, model, N, dt, mask=None, xp=jnp))
        return lambda: f(x0).block_until_ready()

    # the same likelihood with the data entering every call (Eq. whittle as written)
    f_data = jax.jit(lambda p: log_likelihood(p, freq_j, data_j, S.model, N, dt, mask=None, xp=jnp))

    m_inst = TDI2NoiseModel(S.freq, seg.ltts, S.knots, xp=jnp, **geometry)
    m_taper = TDI2NoiseModel(S.freq, seg.ltts, S.knots, xp=jnp, window=window, delta_t=dt, **geometry)
    m_numpy = TDI2NoiseModel(
        S.freq, seg.ltts, S.knots, window=window, delta_t=dt, response=seg.processing_kwargs, **geometry
    )
    x0_np = np.asarray(S.x0)

    out = dict(
        segment=segment,
        n_rep=N_REP,
        setup_seconds=S.t_setup,
        window_info={k: v for k, v in (S.model.window_info or {}).items()},
        ms_instrument=median_ms(compiled(m_inst)),
        ms_taper=median_ms(compiled(m_taper)),
        ms_full=median_ms(lambda: S.logl(x0).block_until_ready()),
        ms_full_data_in_call=median_ms(lambda: f_data(x0).block_until_ready()),
        ms_gradient=median_ms(lambda: S.grad(x0).block_until_ready()),
        ms_numpy=median_ms(
            lambda: log_likelihood_from_data_cov(x0_np, S.freq, S.data_cov, m_numpy, N, dt, mask=None, xp=np),
            n=10,
        ),
    )
    t = time.perf_counter()
    hessian_fd(S.grad, x0_np)
    out["s_hessian"] = time.perf_counter() - t
    save_json(OUT / f"timings_segment{segment}.json", out)
    for k, v in out.items():
        if k.startswith(("ms_", "s_")):
            print(f"{k:16s} {v:8.2f}")
    print("set-up", f"{S.t_setup:.0f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
