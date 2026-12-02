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

Usage: ``python timings.py [segment]``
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
    data_model,
    hessian_fd,
    save_json,
    setup,
)
from lisa_noise.io.read import load_segment
from lisa_noise.likelihood.likelihood import log_likelihood, log_likelihood_from_data_cov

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
    geometry = dict(t0=S.t0, n_ltt_epochs=N_LTT_EPOCHS)
    x0 = jnp.asarray(S.x0)
    freq_j, data_j, D_j = jnp.asarray(S.freq), jnp.asarray(S.data), jnp.asarray(S.data_cov)

    def compiled(model):
        f = jax.jit(lambda p: log_likelihood_from_data_cov(p, freq_j, D_j, model, N, dt, mask=None, xp=jnp))
        return lambda: f(x0).block_until_ready()

    # the same likelihood with the data entering every call (Eq. whittle as written)
    f_data = jax.jit(lambda p: log_likelihood(p, freq_j, data_j, S.model, N, dt, mask=None, xp=jnp))

    m_inst = data_model(S.freq, seg, S.knots, taper=False, response=False, **geometry)
    m_taper = data_model(S.freq, seg, S.knots, response=False, **geometry)
    m_numpy = data_model(S.freq, seg, S.knots, xp=np, **geometry)
    x0_np = np.asarray(S.x0)

    out = dict(
        segment=segment,
        n_rep=N_REP,
        setup_seconds=S.t_setup,
        window_info=dict(S.info["window_info"]),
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
