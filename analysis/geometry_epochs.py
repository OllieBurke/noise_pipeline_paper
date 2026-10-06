"""How many geometry epochs the averaged kernels need (the n_e = 8 of Sec. II A).

For a segment, the full data model is built with the light travel times frozen
at the segment start, frozen at its midpoint, and averaged over n_e = 2, 4, 8,
16 and 32 epochs, and each is held against the same data at the injected
spectra and against the n_e = 32 model:

- the whitened residual q (mean 3 for a correct covariance) over the band and
  within 20 and 3 bins of each zero of the transfer;
- the log-likelihood of the injected spectra, relative to n_e = 32;
- the expected log-likelihood loss of using the model in place of n_e = 32,
  the Kullback-Leibler divergence summed over bins (independent of the noise
  realisation), in all and within 20 bins of the zeros;
- the single-start maximum-likelihood fit from the seed: its log-likelihood and
  the largest knot shift against the n_e = 32 fit, in log10 and in units of the
  Laplace width.

Also recorded: the drift of each zero over the segment in bins, from the stored
light travel times. Outputs ``output/geometry_epochs.json`` and prints a table.

Usage: ``.venv/bin/python geometry_epochs.py [segment ...]`` (default 0 3)
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from common import DATA_FILE, OUT, SCIENCE_BAND, laplace, save_json, setup
from lisa_noise.io.read import load_segment
from lisa_noise.likelihood.likelihood import log_likelihood_from_data_cov
from lisa_noise.linalg import _inverse_and_logdet_3x3
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.window import build_window
from run_mle import TOL, lbfgsb
from lisa_noise.inference.mle import _jax_objective

CONFIGS = [("start", 1, 0.0), ("mid", 1, 0.5)] + [(f"n_e={n}", n, 0.0) for n in (2, 4, 8, 16, 32)]
REF = "n_e=32"


def kl_per_bin(C_model: np.ndarray, C_ref: np.ndarray) -> np.ndarray:
    """KL(ref || model) per bin for zero-mean complex Gaussians: E_ref[lnL_ref - lnL_model]."""
    inv_m, logdet_m = _inverse_and_logdet_3x3(C_model, np)
    _, logdet_r = _inverse_and_logdet_3x3(C_ref, np)
    tr = np.real(np.einsum("fij,fji->f", inv_m, C_ref))
    return tr - 3.0 + np.real(logdet_m - logdet_r)


def zero_drift_bins(ltts: np.ndarray, df: float) -> list[float]:
    """Drift of the three zeros over the epochs, in bins: f_k = k / (d12+d21+d13+d31)."""
    # segwo link order [12, 23, 31, 13, 32, 21]
    d = ltts[:, 0] + ltts[:, 5] + ltts[:, 3] + ltts[:, 2]
    return [float(np.ptp(1.0 / d) * k / df) for k in (1, 2, 3)]


def main(segments: list[int]) -> None:
    out: dict = {}
    for segment in segments:
        S = setup(segment)
        seg = load_segment(str(DATA_FILE), segment, SCIENCE_BAND)
        window = build_window(seg.window_kwargs["window"], S.N, seg.window_kwargs.get("alpha"))
        x0 = jnp.asarray(S.x0)
        freq_j, D_j = jnp.asarray(S.freq), jnp.asarray(S.data_cov)
        T = S.N * S.dt
        df = S.freq[1] - S.freq[0]
        centres = S.null_centres(S.model.unwindowed(S.freq, x0))
        near = {w: np.zeros(S.freq.size, bool) for w in (20, 3)}
        for j in centres:
            for w in near:
                near[w][j - w : j + w + 1] = True

        models, rows = {}, {}
        for label, n_e, shift in CONFIGS:
            t = time.perf_counter()
            m = TDI2NoiseModel(
                S.freq, seg.ltts, S.knots, t0=S.t0 + shift * T, xp=jnp, window=window,
                delta_t=S.dt, duration=T, n_ltt_epochs=n_e, response=seg.processing_kwargs,
            )
            logl = jax.jit(lambda p, m=m: log_likelihood_from_data_cov(p, freq_j, D_j, m, S.N, S.dt, mask=None, xp=jnp))
            logl(x0).block_until_ready()
            C = np.asarray(m(S.freq, x0))
            q = S.whitened(C)
            r = lbfgsb(_jax_objective(logl), S.x0, *S.bounds, TOL)
            models[label] = dict(model=m, logl=logl, C=C, x_hat=np.asarray(r.x), logl_hat=float(-r.fun), nit=int(r.nit))
            rows[label] = dict(
                label=label, n_e=n_e, t_setup=time.perf_counter() - t,
                q_band=float(q.mean()),
                q_zero20=[float(q[j - 20 : j + 21].mean()) for j in centres],
                q_zero3=[float(q[j - 3 : j + 4].mean()) for j in centres],
                logl_injected=float(logl(x0)),
                logl_hat=float(-r.fun), nit=int(r.nit),
            )
            print(f"segment {segment} {label:>7s}: set-up {rows[label]['t_setup']:.0f} s, q zeros ±20 "
                  f"{np.round(rows[label]['q_zero20'], 2)}, lnL(inj) {rows[label]['logl_injected']:.2f}, fit {rows[label]['logl_hat']:.2f}", flush=True)

        ref = models[REF]
        lap = laplace(jax.jit(jax.grad(ref["logl"])), ref["x_hat"])
        sigma = lap.get("sigma", np.full(S.ndim, np.nan))
        for label in rows:
            kl = kl_per_bin(models[label]["C"], ref["C"])
            dx = models[label]["x_hat"] - ref["x_hat"]
            rel = np.abs(models[label]["C"][:, 0, 0] - ref["C"][:, 0, 0]) / np.abs(ref["C"][:, 0, 0])
            rows[label].update(
                dlogl_injected=rows[label]["logl_injected"] - rows[REF]["logl_injected"],
                dlogl_hat=rows[label]["logl_hat"] - rows[REF]["logl_hat"],
                kl_total=float(kl.sum()), kl_zeros20=float(kl[near[20]].sum()), kl_zeros3=float(kl[near[3]].sum()),
                max_rel_XX=float(rel.max()), max_rel_XX_zeros3=float(rel[near[3]].max()),
                max_knot_shift_log10=float(np.abs(dx).max()),
                max_knot_shift_sigma=float(np.nanmax(np.abs(dx) / sigma)),
                knot_shift_log10=dx.tolist(),
            )
        out[f"segment{segment}"] = dict(
            rows=[rows[l] for l, _, _ in CONFIGS],
            zeros_mHz=[float(1e3 * S.freq[j]) for j in centres],
            drift_bins=zero_drift_bins(np.asarray(models[REF]["model"].ltts), df),
            se_band=float(np.sqrt(3.0 / S.freq.size)), se_zero20=float(np.sqrt(3.0 / 41)), se_zero3=float(np.sqrt(3.0 / 7)),
            sigma_L_ref=sigma.tolist(), laplace_pd=bool(lap["positive_definite"]),
        )
        save_json(OUT / "geometry_epochs.json", out)

        print(f"\nsegment {segment}: zeros at {np.round(out[f'segment{segment}']['zeros_mHz'], 2)} mHz drift "
              f"{np.round(out[f'segment{segment}']['drift_bins'], 1)} bins over the segment")
        hdr = f"{'config':>7s} {'q band':>7s} {'q30±20':>7s} {'q60±20':>7s} {'q90±20':>7s} {'q30±3':>6s} {'ΔlnL inj':>9s} {'KL all':>8s} {'KL zeros':>8s} {'relXX':>7s} {'Δknot':>7s} {'Δknot/σ':>8s} {'ΔlnL fit':>9s}"
        print(hdr)
        for l, _, _ in CONFIGS:
            r = rows[l]
            print(f"{l:>7s} {r['q_band']:7.3f} {r['q_zero20'][0]:7.2f} {r['q_zero20'][1]:7.2f} {r['q_zero20'][2]:7.2f} {r['q_zero3'][0]:6.2f} "
                  f"{r['dlogl_injected']:9.2f} {r['kl_total']:8.2f} {r['kl_zeros20']:8.2f} {r['max_rel_XX']:7.3f} "
                  f"{r['max_knot_shift_log10']:7.4f} {r['max_knot_shift_sigma']:8.3f} {r['dlogl_hat']:9.2f}")
        print()


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [0, 3])
