"""How many geometry epochs a segment of length T needs: a grid in (T, n_e).

No data enter. For each segment length T the full data model (window, response,
aliased power) is built on the DFT grid of that length from the stored light
travel times of the 28 trimmed days, with the kernels frozen at the segment
start, frozen at its midpoint, or averaged over n_e epochs, and compared with
the same model averaged over N_REF epochs. Recorded per (T, n_e):

- the expected log-likelihood loss of using the model in place of the N_REF one,
  KL(ref || model) summed over the band [nats per segment];
- the predicted mean whitened residual over the bottom seven bins of the first
  zero, tr(Sigma_model^-1 Sigma_ref) averaged, which is what Table ``tab:geometry``
  measures with data;
- the largest relative error of Sigma_XX within three bins of the first zero;
- the drift of the first zero over the segment in bins, and the set-up time.

Outputs ``output/geometry_grid.json``. Usage: ``.venv/bin/python geometry_grid.py``
"""

from __future__ import annotations

import time

import jax.numpy as jnp
import numpy as np
from scipy.signal.windows import tukey

from common import DATA_FILE, OUT, SCIENCE_BAND, save_json, setup
from lisa_noise.io.read import load_segment
from lisa_noise.linalg import _inverse_and_logdet_3x3
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel

T_DAYS = (1.0, 2.0, 3.5, 7.0, 14.0, 28.0)
N_E = (2, 4, 8, 16, 32)
N_REF = 64
SUB = 400  # keep one light travel time per 100 s; they vary over hours
ORDER = ["12", "23", "31", "13", "32", "21"]  # segwo link order


def stitched_ltts(n_segments: int = 4) -> dict:
    """Light travel times of all segments, concatenated and subsampled."""
    times, ltts, derivs = [], {k: [] for k in ORDER}, {k: [] for k in ORDER}
    for k in range(n_segments):
        seg = load_segment(str(DATA_FILE), k, SCIENCE_BAND)
        times.append(np.asarray(seg.ltts["ltt_times"])[::SUB])
        for link in ORDER:
            ltts[link].append(np.asarray(seg.ltts["ltts"][link])[::SUB])
            derivs[link].append(np.asarray(seg.ltts["ltt_derivatives"][link])[::SUB])
    return dict(
        ltt_times=np.concatenate(times),
        ltts={k: np.concatenate(v) for k, v in ltts.items()},
        ltt_derivatives={k: np.concatenate(v) for k, v in derivs.items()},
    )


def kl_per_bin(C_model: np.ndarray, C_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_m, logdet_m = _inverse_and_logdet_3x3(C_model, np)
    _, logdet_r = _inverse_and_logdet_3x3(C_ref, np)
    tr = np.real(np.einsum("fij,fji->f", inv_m, C_ref))
    return tr - 3.0 + np.real(logdet_m - logdet_r), tr


def main() -> None:
    S = setup(0)
    seg0 = load_segment(str(DATA_FILE), 0, SCIENCE_BAND)
    data = stitched_ltts()
    x0 = jnp.asarray(S.x0)
    dt = S.dt
    t_start = float(data["ltt_times"][0])
    out: dict = {}
    for T_d in T_DAYS:
        T = T_d * 86400.0
        N = int(round(T / dt))
        freq = np.fft.rfftfreq(N, dt)
        freq = freq[(freq >= SCIENCE_BAND[0]) & (freq <= SCIENCE_BAND[1])]
        window = tukey(N, alpha=seg0.window_kwargs["alpha"])
        df = freq[1] - freq[0]

        def build(n_e: int, shift: float):
            t = time.perf_counter()
            m = TDI2NoiseModel(
                freq, data, S.knots, t0=t_start + shift * T, xp=jnp, window=window,
                delta_t=dt, duration=T, n_ltt_epochs=n_e, response=seg0.processing_kwargs,
            )
            return m, np.asarray(m(freq, x0)), time.perf_counter() - t

        m_ref, C_ref, t_ref = build(N_REF, 0.0)
        # first zero and its drift over the segment, from the reference model's epochs
        Cxx = np.real(C_ref[:, 0, 0])
        sel = (freq > 0.027) & (freq < 0.033)
        j0 = int(np.flatnonzero(sel)[np.argmin(Cxx[sel])])
        L = np.asarray(m_ref.ltts).reshape(-1, 6)
        d = L[:, 0] + L[:, 5] + L[:, 3] + L[:, 2]
        drift_bins = float(np.ptp(1.0 / d) / df)
        near3 = slice(j0 - 3, j0 + 4)
        rows = {}
        for label, n_e, shift in [("t_0", 1, 0.0), ("t_mid", 1, 0.5)] + [(str(n), n, 0.0) for n in N_E]:
            m, C, t_setup = build(n_e, shift)
            kl, tr = kl_per_bin(C, C_ref)
            rel = np.abs(C[near3, 0, 0] - C_ref[near3, 0, 0]) / np.abs(C_ref[near3, 0, 0])
            rows[label] = dict(
                n_e=n_e, shift=shift, kl_total=float(kl.sum()), q_bottom=float(tr[near3].mean()),
                max_rel_XX_bottom=float(rel.max()), t_setup=t_setup,
            )
            print(f"T = {T_d:4.1f} d  {label:>5s}: KL {rows[label]['kl_total']:9.4f} nats, "
                  f"q bottom {rows[label]['q_bottom']:6.3f}, rel {rows[label]['max_rel_XX_bottom']:.4f}, "
                  f"set-up {t_setup:.0f} s", flush=True)
        out[f"{T_d:g}"] = dict(
            T_days=T_d, N=N, n_bins=int(freq.size), df=float(df), zero_mHz=float(1e3 * freq[j0]),
            drift_bins=drift_bins, t_setup_ref=t_ref, rows=rows,
        )
        print(f"T = {T_d:g} d: {freq.size} bins, first zero drifts {drift_bins:.2f} bins, "
              f"reference set-up {t_ref:.0f} s\n", flush=True)
        save_json(OUT / "geometry_grid.json", out)


if __name__ == "__main__":
    main()
