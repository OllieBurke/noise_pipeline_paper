"""Table ``tab:geometry``: the whitened residual at the injected spectra against the geometry.

Like ``stages.py`` (Table ``tab:stages``), but the covariance is always the full
data model, k * (R C + A), and what varies is the geometry the kernels are built
from: frozen at the segment start, frozen at its midpoint, or averaged over
n_e = 2, 4, 6, 8, 10, 16 epochs. Rows: the band means and the three zeros of
Table II, the bottom seven bins of each zero, the log-likelihood of the injected
spectra relative to n_e = 16, the set-up time of the model (kernels at n_e
epochs) and the cost of one likelihood call.

Outputs ``output/geometry_table.json`` and prints the LaTeX rows.

Usage: ``.venv/bin/python geometry_table.py [segment]``
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from common import BAND_EDGES, DATA_FILE, OUT, SCIENCE_BAND, save_json, setup
from lisa_noise.io.read import load_segment
from lisa_noise.likelihood.likelihood import log_likelihood_from_data_cov
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.window import build_window

CONFIGS = [("t_0", 1, 0.0), ("t_mid", 1, 0.5)] + [(f"{n}", n, 0.0) for n in (2, 4, 6, 8, 10, 16)]
REF = "16"
N_TIME = 30


def main(segment: int = 0) -> None:
    S = setup(segment)
    seg = load_segment(str(DATA_FILE), segment, SCIENCE_BAND)
    window = build_window(seg.window_kwargs["window"], S.N, seg.window_kwargs.get("alpha"))
    x0 = jnp.asarray(S.x0)
    freq_j, D_j = jnp.asarray(S.freq), jnp.asarray(S.data_cov)
    T = S.N * S.dt
    centres = S.null_centres(S.model.unwindowed(S.freq, x0))

    cols = {}
    for label, n_e, shift in CONFIGS:
        t = time.perf_counter()
        m = TDI2NoiseModel(
            S.freq, seg.ltts, S.knots, t0=S.t0 + shift * T, xp=jnp, window=window,
            delta_t=S.dt, duration=T, n_ltt_epochs=n_e, response=seg.processing_kwargs,
        )
        t_setup = time.perf_counter() - t
        logl = jax.jit(lambda p, m=m: log_likelihood_from_data_cov(p, freq_j, D_j, m, S.N, S.dt, mask=None, xp=jnp))
        logl(x0).block_until_ready()
        times = []
        for _ in range(N_TIME):
            t = time.perf_counter(); logl(x0).block_until_ready(); times.append(time.perf_counter() - t)
        q = S.whitened(np.asarray(m(S.freq, x0)))
        rows = [("all", float(q.mean()), int(q.size))]
        for a, b in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
            s = (S.freq >= a) & (S.freq < b)
            rows.append((f"{a:g}-{b:g}", float(q[s].mean()), int(s.sum())))
        for j in centres:
            rows.append((f"zero {S.freq[j] * 1e3:.0f} mHz, 20", float(q[j - 20 : j + 21].mean()), 41))
        for j in centres:
            rows.append((f"zero {S.freq[j] * 1e3:.0f} mHz, 3", float(q[j - 3 : j + 4].mean()), 7))
        cols[label] = dict(n_e=n_e, shift=shift, rows=rows, logl=float(logl(x0)),
                           t_setup=t_setup, t_call_ms=1e3 * float(np.median(times)))
        print(f"{label:>6s}: set-up {t_setup:5.1f} s, call {cols[label]['t_call_ms']:.2f} ms, "
              f"q zeros ±20 {[round(r[1], 2) for r in rows[-6:-3]]}, lnL {cols[label]['logl']:.2f}", flush=True)

    for c in cols.values():
        c["dlogl"] = c["logl"] - cols[REF]["logl"]
    save_json(OUT / f"geometry_table_segment{segment}.json",
              dict(segment=segment, configs=cols, zeros_mHz=[float(1e3 * S.freq[j]) for j in centres]))

    # LaTeX rows
    labels = [l for l, _, _ in CONFIGS]
    def fmt(v):
        if v < 100:
            return f"{v:.2f}"
        e = int(np.floor(np.log10(v)))
        return "$%.1f\\times10^{%d}$" % (v / 10**e, e)
    n_rows = len(cols[REF]["rows"])
    print()
    for i in range(n_rows):
        name, _, n = cols[REF]["rows"][i]
        se = np.sqrt(3.0 / n)
        print(f"{name:>22s} & " + " & ".join(fmt(cols[l]['rows'][i][1]) for l in labels) + f" & {se:.3f} \\\\")
    print(f"{'dlogl':>22s} & " + " & ".join(f"{cols[l]['dlogl']:+.2f}" if abs(cols[l]['dlogl']) < 100 else f"{cols[l]['dlogl']:+.0f}" for l in labels) + " & \\\\")
    print(f"{'set-up [s]':>22s} & " + " & ".join(f"{cols[l]['t_setup']:.0f}" for l in labels) + " & \\\\")
    print(f"{'call [ms]':>22s} & " + " & ".join(f"{cols[l]['t_call_ms']:.1f}" for l in labels) + " & \\\\")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
