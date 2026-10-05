"""Whitened residual at the injected spectra, stage by stage of the data model (Table ``tab:stages``).

For one segment, the mean of the whitened residual q_j per band and within 20
bins of each zero of the transfer, with the covariance taken to be the taper
convolution alone, k * C; with the response added, R (k * C); and the full data
model k * (R C + A). A correct covariance gives 3.

Outputs ``output/stages_segment{k}.json`` and prints the LaTeX rows.

Usage: ``.venv/bin/python stages.py [segment]``
"""

from __future__ import annotations

import sys

import numpy as np

import jax.numpy as jnp

from common import BAND_EDGES, BETA, DATA_FILE, N_LTT_EPOCHS, OUT, SCIENCE_BAND, save_json, setup
from lisa_noise.io.read import load_segment
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.response import conditioning_response
from lisa_noise.modelled.window import build_window


def main(segment: int = 0) -> None:
    S = setup(segment)
    seg = load_segment(str(DATA_FILE), segment, SCIENCE_BAND)
    window = build_window(seg.window_kwargs["window"], S.N, seg.window_kwargs.get("alpha"))
    m_taper = TDI2NoiseModel(
        S.freq, seg.ltts, S.knots, t0=S.t0, xp=jnp, window=window, delta_t=S.dt,
        duration=S.N * S.dt, n_ltt_epochs=N_LTT_EPOCHS,
    )
    x0 = jnp.asarray(S.x0)
    R = np.asarray(conditioning_response(S.freq, seg.processing_kwargs))
    C_taper = np.asarray(m_taper(S.freq, x0))
    C_full = np.asarray(S.model(S.freq, x0))
    C_inst = np.asarray(S.model.unwindowed(S.freq, x0))
    stages = {
        "taper": S.whitened(C_taper),
        "taper+R": S.whitened(R[:, None, None] * C_taper),
        "full": S.whitened(C_full),
    }
    centres = S.null_centres(C_inst)
    rows = [dict(label="all", n=int(S.freq.size), **{k: float(q.mean()) for k, q in stages.items()})]
    for a, b in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        s = (S.freq >= a) & (S.freq < b)
        rows.append(dict(label=f"{a:g}-{b:g}", n=int(s.sum()), **{k: float(q[s].mean()) for k, q in stages.items()}))
    for j in centres:
        rows.append(
            dict(label=f"zero {S.freq[j] * 1e3:.1f} mHz", n=41,
                 **{k: float(q[j - 20 : j + 21].mean()) for k, q in stages.items()})
        )
    for r in rows:
        r["se"] = float(np.sqrt(3.0 / r["n"]))
    save_json(OUT / f"stages_segment{segment}.json", dict(segment=segment, beta=BETA, rows=rows))
    print(f"beta = {BETA:g}, segment {segment}")
    for r in rows:
        print(f"{r['label']:>16s} & {r['taper']:.4g} & {r['taper+R']:.4g} & {r['full']:.3f} & {r['se']:.3f} \\\\")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
