"""Numbers quoted in the text that no other script writes.

Reads the MLE and MCMC outputs of segment 0 and writes
``output/text_numbers.json`` with

- the whitened residual at the injected spectra, whole band and lowest decade,
  for each of the four segments;
- the residual through the 30 mHz zero with the geometry frozen at the segment
  start instead of averaged over it, and the loss of log-likelihood;
- the autocorrelation of the whitened residual across bins at the zoom maximum;
- the full width of the 90% posterior band of the auto- and cross-spectra;
- where the minimum of the data model sits relative to the zero of the
  instrument covariance at the two upper zeros, and the sign change of Re C_XY;
- the cost of the exact convolution over the whole band;
- the two conditionings against each other: the zoom maximum of one evaluated
  on the data of the other.

Usage: ``.venv/bin/python text_numbers.py``
"""

from __future__ import annotations

import time

import numpy as np

import jax
import jax.numpy as jnp

import common
from common import DATA_FILES, HERE, N_LTT_EPOCHS, OUT, SCIENCE_BAND, save_json, setup
from lisa_noise.io.read import load_segment
from lisa_noise.likelihood.likelihood import log_likelihood_from_data_cov
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.window import build_window


def main() -> None:
    out: dict = {}

    # ── whitened residual at the injected spectra, every segment ────────────
    rows = []
    setups = {}
    for k in range(4):
        S = setup(k)
        setups[k] = S
        q = S.whitened(S.model(S.freq, jnp.asarray(S.x0)))
        low = S.freq < 1e-3
        rows.append(dict(segment=k, whole=float(q.mean()), lowest_decade=float(q[low].mean()),
                         se_lowest=float(np.sqrt(3.0 / low.sum()))))
    out["injected_residual"] = rows

    S = setups[0]
    seg = load_segment(str(common.DATA_FILE), 0, SCIENCE_BAND)
    window = build_window(seg.window_kwargs["window"], S.N, seg.window_kwargs.get("alpha"))
    x0 = jnp.asarray(S.x0)
    freq_j, D_j = jnp.asarray(S.freq), jnp.asarray(S.data_cov)
    kw = dict(t0=S.t0, xp=jnp, window=window, delta_t=S.dt, duration=S.N * S.dt,
              response=seg.processing_kwargs)

    # ── geometry frozen at the segment start ────────────────────────────────
    m_frozen = TDI2NoiseModel(S.freq, seg.ltts, S.knots, n_ltt_epochs=1, **kw)
    C_inst = np.asarray(S.model.unwindowed(S.freq, x0))
    centres = S.null_centres(C_inst)
    q_avg = S.whitened(S.model(S.freq, x0))
    q_frz = S.whitened(m_frozen(S.freq, x0))
    l_frz = float(log_likelihood_from_data_cov(x0, freq_j, D_j, m_frozen, S.N, S.dt, mask=None, xp=jnp))
    out["frozen_geometry"] = dict(
        zeros_mHz=[float(1e3 * S.freq[j]) for j in centres],
        q_frozen=[float(q_frz[j - 20 : j + 21].mean()) for j in centres],
        q_averaged=[float(q_avg[j - 20 : j + 21].mean()) for j in centres],
        dlogL=l_frz - float(S.logl(x0)),
    )

    # ── exact convolution over the whole band ───────────────────────────────
    m_exact = TDI2NoiseModel(S.freq, seg.ltts, S.knots, n_ltt_epochs=N_LTT_EPOCHS, method="exact", **kw)
    f_exact = jax.jit(lambda p: log_likelihood_from_data_cov(p, freq_j, D_j, m_exact, S.N, S.dt, mask=None, xp=jnp))
    f_exact(x0).block_until_ready()
    t = []
    for _ in range(30):
        t0 = time.perf_counter()
        f_exact(x0).block_until_ready()
        t.append(time.perf_counter() - t0)
    out["exact_convolution"] = dict(
        ms=float(1e3 * np.median(t)),
        dlogL_patches_minus_exact=float(S.logl(x0)) - float(f_exact(x0)),
        window_info={k: v for k, v in (S.model.window_info or {}).items()},
    )

    # ── zoom maximum: bin-to-bin correlation of the whitened residual ───────
    mle = np.load(OUT / "mle_segment0.npz")
    x_zoom = jnp.asarray(mle["x_zoom20"])
    C_zoom = np.asarray(S.model(S.freq, x_zoom))
    C_zoom_inst = np.asarray(S.model.unwindowed(S.freq, x_zoom))
    q = S.whitened(C_zoom)
    dq = q - q.mean()
    out["residual_autocorrelation"] = {
        str(lag): float(np.mean(dq[:-lag] * dq[lag:]) / dq.var()) for lag in (1, 2, 10)
    }

    # ── data model against the instrument at the zeros ──────────────────────
    zeros = []
    for j in S.null_centres(C_zoom_inst):
        s = np.flatnonzero((S.freq > S.freq[j] - 4e-3) & (S.freq < S.freq[j] + 4e-3))
        j_data = s[np.argmin(np.real(C_zoom[s, 0, 0]))]

        def crossing(C):
            re = np.real(C[s, 0, 1])
            i = np.flatnonzero(np.sign(re[:-1]) != np.sign(re[1:]))
            return float(S.freq[s[i[np.argmin(np.abs(s[i] - j))]]]) if i.size else float("nan")

        zeros.append(dict(
            f_instrument_mHz=float(1e3 * S.freq[j]),
            data_minimum_minus_instrument_uHz=float(1e6 * (S.freq[j_data] - S.freq[j])),
            fill_data_over_instrument=float(np.real(C_zoom[j, 0, 0]) / np.real(C_zoom_inst[j, 0, 0])),
            xy_sign_change_data_minus_instrument_mHz=1e3 * (crossing(C_zoom) - crossing(C_zoom_inst)),
        ))
    out["zeros"] = zeros

    # ── posterior bands ─────────────────────────────────────────────────────
    path = OUT / "mcmc_segment0.npz"
    if path.exists():
        mc = np.load(path)
        pct = list(mc["percentiles"])
        i05, i50, i95 = pct.index(5.0), pct.index(50.0), pct.index(95.0)
        f = S.freq
        dd, re = mc["diag_data"], mc["csd_data_re"]
        w_auto = (dd[i95] - dd[i05]) / dd[i50]  # (Nf, 3)
        w_cross = (re[i95] - re[i05]) / np.abs(re[i50])
        hi = f > 1e-2

        def at(w, f0):
            return [float(x) for x in np.atleast_1d(w[np.argmin(np.abs(f - f0))])]

        out["posterior_bands"] = dict(
            auto_above_10mHz_min=float(w_auto[hi].min()),
            auto_above_10mHz_max=float(w_auto[hi].max()),
            auto_above_10mHz_median=float(np.median(w_auto[hi])),
            auto_at_zeros=[at(w_auto, S.freq[j]) for j in centres],
            auto_at_3mHz=at(w_auto, 3e-3),
            auto_at_1mHz=at(w_auto, 1e-3),
            auto_at_0p3mHz=at(w_auto, 3e-4),
            auto_at_band_edge=at(w_auto, 1e-4),
            cross_above_10mHz_median=[float(x) for x in np.median(w_cross[hi], axis=0)],
            cross_at_1mHz=at(w_cross, 1e-3),
        )

    # ── the two conditionings against each other ────────────────────────────
    other = {}
    for beta, tag in ((5.0, "_beta5"), (31.0, "")):
        p = HERE / f"output{tag}" / "mle_segment0.npz"
        if p.exists():
            other[beta] = np.load(p)["x_zoom20"]
    cross = {}
    for beta_data in (31.0, 5.0):
        common.DATA_FILE = DATA_FILES[beta_data]
        Sb = setup(0)
        l_inj = float(Sb.logl(jnp.asarray(Sb.x0)))
        for beta_fit, x in other.items():
            cross[f"zoom maximum of beta={beta_fit:g} on beta={beta_data:g} data, logL minus injected"] = (
                float(Sb.logl(jnp.asarray(x))) - l_inj
            )
    common.DATA_FILE = DATA_FILES[common.BETA]
    out["cross_evaluation"] = cross

    save_json(OUT / "text_numbers.json", out)
    import json

    print(json.dumps(json.loads((OUT / "text_numbers.json").read_text()), indent=1))


if __name__ == "__main__":
    main()
