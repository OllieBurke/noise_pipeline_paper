"""The whitened residual at the injected spectra, stage by stage of the data model.

The companion of ``stages.py`` (Table ``tab:stages``) in pictures, for the
paper's beta = 31 data set, segment 0. The covariance is built up in four steps,
the instrument covariance alone (averaged kernels, no conditioning), the taper
convolution, the response added, the aliased power added (the full data model
of Eq. (18)), and the per-bin whitened residual q_j, Gamma(3, 1) for a correct
covariance, is drawn as ``fig_stages_hist.png``, the distribution of q_j over
the band for each stage against the Gamma(3, 1) law, sized for one column. The
band means are in Table ``tab:stages``.

The residuals are cached in ``output/stages_q_segment0.npz`` after the first run.

Usage: ``.venv/bin/python fig_stages.py [out_dir]`` (default ``../figures/paper``)
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import DATA_FILE, FIG, N_LTT_EPOCHS, OUT, SCIENCE_BAND, setup
from lisa_noise.io.read import load_segment
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.response import conditioning_response
from lisa_noise.modelled.window import build_window

matplotlib.use("Agg")
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else FIG
CACHE = OUT / "stages_q_segment0.npz"
LABELS = ["instrument", "instrument + taper", "instrument + taper + filter", "instrument + taper + filter + aliased power"]
COLORS = ["0.45", "C1", "C2", "C3"]
LWS = [2.2, 1.6, 1.2, 0.9]


def residuals() -> tuple[np.ndarray, np.ndarray, list[int]]:
    if CACHE.exists():
        z = np.load(CACHE)
        return z["freq"], z["q"], list(z["centres"])
    S = setup(0)
    seg = load_segment(str(DATA_FILE), 0, SCIENCE_BAND)
    window = build_window(seg.window_kwargs["window"], S.N, seg.window_kwargs.get("alpha"))
    x0 = jnp.asarray(S.x0)
    m_taper = TDI2NoiseModel(S.freq, seg.ltts, S.knots, t0=S.t0, xp=jnp, window=window, delta_t=S.dt,
                             duration=S.N * S.dt, n_ltt_epochs=N_LTT_EPOCHS)
    R = np.asarray(conditioning_response(S.freq, seg.processing_kwargs))
    C_taper = np.asarray(m_taper(S.freq, x0))
    C_inst = S.model.unwindowed(S.freq, x0)
    q = np.stack([S.whitened(C_inst), S.whitened(C_taper), S.whitened(R[:, None, None] * C_taper), S.whitened(S.model(S.freq, x0))])
    centres = S.null_centres(C_inst)
    np.savez(CACHE, freq=S.freq, q=q, centres=np.array(centres))
    return S.freq, q, centres


def fig_hist(f: np.ndarray, q: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    grid = np.linspace(0, 30, 600)
    bins = np.linspace(0, 30, 121)
    for i, (c, lw, lab) in enumerate(zip(COLORS, LWS, LABELS)):
        ax.hist(q[i], bins=bins, density=True, histtype="step", color=c, lw=lw + 0.6, label=lab)
    ax.plot(grid, stats.gamma.pdf(grid, 3.0), "k", lw=1.8, ls="--", label=r"Gamma$(3,1)$")
    ax.set_yscale("log"); ax.set_ylim(1e-6, 1); ax.set_xlim(0, 30)
    ax.set_xlabel(r"$q_j$", fontsize=15); ax.set_ylabel(r"$p(q_j)$", fontsize=15)
    ax.tick_params(labelsize=13)
    ax.legend(fontsize=12, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("written", path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f, q, _ = residuals()
    for i, lab in enumerate(LABELS):
        print(f"{lab:>45s}: band mean {q[i].mean():10.4g}, above 30: {100 * np.mean(q[i] > 30):.3f}%")
    fig_hist(f, q, OUT_DIR / "fig_stages_hist.png")


if __name__ == "__main__":
    main()
