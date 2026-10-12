"""Draft figures to replace Tables II and III: the whitened residual against frequency.

Per-bin whitened residual q_j at the injected spectra on segment 0 for the four
stages of the data model (bare instrument covariance, taper, +R, +A) and for the
geometries (frozen t_0, frozen t_mid, averaged over 2, 4, 8 epochs), smoothed by
a running mean over 41 bins. Two candidate layouts are written to OUT_DIR:

- draft_residuals_curves.png: left, running mean over the band for the stages
  (log y); right, the same within 2 mHz of the 30 mHz zero for the geometries.
- draft_residuals_pulls.png: the band means of Table III as pulls, (q - 3)/se,
  per band and stage, symlog y.

Usage: ``.venv/bin/python draft_residual_plots.py [out_dir]``
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from common import BAND_EDGES, DATA_FILE, N_LTT_EPOCHS, SCIENCE_BAND, setup
from lisa_noise.io.read import load_segment
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.response import conditioning_response
from lisa_noise.modelled.window import build_window

matplotlib.use("Agg")
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "output" / "drafts"
WIN = 41


def running_mean(q: np.ndarray, n: int = WIN) -> np.ndarray:
    k = np.ones(n) / n
    return np.convolve(q, k, mode="same")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    S = setup(0)
    seg = load_segment(str(DATA_FILE), 0, SCIENCE_BAND)
    window = build_window(seg.window_kwargs["window"], S.N, seg.window_kwargs.get("alpha"))
    x0 = jnp.asarray(S.x0)
    f = S.freq
    T = S.N * S.dt

    # ── stages ───────────────────────────────────────────────────────────────
    m_taper = TDI2NoiseModel(f, seg.ltts, S.knots, t0=S.t0, xp=jnp, window=window, delta_t=S.dt,
                             duration=T, n_ltt_epochs=N_LTT_EPOCHS)
    R = np.asarray(conditioning_response(f, seg.processing_kwargs))
    C_taper = np.asarray(m_taper(f, x0))
    stages = {
        r"$\boldsymbol{\Sigma}_{\rm inst}$": S.whitened(S.model.unwindowed(f, x0)),
        r"$|\tilde{\boldsymbol{w}}|^2 \ast \boldsymbol{\Sigma}_{\rm inst}$": S.whitened(C_taper),
        r"$+R$": S.whitened(R[:, None, None] * C_taper),
        r"$+\boldsymbol{A}$ (full data model)": S.whitened(S.model(f, x0)),
    }
    centres = S.null_centres(S.model.unwindowed(f, x0))

    # ── geometries (full data model) ────────────────────────────────────────
    geoms = {}
    for label, n_e, shift in [("frozen, $t_0$", 1, 0.0), ("frozen, $t_{\\rm mid}$", 1, 0.5),
                              ("$n_e = 2$", 2, 0.0), ("$n_e = 4$", 4, 0.0), ("$n_e = 8$", 8, 0.0)]:
        m = TDI2NoiseModel(f, seg.ltts, S.knots, t0=S.t0 + shift * T, xp=jnp, window=window,
                           delta_t=S.dt, duration=T, n_ltt_epochs=n_e, response=seg.processing_kwargs)
        geoms[label] = S.whitened(m(f, x0))
        print("geometry", label, "done", flush=True)
    np.savez(OUT_DIR / "draft_residuals.npz", freq=f, **{f"stage_{i}": q for i, q in enumerate(stages.values())},
             **{f"geom_{i}": q for i, q in enumerate(geoms.values())})

    se = np.sqrt(3.0 / WIN)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "legend.fontsize": 8.5})

    # ── candidate 1: curves ─────────────────────────────────────────────────
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.0), dpi=150, gridspec_kw=dict(width_ratios=[1.7, 1.0], wspace=0.22))
    colors = ["0.55", "C1", "C2", "C3"]
    for (label, q), c in zip(stages.items(), colors):
        ax.plot(f, running_mean(q), color=c, lw=1.0 if "full" not in label else 1.6, label=label, zorder=3 if "full" in label else 2)
    ax.axhspan(3 - 2 * se, 3 + 2 * se, color="k", alpha=0.12, lw=0, label=r"$3 \pm 2\sqrt{3/41}$")
    ax.axhline(3, color="k", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-4, 1e-1); ax.set_ylim(1.5, 3e7)
    ax.set_xlabel("f [Hz]"); ax.set_ylabel(r"whitened residual $q$, running mean over 41 bins")
    ax.set_title("stages of the data model, injected spectra, segment 0", fontsize=10)
    for j in centres:
        ax.axvline(f[j], color="k", lw=0.5, ls=":", alpha=0.6)
    ax.legend(loc="upper left", ncol=1, framealpha=0.9)

    j0 = centres[0]; sel = (f > f[j0] - 2e-3) & (f < f[j0] + 2e-3)
    gcol = ["C7", "C9", "C1", "C2", "C3"]
    for (label, q), c in zip(geoms.items(), gcol):
        bx.plot(1e3 * f[sel], running_mean(q)[sel], color=c, lw=1.0 if "8" not in label else 1.6, label=label)
    bx.axhspan(3 - 2 * se, 3 + 2 * se, color="k", alpha=0.12, lw=0)
    bx.axhline(3, color="k", lw=0.8)
    bx.set_yscale("log"); bx.set_ylim(1.5, 30)
    bx.set_xlabel("f [mHz]"); bx.set_title("geometry of the kernels, full data model, 30 mHz zero", fontsize=10)
    bx.legend(loc="upper right", framealpha=0.9)
    fig.savefig(OUT_DIR / "draft_residuals_curves.png", bbox_inches="tight")
    print("written", OUT_DIR / "draft_residuals_curves.png")

    # ── candidate 2: pulls per band ─────────────────────────────────────────
    edges = list(zip(BAND_EDGES[:-1], BAND_EDGES[1:]))
    names = [f"{a:g}–{b:g}" for a, b in edges] + [f"{1e3 * f[j]:.0f} mHz\n±20 bins" for j in centres]
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=150)
    xs = np.arange(len(names)); w = 0.19
    for i, ((label, q), c) in enumerate(zip(stages.items(), colors)):
        pulls = []
        for a, b in edges:
            s = (f >= a) & (f < b); pulls.append((q[s].mean() - 3) / np.sqrt(3 / s.sum()))
        for j in centres:
            pulls.append((q[j - 20 : j + 21].mean() - 3) / np.sqrt(3 / 41))
        ax.bar(xs + (i - 1.5) * w, pulls, width=w, color=c, label=label)
    ax.axhspan(-2, 2, color="k", alpha=0.10, lw=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_yscale("symlog", linthresh=3)
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(r"pull, $(\bar{q} - 3)\,/\,\sqrt{3/n}$")
    ax.set_title("band means of the whitened residual as pulls (grey: within 2 standard errors)", fontsize=10)
    ax.legend(ncol=4, fontsize=8.5, loc="upper left")
    fig.savefig(OUT_DIR / "draft_residuals_pulls.png", bbox_inches="tight")
    print("written", OUT_DIR / "draft_residuals_pulls.png")


if __name__ == "__main__":
    main()
