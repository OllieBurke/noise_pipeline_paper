"""Companion to fig_zeros_gif.py: the conditioned data against the averaged model, for talks.

Four panels, one per segment length T (1, 7, 14, 28 days), each showing the
periodogram of the conditioned X data of one segment near the 30 mHz zero
(grey points, dark grey running mean) and the full data model of Eq. (26)
with the kernels frozen at mid segment, then averaged over 2, 4, 8 and 16
epochs, one frame per model. The whitened residual over the 41 bins about the
zero is printed in each panel (3 for a correct covariance).

Uses the paper's 7-day data set and the 14- and 28-day reprocessings of
geometry_long.py; a 1-day reprocessing is made if absent.

Writes ``figures/zeros_data.gif``. Usage: ``.venv/bin/python fig_zeros_data_gif.py``
"""

from __future__ import annotations

import pickle
from pathlib import Path

import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import DATA_FILE, SCIENCE_BAND
from geometry_long import long_file, reprocess
from lisa_noise.io.read import load_segment
from lisa_noise.linalg import _inverse_and_logdet_3x3
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.prior import build_bounds
from lisa_noise.modelled.window import build_window

matplotlib.use("Agg")
OUT = Path(__file__).resolve().parent.parent / "figures" / "zeros_data.gif"
CACHE = Path(__file__).resolve().parent / "output" / "zeros_data_panels.pkl"
T_DAYS = (1.0, 7.0, 14.0, 28.0)
CONFIGS = [("kernels frozen at mid segment", 1, 0.5)] + [(f"kernels averaged over $n_e$ = {n} epochs", n, 0.0) for n in (2, 4, 8, 16)]


def segment_file(T_d: float) -> Path:
    return DATA_FILE if T_d == 7.0 else reprocess(T_d)


def panel_data(T_d: float) -> dict:
    seg = load_segment(str(segment_file(T_d)), 0, SCIENCE_BAND)
    freq, d, N, dt, t0 = seg.freq, seg.data_xyz, seg.n_samples, seg.delta_t, seg.t0
    T = N * dt
    knots = build_knots(freq, science_band=SCIENCE_BAND)
    _, x0 = build_bounds(knots, prior_width_dominant=20, prior_width_subdominant=20)
    x0 = jnp.asarray(x0)
    window = build_window(seg.window_kwargs["window"], N, seg.window_kwargs.get("alpha"))
    P = (2.0 * dt / N) * np.abs(d[:, 0]) ** 2
    models, q20, zero = [], [], None
    for label, n_e, shift in CONFIGS:
        m = TDI2NoiseModel(freq, seg.ltts, knots, t0=t0 + shift * T, xp=jnp, window=window,
                           delta_t=dt, duration=T, n_ltt_epochs=n_e, response=seg.processing_kwargs)
        C = np.asarray(m(freq, x0))
        if zero is None:
            Cxx = np.real(np.asarray(m.unwindowed(freq, x0))[:, 0, 0])
            sel = (freq > 0.027) & (freq < 0.033)
            zero = int(np.flatnonzero(sel)[np.argmin(Cxx[sel])])
            L = np.asarray(m.ltts).reshape(-1, 6) if n_e > 1 else None
        inv, _ = _inverse_and_logdet_3x3(C, np)
        q = (2.0 * dt / N) * np.real(np.einsum("fi,fij,fj->f", np.conj(d), inv, d))
        models.append(np.real(C[:, 0, 0])); q20.append(float(q[zero - 20 : zero + 21].mean()))
        print(f"T = {T_d:g} d, {label}: q(±20) = {q20[-1]:.2f}", flush=True)
    # drift of the zero over the segment, from the 16-epoch model's light travel times
    L = np.asarray(m.ltts).reshape(-1, 6)
    dsum = L[:, 0] + L[:, 5] + L[:, 3] + L[:, 2]
    drift = float(np.ptp(1.0 / dsum) * N * dt)
    half = int(max(6, np.ceil(1.3 * drift)))
    sl = slice(zero - half, zero + half + 1)
    bins = np.arange(-half, half + 1)
    return dict(T_d=T_d, bins=bins, P=P[sl], models=[c[sl] for c in models], q20=q20, drift=drift)


def main() -> None:
    if CACHE.exists():
        panels = pickle.load(open(CACHE, "rb"))
    else:
        panels = [panel_data(T) for T in T_DAYS]
        pickle.dump(panels, open(CACHE, "wb"))
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5, "axes.grid": False})
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2), dpi=100)
    axes = axes.ravel()
    lines, texts = [], []
    for ax, pnl in zip(axes, panels):
        n = len(pnl["bins"]); w = max(3, (n // 12) | 1)
        ax.set_yscale("log")
        ax.plot(pnl["bins"], pnl["P"], ".", color="0.6", ms=3, label="periodogram of the conditioned data")
        ax.plot(pnl["bins"], np.convolve(pnl["P"], np.ones(w) / w, mode="same"), color="0.25", lw=1.4, label="its running mean")
        (ln,) = ax.plot([], [], color="C3", lw=2.4, label="data model")
        lo = min(np.min(c) for c in pnl["models"]); hi = max(pnl["P"].max(), max(np.max(c) for c in pnl["models"]))
        ax.set_ylim(min(lo, pnl["P"][pnl["P"] > 0].min()) * 0.3, hi * 3)
        ax.set_xlim(pnl["bins"][0], pnl["bins"][-1])
        drift = f"{pnl['drift']:.0f}" if pnl["drift"] >= 10 else f"{pnl['drift']:.2g}"
        ax.set_title(f"$T$ = {pnl['T_d']:g} days: the zero drifts {drift} bins", fontsize=11)
        ax.set_xlabel("frequency bin, relative to the zero")
        ax.set_ylabel(r"$S_X$ [Hz$^{-1}$]")
        txt = ax.text(0.02, 0.05, "", transform=ax.transAxes, fontsize=10, ha="left", va="bottom",
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
        lines.append(ln); texts.append(txt)
    fig.suptitle("The conditioned data against the data model near the 30 mHz zero", fontsize=12)
    h = axes[0].get_legend_handles_labels()
    fig.legend(*h, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, fontsize=9.5, frameon=False)
    title2 = fig.text(0.5, 0.905, "", ha="center", fontsize=11, color="C3")
    fig.tight_layout(rect=(0, 0, 1, 0.89))

    images, durations = [], []
    for k, (label, n_e, shift) in enumerate(CONFIGS):
        title2.set_text(label)
        for pnl, ln, txt in zip(panels, lines, texts):
            ln.set_data(pnl["bins"], pnl["models"][k])
            txt.set_text(f"residual through the zero: {pnl['q20'][k]:.2f} (3 if correct)")
        fig.canvas.draw()
        im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1)
        images.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))
        durations.append(2200 if k < len(CONFIGS) - 1 else 4000)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=False)
    print("wrote", OUT, "frames:", len(images), "length %.1f s" % (sum(durations) / 1000))


if __name__ == "__main__":
    main()
