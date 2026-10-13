"""An animated illustration of the drift of a TDI zero within a segment, for talks.

Four panels, one per segment length T, each showing the X auto-spectrum near
the 30 mHz zero on that segment's own frequency grid (x axis in bins), as time
runs through the segment. The sharp curve is the covariance at the instant, the
thick curve the average over the epochs so far: the trough the data actually
show. The zero sweeps 0.15, 8, 34 and 145 bins over 1, 7, 14 and 28 days.

Light travel times are the real ones of the simulation (the four stored
segments stitched together); the shape is the equal-arm closed form of
Appendix C evaluated at the mean arm length of the instant, with the seed
spectra of Sec. IV A.

Writes ``figures/zeros_drift.gif``. Usage: ``.venv/bin/python fig_zeros_gif.py``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from geometry_grid import stitched_ltts

matplotlib.use("Agg")

OUT = Path(__file__).resolve().parent.parent / "figures" / "zeros_drift.gif"
T_DAYS = (1.0, 7.0, 14.0, 28.0)
N_FRAMES = 72
C = 299_792_458.0
F0 = 0.03  # the zero we watch


def spectra_ff(f):
    """Seed spectra of Sec. IV A in fractional frequency units."""
    s_acc = (3e-15) ** 2 * (1 + (0.4e-3 / f) ** 2) * (1 + (f / 8e-3) ** 4)
    s_oms = (15e-12) ** 2 * (1 + (2e-3 / f) ** 4)
    return s_acc / (2 * np.pi * f * C) ** 2, s_oms * (2 * np.pi * f / C) ** 2


def sigma_xx(f, d):
    """Equal-arm [Sigma_inst]_XX at arm length d (Appendix C)."""
    x = 2 * np.pi * f * d
    r = 16 * np.sin(x) ** 2 * np.sin(2 * x) ** 2
    s_tm, s_oms = spectra_ff(f)
    return s_tm * 4 * r * (3 + np.cos(2 * x)) + s_oms * 4 * r


def main() -> None:
    data = stitched_ltts()
    t = np.asarray(data["ltt_times"]); t0 = t[0]
    dbar = sum(np.asarray(data["ltts"][k]) for k in ("12", "21", "13", "31")) / 4.0
    panels = []
    for T_d in T_DAYS:
        T = T_d * 86400.0
        df = 1.0 / T
        tt = t0 + (np.arange(N_FRAMES) + 0.5) / N_FRAMES * T
        d_t = np.interp(tt, t, dbar)
        f_zero = 1.0 / (4.0 * d_t)
        drift_bins = np.ptp(f_zero) / df
        f_mid = 1.0 / (4.0 * np.interp(t0 + 0.5 * T, t, dbar))
        half = max(6.0, 1.3 * drift_bins)
        bins = np.linspace(-half, half, 1201)
        f = f_mid + bins * df
        inst = np.array([sigma_xx(f, d) for d in d_t])
        panels.append(dict(T_d=T_d, bins=bins, inst=inst, drift=drift_bins, f_zero=f_zero, f_mid=f_mid, df=df))

    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2), dpi=100)
    axes = axes.ravel()
    lines_i, lines_a, texts = [], [], []
    for ax, pnl in zip(axes, panels):
        ax.set_yscale("log")
        y = pnl["inst"]
        ax.set_ylim(y.max() * 1e-8, y.max() * 3)
        ax.set_xlim(pnl["bins"][0], pnl["bins"][-1])
        ax.set_xlabel("frequency bin, relative to the zero at mid segment")
        ax.set_ylabel(r"$[\Sigma_{\rm inst}]_{XX}$ [Hz$^{-1}$]")
        drift = f"{pnl['drift']:.0f}" if pnl["drift"] >= 10 else f"{pnl['drift']:.2g}"
        ax.set_title(f"$T$ = {pnl['T_d']:g} days: the zero drifts {drift} bins", fontsize=11)
        (li,) = ax.plot([], [], color="C0", lw=1.2, label="at this instant")
        (la,) = ax.plot([], [], color="C3", lw=2.4, label="average over the segment so far")
        txt = ax.text(0.02, 0.05, "", transform=ax.transAxes, fontsize=10, ha="left", va="bottom",
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
        lines_i.append(li); lines_a.append(la); texts.append(txt)
    fig.suptitle("A zero of the TDI transfer function during a segment: the same orbit, four segment lengths", fontsize=12)
    fig.legend(handles=[lines_i[0], lines_a[0]], loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    images, durations = [], []
    for k in range(N_FRAMES):
        for pnl, li, la, txt in zip(panels, lines_i, lines_a, texts):
            li.set_data(pnl["bins"], pnl["inst"][k])
            la.set_data(pnl["bins"], pnl["inst"][: k + 1].mean(0))
            day = (k + 0.5) / N_FRAMES * pnl["T_d"]
            txt.set_text(f"day {day:.2f} of {pnl['T_d']:g}")
        fig.canvas.draw()
        im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1)
        images.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))
        durations.append(90 if 0 < k < N_FRAMES - 1 else 1200)
    durations[-1] = 2500
    OUT.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=False)
    print("wrote", OUT, "frames:", len(images), "length %.1f s" % (sum(durations) / 1000))


if __name__ == "__main__":
    main()
