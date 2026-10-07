"""Figures for Sec. III.B: the record before and after MojitoProcessor.

Nothing is re-run here. The Level-1 record is read from the raw L1 file and the
conditioned segments from the processed file that every other paper script
uses, so the figures show exactly the data the inference is handed.

- ``paper/figures/fig_pipeline_time.png``
      left: the Level-1 TDI streams over the thirty days, in Hz;
      right: the filtered, decimated, trimmed, segmented and tapered streams on
      the same time axis, the first two segments, the trimmed day shaded.
- ``paper/figures/fig_pipeline_freq.png``
      left: periodogram of one segment against the instrument covariance of
      Eq. (kernel_factorisation) at the injected spectra, light travel times
      averaged over the segment, from 20 uHz to the Nyquist frequency;
      right: zooms at the three zeros of the transfer.

The X row of the second figure is also the top row of ``fig_conditioning.py``,
which is what main.tex includes; the drawing helpers below are shared with it.

Usage: ``.venv/bin/python paper/fig_pipeline.py [segment]``
"""

from __future__ import annotations

import sys
import time

import h5py
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator, ScalarFormatter  # noqa: E402

from common import DATA_FILE, FIG, N_LTT_EPOCHS, ROOT, SCIENCE_BAND, XYZ  # noqa: E402
from lisa_noise.io.read import load_segment  # noqa: E402
from lisa_noise.modelled.compute_covariance import (  # noqa: E402
    _averaged_kernels,
    _interpolate_ltts,
    _unit_conversions,
)
from lisa_noise.modelled.knots import psds_from_cfg  # noqa: E402

RAW_FILE = ROOT / "lisa_data" / "simulated_noise_30_days_L1_ext.h5"
DAY = 86400.0
N_SEGMENTS_SHOWN = 2  # segments drawn in the right column of the time-domain figure
F_LOW_PLOT = 2e-5  # Hz, bottom of the full-band panels (below the science band)
ZOOM_HALF = 2.0e-3  # Hz, half-width of the zooms around each zero
NULLS = (0.03, 0.06, 0.09)  # Hz, where the zeros of the transfer are looked for
SEG_COLOURS = ("C0", "C1", "C2", "C3")
GREY_DATA = "0.55"

# Sized for a two-column (7 in) figure: 22 pt here prints at about 10 pt.
RC = {
    "font.size": 20,
    "axes.labelsize": 22,
    "axes.titlesize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 17,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "axes.formatter.use_mathtext": True,
}
plt.rcParams.update(RC)


# ── data ─────────────────────────────────────────────────────────────────────


def read_raw() -> tuple[float, np.ndarray, dict[str, np.ndarray]]:
    """Level-1 TDI streams (Hz) and their time stamps from the raw L1 file."""
    with h5py.File(RAW_FILE, "r") as f:
        s = f["tdis/sampling"].attrs
        t0, dt, n = float(s["t0"]), float(s["dt"]), int(s["size"])
        tdi = {ch: f[f"tdis/{ch}2"][:] for ch in XYZ}
    return t0, t0 + dt * np.arange(n), tdi


def read_segments() -> tuple[list[dict], dict]:
    """Conditioned, tapered segments (time domain) and the pipeline settings."""
    segs = []
    with h5py.File(DATA_FILE, "r") as f:
        params = {
            k: dict(f[f"pipeline_params/{k}"].attrs) for k in f["pipeline_params"]
        }
        keys = sorted(f["processed"], key=lambda k: int(k.replace("segment", "")))
        for k in keys:
            g = f[f"processed/{k}"]
            segs.append(
                dict(
                    name=k,
                    t=g["t"][:],
                    N=int(g.attrs["N"]),
                    dt=float(g.attrs["dt"]),
                    **{ch: g[ch][:] for ch in XYZ},
                )
            )
    return segs, params


def envelope(t: np.ndarray, x: np.ndarray, n_bins: int):
    """Per-bin min, max and mean of ``x``: millions of samples drawn as a band."""
    n = (x.size // n_bins) * n_bins
    xb, tb = x[:n].reshape(n_bins, -1), t[:n].reshape(n_bins, -1).mean(axis=1)
    return tb, xb.min(axis=1), xb.max(axis=1), xb.mean(axis=1)


def null_centres(freq: np.ndarray, Cdiag: np.ndarray) -> list[int]:
    """Indices of the three zeros of one channel's transfer."""
    out = []
    for f0 in NULLS:
        sel = (freq > 0.97 * f0) & (freq < 1.03 * f0)
        out.append(int(np.flatnonzero(sel)[np.argmin(Cdiag[sel])]))
    return out


# ── time domain: data and one row of panels ──────────────────────────────────


def time_domain(t0_raw, t_raw, tdi_raw, segs, params) -> dict:
    """What the time-domain panels draw: the record, the segments, the limits."""
    n_days = (t_raw[-1] - t0_raw + (t_raw[1] - t_raw[0])) / DAY
    shown = segs[:N_SEGMENTS_SHOWN]
    return dict(
        t0_raw=t0_raw,
        days_raw=(t_raw - t0_raw) / DAY,
        tdi_raw=tdi_raw,
        shown=shown,
        n_days=n_days,
        trim_days=0.5 * float(params["trim"]["fraction"]) * n_days,
        t_end=(shown[-1]["t"][-1] + shown[-1]["dt"] - t0_raw) / DAY,
        # one scale for every channel's conditioned panel
        y_lim=1.1 * max(np.abs(s[ch]).max() for s in shown for ch in XYZ),
    )


def draw_time_row(ax_raw, ax_proc, ch: str, td: dict) -> None:
    """One channel: the Level-1 record (left), the conditioned segments (right)."""
    # Level-1 record in mHz: out-of-band readout noise fills the band.
    tb, lo, hi, mean = envelope(td["days_raw"], td["tdi_raw"][ch] * 1e3, 4000)
    ax_raw.fill_between(tb, lo, hi, color="0.2", lw=0)
    ax_raw.plot(tb, mean, color="0.2", lw=0.8)
    ax_raw.set_ylabel(rf"${ch}$ [mHz]")
    ax_raw.set_xlim(0, td["n_days"])

    # Conditioned, tapered segments, the first N_SEGMENTS_SHOWN of them.
    for s, col in zip(td["shown"], SEG_COLOURS):
        d = (s["t"] - td["t0_raw"]) / DAY
        tb, lo, hi, _ = envelope(d, s[ch], 960)
        ax_proc.fill_between(tb, lo, hi, color=col, lw=0)
    ax_proc.axvspan(0, td["trim_days"], color="C3", alpha=0.15, lw=0)
    ax_proc.set_xlim(0, td["t_end"] + 0.3)
    ax_proc.set_ylim(-td["y_lim"], td["y_lim"])
    ax_proc.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((0, 0))
    ax_proc.yaxis.set_major_formatter(fmt)
    ax_proc.set_ylabel(rf"${ch}$ [$\Delta\nu/\nu_0$]")


def segment_handles(td: dict) -> list[Patch]:
    """Legend entries for the conditioned panels: the segments and the trim."""
    handles = [
        Patch(color=c, label=f"segment {k}")
        for k, c in enumerate(SEG_COLOURS[: len(td["shown"])])
    ]
    handles += [
        Patch(color="C3", alpha=0.15, label=f"trimmed ({td['trim_days']:g} day)")
    ]
    return handles


# ── frequency domain: data and the panels of one channel ─────────────────────


def frequency_domain(segment: int) -> dict:
    """Periodogram of one conditioned segment and the instrument covariance."""
    seg = load_segment(str(DATA_FILE), segment, SCIENCE_BAND)
    N, dt, t0 = seg.n_samples, seg.delta_t, seg.t0

    # Full periodogram of the stored, tapered samples, below the band included.
    with h5py.File(DATA_FILE, "r") as f:
        x = np.column_stack([f[f"processed/segment{segment}/{ch}"][:] for ch in XYZ])
    f_full = np.fft.rfftfreq(N, dt)
    d_full = np.fft.rfft(x, axis=0)
    band = (f_full >= SCIENCE_BAND[0]) & (f_full <= SCIENCE_BAND[1])
    assert np.allclose(d_full[band], seg.data_xyz), (
        "stored samples differ from the loaded segment"
    )
    sel = (f_full >= F_LOW_PLOT) & (f_full <= SCIENCE_BAND[1])
    freq = f_full[sel]
    P = (2.0 * dt / N) * np.abs(d_full[sel]) ** 2

    # Instrument covariance at the injected (analytic) spectra: C = S_tm K_tm +
    # S_oms K_oms, kernels averaged over the LTT epochs of the segment, exactly
    # as the model of Sec. IV does on the science grid.
    t = time.perf_counter()
    epochs = t0 + ((np.arange(N_LTT_EPOCHS) + 0.5) / N_LTT_EPOCHS) * (N * dt)
    ltts = np.concatenate([_interpolate_ltts(seg.ltts, e) for e in epochs])
    _, K_tm, K_oms = _averaged_kernels(freq, ltts)
    S_tm, S_oms = psds_from_cfg(freq)
    c_tm, c_oms = _unit_conversions(freq)
    C = (S_tm * c_tm)[:, None, None] * K_tm + (S_oms * c_oms)[:, None, None] * K_oms
    print(
        f"instrument covariance on {freq.size} bins x {N_LTT_EPOCHS} epochs: {time.perf_counter() - t:.0f} s"
    )

    # Diagnostics for the caption (not for the paper's numbers).
    edges = [2e-5, 5e-5, 1e-4, 1e-3, 1e-2, 3e-2, 8.5e-2, 1e-1]
    print("band-mean periodogram / instrument covariance (X):")
    for a, b in zip(edges[:-1], edges[1:]):
        s = (freq >= a) & (freq < b)
        print(f"  [{a:.1e}, {b:.1e}): {np.mean(P[s, 0] / np.real(C[s, 0, 0])):.3f}")

    return dict(
        segment=segment,
        freq=freq,
        P=P,
        C=C,
        hp=float(seg.processing_kwargs["filter"]["highpass_cutoff"]),
        in_band=freq >= SCIENCE_BAND[0],
    )


def draw_full_band(ax, i: int, fd: dict, *, flow_label: bool) -> None:
    """Channel ``i`` from F_LOW_PLOT to Nyquist: periodogram against SEGWO."""
    freq, P, hp = fd["freq"], fd["P"], fd["hp"]
    Cd = np.real(fd["C"][:, i, i])
    ax.loglog(freq, P[:, i], color=GREY_DATA, lw=0.7, label="periodogram")
    ax.loglog(freq, Cd, color="C0", lw=2.4, label="SEGWO")
    ax.axvspan(F_LOW_PLOT, SCIENCE_BAND[0], color="C3", alpha=0.12, lw=0, zorder=0)
    ax.axvline(hp, color="k", ls=":", lw=1.5)
    ax.set_xlim(F_LOW_PLOT, SCIENCE_BAND[1])
    y_lo = 0.2 * Cd.min()
    ax.set_ylim(y_lo, 4 * max(Cd.max(), P[:, i].max()))
    ax.set_ylabel(rf"$S_{{{XYZ[i]}}}$ [1/Hz]")
    if flow_label:
        ax.text(
            hp * 1.2,
            y_lo * 4,
            rf"$f_{{\rm low}} = {hp * 1e6:.0f}\,\mu$Hz",
            fontsize=18,
            ha="left",
            va="bottom",
        )


def draw_zooms(
    fig, specs, i: int, fd: dict, *, titles: bool, xlabels: bool, ylabels: str
) -> list:
    """Channel ``i`` within ZOOM_HALF of each zero, the three sharing a y axis.

    ``specs`` are the three SubplotSpecs to draw into, left to right.
    ``ylabels`` is where the y tick labels go: "left" (first zoom) or "right"
    (last zoom, clear of a full-band panel to the left).
    """
    freq, P = fd["freq"], fd["P"]
    Cd = np.real(fd["C"][:, i, i])
    centres = null_centres(
        np.where(fd["in_band"], freq, np.nan), np.where(fd["in_band"], Cd, np.inf)
    )
    row = []
    for c, j in enumerate(centres):
        axz = fig.add_subplot(specs[c], sharey=row[0] if row else None)
        row.append(axz)
        s = (freq > freq[j] - ZOOM_HALF) & (freq < freq[j] + ZOOM_HALF)
        fz = freq[s] * 1e3
        axz.semilogy(fz, P[s, i], color=GREY_DATA, lw=0.8)
        axz.semilogy(fz, Cd[s], color="C0", lw=2.4)
        axz.xaxis.set_major_locator(MaxNLocator(3))
        axz.set_xlim(fz[0], fz[-1])
        if titles:
            axz.set_title(f"{freq[j] * 1e3:.0f} mHz")
        axz.tick_params(
            labelleft=(ylabels == "left" and c == 0),
            labelright=(ylabels == "right" and c == 2),
        )
        if xlabels:
            axz.set_xlabel("f [mHz]")
        else:
            axz.tick_params(labelbottom=False)
    row[0].set_ylim(0.2 * Cd[centres].min(), None)
    return row


def spectrum_handles() -> list[Line2D]:
    return [
        Line2D([], [], color=GREY_DATA, lw=1.5, label="periodogram"),
        Line2D([], [], color="C0", lw=2.4, label="SEGWO"),
    ]


# ── figure 1: time domain ────────────────────────────────────────────────────


def fig_time(td: dict) -> None:
    fig, axes = plt.subplots(
        3, 2, figsize=(16, 9), gridspec_kw=dict(wspace=0.24, hspace=0.10)
    )
    for i, ch in enumerate(XYZ):
        draw_time_row(axes[i, 0], axes[i, 1], ch, td)
        if i < 2:
            for a in axes[i]:
                a.tick_params(labelbottom=False)

    axes[0, 0].set_title("Instrumental noise (4 Hz)")
    axes[0, 1].set_title("After post-processing (0.2 Hz)")
    for ax in axes[-1]:
        ax.set_xlabel("time [days]")
    handles = segment_handles(td)
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=len(handles),
        frameon=False,
        handlelength=1.2,
        columnspacing=1.6,
    )
    fig.savefig(FIG / "fig_pipeline_time.png")
    plt.close(fig)


# ── figure 2: frequency domain ───────────────────────────────────────────────


def fig_freq(fd: dict) -> None:
    fig = plt.figure(figsize=(16, 9.5))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.6, 3.0], wspace=0.13)
    gs_full = outer[0].subgridspec(3, 1, hspace=0.12)
    gs_zoom = outer[1].subgridspec(3, 3, wspace=0.08, hspace=0.12)
    ax_full = []
    for i in range(len(XYZ)):
        ax = fig.add_subplot(gs_full[i], sharex=ax_full[0] if ax_full else None)
        ax_full.append(ax)
        draw_full_band(ax, i, fd, flow_label=(i == 2))
        if i < 2:
            ax.tick_params(labelbottom=False)
        # y tick labels on the right of the last zoom only, clear of the full-band panel
        draw_zooms(
            fig,
            [gs_zoom[i, c] for c in range(3)],
            i,
            fd,
            titles=(i == 0),
            xlabels=(i == 2),
            ylabels="right",
        )

    ax_full[0].set_title(f"post-processed segment {fd['segment']}")
    ax_full[-1].set_xlabel("f [Hz]")
    ax_full[0].legend(
        handles=spectrum_handles(), loc="lower right", framealpha=0.95, handlelength=1.8
    )
    fig.savefig(FIG / "fig_pipeline_freq.png")
    plt.close(fig)


def main(segment: int = 0) -> None:
    t = time.perf_counter()
    t0_raw, t_raw, tdi_raw = read_raw()
    segs, params = read_segments()
    td = time_domain(t0_raw, t_raw, tdi_raw, segs, params)
    del t_raw, tdi_raw
    fig_time(td)
    print(f"time-domain figure: {time.perf_counter() - t:.0f} s")
    del td
    fig_freq(frequency_domain(segment))
    print("figures written to", FIG)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
