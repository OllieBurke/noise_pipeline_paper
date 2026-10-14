"""Drawing helpers for the top row of ``fig_conditioning.py``.

``frequency_domain`` reads one conditioned segment and builds the instrument
covariance at the injected spectra with the kernels averaged over the segment;
``draw_full_band`` and ``draw_zooms`` draw it against the periodogram over the
band and within 2 mHz of each zero. Nothing is written when this module is
run; ``fig_conditioning.py`` composes the paper's figure from it.
"""

from __future__ import annotations

import time

import h5py
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from common import DATA_FILE, N_LTT_EPOCHS, SCIENCE_BAND, XYZ  # noqa: E402
from lisa_noise.io.read import load_segment  # noqa: E402
from lisa_noise.modelled.compute_covariance import (  # noqa: E402
    _averaged_kernels,
    _interpolate_ltts,
    _unit_conversions,
)
from lisa_noise.modelled.knots import psds_from_cfg  # noqa: E402

F_LOW_PLOT = 2e-5  # Hz, bottom of the full-band panels (below the science band)
ZOOM_HALF = 2.0e-3  # Hz, half-width of the zooms around each zero
NULLS = (0.03, 0.06, 0.09)  # Hz, where the zeros of the transfer are looked for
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


def null_centres(freq: np.ndarray, Cdiag: np.ndarray) -> list[int]:
    """Indices of the three zeros of one channel's transfer."""
    out = []
    for f0 in NULLS:
        sel = (freq > 0.97 * f0) & (freq < 1.03 * f0)
        out.append(int(np.flatnonzero(sel)[np.argmin(Cdiag[sel])]))
    return out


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
    P_T = (2.0 * dt / N) * np.abs(d_full[sel].sum(axis=1) / np.sqrt(3)) ** 2  # T = (X + Y + Z) / sqrt(3)

    # Instrument covariance at the injected (analytic) spectra: C = S_tm K_tm +
    # S_oms K_oms, kernels averaged over the LTT epochs of the segment, exactly
    # as the model of Sec. IV does on the science grid.
    t = time.perf_counter()
    epochs = t0 + ((np.arange(N_LTT_EPOCHS) + 0.5) / N_LTT_EPOCHS) * (N * dt)
    ltts = np.concatenate([_interpolate_ltts(seg.ltts, e) for e in epochs])
    S_tm, S_oms = psds_from_cfg(freq)
    c_tm, c_oms = _unit_conversions(freq)

    def covariance(ltt: np.ndarray) -> np.ndarray:
        _, K_tm, K_oms = _averaged_kernels(freq, ltt)
        return (S_tm * c_tm)[:, None, None] * K_tm + (S_oms * c_oms)[:, None, None] * K_oms

    C = covariance(ltts)
    # The same with the geometry frozen at the middle of the segment.
    C_mid = covariance(_interpolate_ltts(seg.ltts, t0 + 0.5 * N * dt))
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
        P_T=P_T,
        C=C,
        C_mid=C_mid,
        delta_f=1.0 / (N * dt),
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
