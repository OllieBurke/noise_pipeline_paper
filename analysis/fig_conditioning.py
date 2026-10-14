"""The conditioned data against the models, one single-column figure per step.

Segment 0 of the paper's beta = 31 data set, nothing re-run. Three figures in
the order the paper meets them, plus one for the beta = 5 comparison:

- ``fig_data_vs_instrument.png`` (Sec. III B), three panels: the periodogram
  of T over the analysis band against the instrument covariance from SEGWO
  with the geometry frozen at the middle of the segment, which by eye agree;
  then X within 500 bins of the 30 mHz zero, where the frozen geometry does
  not describe the smeared zero of the data; then X within 4 mHz of the
  60 mHz zero, which the decimation has filled with aliased power. T is the
  channel in which artefacts of the conditioning show first. The single
  panel versions, ``fig_data_vs_instrument`` and ``fig_frozen_zeros``, remain.
- ``fig_averaged_zero.png`` (Sec. IV B): the 30 mHz zero again, the frozen
  covariance against the kernels averaged over n_e = 8 epochs, with an inset
  of the bottom 16 bins to either side, where the two differ.
- ``fig_data_model_zero.png`` (Sec. IV C): the 60 mHz zero, the periodogram
  against the frozen instrument covariance and the data model, both at the
  injected spectra.
- ``fig_beta_T.png``: TDI T at the low-frequency edge for beta = 5 and 31.

Usage: ``.venv/bin/python fig_conditioning.py [out_dir]`` (default ``../figures/paper``)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import beta_experiment as be  # noqa: E402
import fig_pipeline as fp  # noqa: E402
from common import DATA_FILES, FIG, SCIENCE_BAND, to_aet  # noqa: E402

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else FIG
SEGMENT = 0
HALF_BINS = 500  # the window about the 30 mHz zero, in bins; the zero drifts 8 bins over the segment
GREY = "0.6"
LAB, TICK, LEG, TITLE = 14, 12, 11, 13

matplotlib.rcdefaults()  # the two modules above set large fonts at import; these panels are sized for one column
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.formatter.use_mathtext": True, "savefig.dpi": 150})
L_INST_MID = r"$\boldsymbol{\Sigma}_{\rm inst}$, geometry at $t_{\rm mid}$"
L_INST_AVG = r"$\bar{\boldsymbol{\Sigma}}_{\rm inst}$, $n_e = 8$ epochs"
L_DATA = r"$\bar{\boldsymbol{\Sigma}}_{\rm data}$"


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / name)
    plt.close(fig)
    print("written", OUT_DIR / name)


def zero_index(freq: np.ndarray, Cd: np.ndarray, f0: float, in_band=None) -> int:
    sel = (freq > 0.97 * f0) & (freq < 1.03 * f0)
    if in_band is not None:
        sel &= in_band
    return int(np.flatnonzero(sel)[np.argmin(Cd[sel])])


def draw_narrow(ax, fd: dict, j: int, models: list[tuple[np.ndarray, str, str, str]]) -> None:
    """Within HALF_BINS of bin ``j``: the periodogram and the models, x in bins from the zero."""
    sl = slice(j - HALF_BINS, j + HALF_BINS + 1)
    bins = np.arange(-HALF_BINS, HALF_BINS + 1)
    P = fd["P"][sl, 0]
    ax.plot(bins, P, color=GREY, lw=0.6, label="periodogram")
    for C, color, ls, lab in models:
        ax.plot(bins, C[sl], color=color, ls=ls, lw=2.2, label=lab)
    ax.set_yscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0.03 * np.real(fd["C"][j, 0, 0]), 3 * P.max())  # the floor from the averaged model's zero
    ax.set_xlabel(rf"bins from the {fd['freq'][j] * 1e3:.0f} mHz zero ($\Delta f = {fd['delta_f'] * 1e6:.2f}\,\mu$Hz)", fontsize=LAB)
    ax.set_ylabel(r"$S_X$ [Hz$^{-1}$]", fontsize=LAB)
    ax.tick_params(labelsize=TICK)


def draw_wide(ax, freq: np.ndarray, j: int, half: float, P: np.ndarray, models: list) -> None:
    """Within ``half`` Hz of bin ``j``: periodogram as a line, models as lines."""
    s = (freq > freq[j] - half) & (freq < freq[j] + half)
    fz = freq[s] * 1e3
    ax.plot(fz, P[s], color=GREY, lw=0.6, label="periodogram")
    for C, color, ls, lab in models:
        ax.plot(fz, C[s], color=color, ls=ls, lw=2.2, label=lab)
    ax.set_yscale("log")
    ax.set_xlim(fz[0], fz[-1])
    ax.set_ylim(0.3 * min(C[s].min() for C, *_ in models), 4 * P[s].max())
    ax.set_xlabel("f [mHz]", fontsize=LAB)
    ax.set_ylabel(r"$S_X$ [Hz$^{-1}$]", fontsize=LAB)
    ax.tick_params(labelsize=TICK)


def fig_data_vs_instrument(fd: dict, channel: str = "T") -> None:
    """Full band, periodogram against the frozen instrument covariance, X or T."""
    freq = fd["freq"]
    if channel == "X":
        P, Cm = fd["P"][:, 0], np.real(fd["C_mid"][:, 0, 0])
    else:
        P, Cm = fd["P_T"], np.real(to_aet(fd["C_mid"])[:, 2, 2])
    s = fd["in_band"]  # the analysis band only
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.loglog(freq[s], P[s], color=GREY, lw=0.6, label="periodogram")
    ax.loglog(freq[s], Cm[s], color="C0", lw=2.2, label=L_INST_MID)
    ax.set_xlim(SCIENCE_BAND[0], SCIENCE_BAND[1])
    ax.set_ylim(0.2 * Cm[s].min(), 4 * max(Cm[s].max(), P[s].max()))
    ax.set_xlabel("f [Hz]", fontsize=LAB)
    ax.set_ylabel(rf"$S_{channel}$ [Hz$^{{-1}}$]", fontsize=LAB)
    ax.tick_params(labelsize=TICK)
    ax.set_title(f"TDI ${channel}$, post-processed segment {fd['segment']}", fontsize=TITLE)
    ax.legend(loc="lower right", fontsize=LEG, framealpha=0.95)
    save(fig, "fig_data_vs_instrument.png")


def fig_data_vs_instrument_3x1(fd: dict, j30: int, j60: int) -> None:
    """Fig. 1: T over the band, then X at the two zeros, one column figure."""
    freq, P = fd["freq"], fd["P"][:, 0]
    Cm = np.real(fd["C_mid"][:, 0, 0])
    P_T, Cm_T = fd["P_T"], np.real(to_aet(fd["C_mid"])[:, 2, 2])
    s = fd["in_band"]
    fig, (ax, bx, cx) = plt.subplots(3, 1, figsize=(6.4, 11.0), dpi=150)
    ax.loglog(freq[s], P_T[s], color=GREY, lw=0.6, label="periodogram")
    ax.loglog(freq[s], Cm_T[s], color="C0", lw=2.2, label=L_INST_MID)
    ax.set_xlim(SCIENCE_BAND[0], SCIENCE_BAND[1])
    ax.set_ylim(0.2 * Cm_T[s].min(), 4 * max(Cm_T[s].max(), P_T[s].max()))
    ax.set_xlabel("f [Hz]", fontsize=LAB)
    ax.set_ylabel(r"$S_T$ [Hz$^{-1}$]", fontsize=LAB)
    ax.tick_params(labelsize=TICK)
    ax.set_title(f"TDI $T$, post-processed segment {fd['segment']}", fontsize=TITLE)
    ax.legend(loc="lower right", fontsize=LEG, framealpha=0.95)
    draw_narrow(bx, fd, j30, [(Cm, "C0", "-", L_INST_MID)])
    bx.set_title("TDI $X$, the 30 mHz zero", fontsize=TITLE)
    draw_wide(cx, freq, j60, 4e-3, P, [(Cm, "C0", "-", L_INST_MID)])
    cx.set_title("TDI $X$, the 60 mHz zero", fontsize=TITLE)
    save(fig, "fig_data_vs_instrument.png")


def fig_frozen_zeros(fd: dict, j30: int, j60: int) -> None:
    freq, P = fd["freq"], fd["P"][:, 0]
    Cm = np.real(fd["C_mid"][:, 0, 0])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 7.6), dpi=150)
    draw_narrow(ax, fd, j30, [(Cm, "C0", "-", L_INST_MID)])
    ax.set_title("The 30 mHz zero", fontsize=TITLE)
    ax.legend(loc="upper center", fontsize=LEG, framealpha=0.95)
    draw_wide(bx, freq, j60, 4e-3, P, [(Cm, "C0", "-", L_INST_MID)])
    bx.set_title("The 60 mHz zero", fontsize=TITLE)
    bx.legend(loc="lower left", fontsize=LEG, framealpha=0.95)
    save(fig, "fig_frozen_zeros.png")


def fig_averaged_zero(fd: dict, j30: int) -> None:
    Cm = np.real(fd["C_mid"][:, 0, 0])
    Ca = np.real(fd["C"][:, 0, 0])
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    draw_narrow(ax, fd, j30, [(Cm, "C0", "--", L_INST_MID), (Ca, "C3", "-", L_INST_AVG)])
    ax.set_title("The 30 mHz zero", fontsize=TITLE)
    ax.legend(loc="lower right", fontsize=LEG, framealpha=0.95)
    # the inset: the bottom of the zero, 16 bins to either side, where the two models differ
    h = 16
    ins = ax.inset_axes([0.08, 0.10, 0.33, 0.40])
    sl = slice(j30 - h, j30 + h + 1)
    bins = np.arange(-h, h + 1)
    ins.plot(bins, fd["P"][sl, 0], color=GREY, lw=0.8)
    ins.plot(bins, Cm[sl], color="C0", ls="--", lw=1.6)
    ins.plot(bins, Ca[sl], color="C3", lw=1.6)
    ins.set_yscale("log")
    ins.set_xlim(-h, h)
    ins.set_ylim(0.03 * Ca[j30], 10 * Ca[j30 - h])
    ins.tick_params(labelsize=8)
    ins.set_title(rf"$\pm {h}$ bins", fontsize=9, pad=2)
    ins.grid(True, alpha=0.3)
    save(fig, "fig_averaged_zero.png")


def fig_data_model_zero(r: dict, fd: dict) -> None:
    """The 60 mHz zero of Fig. 2 (bottom) again, with the data model added."""
    freq, P = r["freq"], r["P"][:, 0]
    Cd = np.real(r["C_data"][:, 0, 0])
    Cm = np.real(fd["C_mid"][fd["in_band"], 0, 0])  # the frozen covariance on the band grid
    assert Cm.size == freq.size
    j = zero_index(freq, Cm, 0.06)
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    draw_wide(ax, freq, j, 4e-3, P, [(Cm, "C0", "--", L_INST_MID), (Cd, "C3", "--", L_DATA)])
    ax.set_title("The 60 mHz zero, accounting for post-processing", fontsize=TITLE)
    ax.legend(loc="lower left", fontsize=LEG, framealpha=0.95)
    save(fig, "fig_data_model_zero.png")


def fig_beta_T(res: list[dict]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 7.2), dpi=150, sharex=True)
    y_lo = 0.3 * min(r["C_inst_T"][r["freq"] <= 3e-3].min() for r in res)
    y_hi = 4 * max(r["P_T"][r["freq"] <= 3e-3].max() for r in res)
    for ax, r in zip(axes, res):
        f = r["freq"]
        s = f <= 3e-3
        ax.loglog(f[s], r["P_T"][s], color=GREY, lw=0.6, label="periodogram")
        ax.loglog(f[s], r["C_inst_T"][s], color="C0", lw=2.2, ls="--", label=L_INST_AVG)
        ax.loglog(f[s], r["C_data_T"][s], color="C3", lw=2.2, ls="--", label=L_DATA)
        ax.set_xlim(SCIENCE_BAND[0], 3e-3)
        ax.set_ylim(y_lo, y_hi)
        ax.set_ylabel(r"$S_T$ [Hz$^{-1}$]", fontsize=LAB)
        ax.tick_params(labelsize=TICK)
        ax.set_title(rf"TDI $T$, low-frequency edge, Kaiser $\beta = {r['kaiser']:g}$", fontsize=TITLE)
    axes[1].set_xlabel("f [Hz]", fontsize=LAB)
    axes[1].legend(loc="upper left", fontsize=LEG, framealpha=0.95)
    save(fig, "fig_beta_T.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    fd = fp.frequency_domain(SEGMENT)
    Cm = np.real(fd["C_mid"][:, 0, 0])
    j30 = zero_index(fd["freq"], Cm, 0.03, fd["in_band"])
    j60 = zero_index(fd["freq"], Cm, 0.06, fd["in_band"])
    res = [be.analyse(DATA_FILES[5.0], "beta = 5"), be.analyse(DATA_FILES[31.0], "beta = 31")]
    print(f"data and models: {time.perf_counter() - t:.0f} s")
    fig_data_vs_instrument_3x1(fd, j30, j60)
    fig_averaged_zero(fd, j30)
    fig_data_model_zero(res[1], fd)
    fig_beta_T(res)


if __name__ == "__main__":
    main()
