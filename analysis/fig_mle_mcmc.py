"""Maximum likelihood and the sampled posterior on one segment, three column figures.

- ``fig_mle_spectra.png``   the recovered test-mass and readout spectra: injected
                            seed, ±10 dex zoom maximum with its knots, posterior
                            median and 90% band from the chain;
- ``fig_mle_X.png``         the X channel: periodogram, the data model at the zoom
                            maximum (dashed) and its posterior median and 90% band,
                            over the band and within 4 mHz of each zero;
- ``fig_whiteness_mle.png`` the whitened residual at the zoom maximum against the
                            Gamma(3, 1) law.

Encoding, the same throughout: black is the injected seed, red dashed the zoom
maximum, green the posterior (solid median, shaded 90% band). The posterior
bands of X come from ``run_mcmc.py`` / ``bands.py``.

Usage: ``.venv/bin/python fig_mle_mcmc.py [segment]``
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from common import FIG, OUT, setup  # noqa: E402
from lisa_noise.spline import spline_basis  # noqa: E402

plt.rcParams.update({"savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})

ZOOM_HALF = 4e-3  # Hz about each zero
RED, PURPLE, GREY = "C3", "C4", "0.65"
LAB, TICK, LEG, TITLE = 14, 12, 11, 13


def spectrum_bands(S, samples, comp, fgrid, thin=4):
    """5, 50 and 95 percentiles of the spline spectrum over the chain."""
    kd = S.knots[comp]
    ghost = kd["ghost_mask"]
    sl = slice(0, S.n_free_tma) if comp == "tma" else slice(S.n_free_tma, None)
    sub = samples[::thin]
    vals = np.tile(kd["log10_value"], (sub.shape[0], 1))
    vals[:, ~ghost] = sub[:, sl]
    spec = 10.0 ** (vals @ spline_basis(kd["freq"], fgrid).T)
    return np.percentile(spec, [5, 50, 95], axis=0)


def posterior_handle(lw=2.0):
    """One legend entry for the posterior: shaded band with the median line on it."""
    return (Patch(color=PURPLE, alpha=0.45), Line2D([], [], color=PURPLE, lw=lw))


def draw_channel(ax, f, P, band, mle, lw=1.8):
    """Periodogram, posterior band and median of the data model, and the data
    model at the zoom maximum (dashed), drawn last."""
    ax.plot(f, P, color=GREY, lw=0.5)
    ax.fill_between(f, band[0], band[2], color=PURPLE, alpha=0.45, lw=0)
    ax.plot(f, band[1], color=PURPLE, lw=lw)
    ax.plot(f, mle, color=RED, lw=lw, ls="--")


def save(fig, name: str) -> None:
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("written", FIG / name)


def fig_spectra(S, x0, x_zoom, samples) -> None:
    fgrid = np.geomspace(S.freq[0], S.freq[-1], 600)
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 7.8), dpi=150, sharex=True, gridspec_kw=dict(hspace=0.16))
    for ax, (comp, unit, title) in zip(
        axes,
        (
            ("tma", r"$S_{\rm tm}$ [m$^2$ s$^{-4}$ Hz$^{-1}$]", "test-mass acceleration (TM)"),
            ("oms", r"$S_{\rm oms}$ [m$^2$ Hz$^{-1}$]", "readout (OMS)"),
        ),
    ):
        sl = slice(0, S.n_free_tma) if comp == "tma" else slice(S.n_free_tma, None)
        S0, Sz = (S.spectrum(comp, x[sl], fgrid) for x in (x0, x_zoom))
        band = spectrum_bands(S, samples, comp, fgrid)
        ax.fill_between(fgrid, band[0], band[2], color=PURPLE, alpha=0.45, lw=0)
        ax.loglog(fgrid, band[1], color=PURPLE, lw=2.0)
        ax.loglog(fgrid, S0, "k", lw=2.6)
        ax.loglog(fgrid, Sz, color=RED, lw=2.0, ls="--")
        ax.plot(S.knot_f[sl], 10 ** x_zoom[sl], "o", color=RED, ms=7)
        ax.set_ylabel(unit, fontsize=LAB)
        ax.set_title(title, fontsize=TITLE)
        ax.tick_params(labelsize=TICK)
    axes[-1].set_xlabel("f [Hz]", fontsize=LAB)
    axes[0].legend(
        [Line2D([], [], color="k", lw=2.6), Line2D([], [], color=RED, lw=2.0, ls="--"), posterior_handle()],
        ["injected (seed)", r"zoom scheme MLE, $\pm10$ in $\log_{10}$", "MCMC, median and 90% band"],
        fontsize=LEG,
        loc="upper center",
    )
    save(fig, "fig_mle_spectra.png")


def fig_X(S, mleX, P, bandX, centres) -> None:
    freq = S.freq
    fig = plt.figure(figsize=(6.4, 7.4), dpi=150)
    outer = fig.add_gridspec(2, 1, hspace=0.32, height_ratios=[1.2, 1])
    ax = fig.add_subplot(outer[0])
    draw_channel(ax, freq, P, bandX, mleX)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-46, 1e-36)
    ax.set_ylabel(r"$S_X$ [Hz$^{-1}$]", fontsize=LAB)
    ax.set_xlabel("f [Hz]", fontsize=LAB)
    ax.set_title(r"TDI $X$", fontsize=TITLE)
    ax.tick_params(labelsize=TICK)
    ax.legend(
        [Line2D([], [], color=GREY, lw=1.2), posterior_handle(), Line2D([], [], color=RED, lw=1.8, ls="--")],
        ["periodogram", "MCMC, median and 90% band", r"MLE, $\bar{\boldsymbol{\Sigma}}_{\rm data}$"],
        fontsize=LEG,
        loc="upper left",
    )
    inner = outer[1].subgridspec(1, 3, wspace=0.08)
    sels = [(freq > freq[j] - ZOOM_HALF) & (freq < freq[j] + ZOOM_HALF) for j in centres]
    lo = 0.3 * min(mleX[s].min() for s in sels)
    hi = 3 * max(mleX[s].max() for s in sels)
    for col, (j, s) in enumerate(zip(centres, sels)):
        axz = fig.add_subplot(inner[0, col])
        draw_channel(axz, freq[s] * 1e3, P[s], [b[s] for b in bandX], mleX[s])
        axz.set_yscale("log")
        axz.set_ylim(lo, hi)
        axz.set_xlim(freq[s][0] * 1e3, freq[s][-1] * 1e3)
        axz.xaxis.set_major_locator(MaxNLocator(3))
        axz.set_title(f"{freq[j] * 1e3:.0f} mHz", fontsize=TITLE)
        axz.tick_params(labelsize=TICK, labelleft=(col == 0))
        axz.set_xlabel("f [mHz]", fontsize=LAB)
        if col == 0:
            axz.set_ylabel(r"$S_X$ [Hz$^{-1}$]", fontsize=LAB)
    save(fig, "fig_mle_X.png")


def fig_whiteness(q) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    grid = np.linspace(0, 20, 400)
    n_bins = f"{q.size:,}".replace(",", " ")  # thin space as thousands separator
    ax.hist(q, bins=120, range=(0, 20), density=True, color="0.6", label=f"whitened residual $q_j$, {n_bins} bins")
    ax.plot(grid, stats.gamma.pdf(grid, 3.0), color=RED, lw=2.6, label=r"Gamma$(3, 1)$: $\frac{1}{2}\,q^{2}e^{-q}$")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlim(0, 20)
    ax.set_xlabel(r"$q_j$", fontsize=LAB)
    ax.set_ylabel(r"$p(q_j)$", fontsize=LAB)
    ax.set_title("whitened residual at the zoom MLE", fontsize=TITLE)
    ax.tick_params(labelsize=TICK)
    ax.legend(fontsize=LEG, loc="upper right")
    save(fig, "fig_whiteness_mle.png")


def main(segment: int = 0) -> None:
    S = setup(segment)
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    mc = np.load(OUT / f"mcmc_segment{segment}.npz")
    x0, x_zoom, samples = mle["x0"], mle["x_zoom20"], mc["samples"]
    pct = list(mc["percentiles"])
    i05, i50, i95 = (pct.index(p) for p in (5.0, 50.0, 95.0))

    C_data = np.asarray(S.model(S.freq, x_zoom))  # the data model at the zoom maximum
    mleX = np.real(C_data[:, 0, 0])
    P = S.periodogram()[:, 0]
    bandX = [mc["diag_data"][i, :, 0] for i in (i05, i50, i95)]  # data model, X
    centres = S.null_centres(np.asarray(S.model.unwindowed(S.freq, x_zoom)))

    fig_spectra(S, x0, x_zoom, samples)
    fig_X(S, mleX, P, bandX, centres)
    fig_whiteness(S.whitened(C_data))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
