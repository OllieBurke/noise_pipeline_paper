"""Corner plots of the sampled posterior of ``run_mcmc.py`` (appendix figures).

Every axis is the departure of a knot value from the injected one, in decades
(log10 of the spectrum at the knot, in requirement units, minus the seed), so the
truth sits at zero on every panel (black lines, a red dot on the 2D panels);
the posterior is purple. The zoom
maximum is the red line, and
the Laplace approximation about it, the Gaussian with covariance Gamma^-1 of
Table II, is drawn in red dashes: its marginal on the diagonal and its 1 and
2 sigma ellipses on the 2D panels, so that the ratio Xi of the table can be
read by eye. Where the posterior is Gaussian the red dashes lie on the purple.

- ``paper/figures/fig_corner_tm.png``   the nine test-mass knots
- ``paper/figures/fig_corner_oms.png``  the eight readout knots

Usage: ``.venv/bin/python paper/fig_corner.py [segment]``
"""

from __future__ import annotations

import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import corner  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

from common import FIG, OUT, SCIENCE_BAND  # noqa: E402
from lisa_noise.modelled.knots import build_knots  # noqa: E402

plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})

LEVELS = (1 - np.exp(-0.5), 1 - np.exp(-2.0))  # 1 and 2 sigma of a 2-d Gaussian


def fmt_freq(f: float) -> str:
    return f"{f * 1e3:.2f} mHz" if f < 1e-2 else f"{f * 1e3:.0f} mHz"


def load(segment: int):
    mc = np.load(OUT / f"mcmc_segment{segment}.npz")
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    samples, x0 = mc["samples"], mle["x0"]
    knots = build_knots(mc["freq"], science_band=SCIENCE_BAND)
    f_tm = knots["tma"]["freq"][~knots["tma"]["ghost_mask"]]
    f_oms = knots["oms"]["freq"][~knots["oms"]["ghost_mask"]]
    n_tm = f_tm.size
    assert n_tm + f_oms.size == samples.shape[1]
    labels = [f"tm\n{fmt_freq(f)}" for f in f_tm] + [
        f"oms\n{fmt_freq(f)}" for f in f_oms
    ]
    cov = np.linalg.inv(mle["gamma"])  # the Laplace covariance, Gamma^-1
    assert np.allclose(np.sqrt(np.diag(cov)), mle["sigma_laplace"])
    return samples - x0, labels, n_tm, mle["x_zoom20"] - x0, cov


def overlay_mle(fig, dev, mle_dev, cov, bins: int) -> None:
    """The zoom maximum on every panel (red line) and the Laplace Gaussian about
    it (red dashes): its marginal on the diagonal, scaled to the histogram of
    counts corner draws there, and its 1 and 2 sigma ellipses on the 2D panels."""
    n = dev.shape[1]
    corner.overplot_lines(fig, mle_dev, color="C3", lw=1.4)
    axes = np.array(fig.axes).reshape(n, n)
    sigma = np.sqrt(np.diag(cov))
    t = np.linspace(0, 2 * np.pi, 200)
    for i in range(n):
        ax = axes[i, i]
        area = dev.shape[0] * np.ptp(dev[:, i]) / bins  # samples x bin width
        lo, hi = ax.get_xlim()
        x = np.linspace(lo, hi, 400)
        ax.plot(x, area * stats.norm.pdf(x, mle_dev[i], sigma[i]), color="C3", ls="--", lw=1.6)
        ax.set_ylim(0, max(ax.get_ylim()[1], 1.08 * area * stats.norm.pdf(0, 0, sigma[i])))
        for j in range(i):  # the panel of (x = knot j, y = knot i)
            ax = axes[i, j]
            S = cov[np.ix_([j, i], [j, i])]
            w, v = np.linalg.eigh(S)
            for r in (1.0, 2.0):
                e = r * (v @ (np.sqrt(w)[:, None] * np.vstack([np.cos(t), np.sin(t)])))
                ax.plot(mle_dev[j] + e[0], mle_dev[i] + e[1], color="C3", ls="--", lw=1.2)
            ax.plot(0.0, 0.0, "o", color="C3", mec="k", mew=0.5, ms=7, zorder=10)  # the truth
    fig.legend(
        [Line2D([], [], color="C4", lw=3), Line2D([], [], color="k", lw=3),
         Line2D([], [], color="C3", lw=3), Line2D([], [], color="C3", lw=3, ls="--")],
        ["MCMC", "injected", r"zoom MLE, $\lambda_{\rm MLE}$", r"Gaussian with covariance $\boldsymbol{\Gamma}^{-1}$"],
        loc="upper right", bbox_to_anchor=(0.98, 0.98), fontsize=30, frameon=False, handlelength=2.5,
    )


def make_corner(dev, labels, path, big: bool, mle_dev=None, cov=None):
    # Printed at full text width (7 in): the 17-knot figure shrinks by ~0.3, the blocks by ~0.5.
    n = dev.shape[1]
    size = 1.3 * n if big else 1.6 * n
    kw = dict(
        bins=40,
        smooth=1.0,
        levels=LEVELS,
        truths=np.zeros(n),
        truth_color="k",
        color="C4",
        plot_datapoints=False,
        fill_contours=True,
        label_kwargs=dict(fontsize=17 if big else 18),
        max_n_ticks=3,
        labelpad=0.02 if big else 0.12,
    )
    if big:
        fig = corner.corner(dev, labels=labels, **kw)
        for (
            ax
        ) in fig.get_axes():  # keep the shapes, drop the tick labels: too dense to read
            ax.tick_params(labelbottom=False, labelleft=False, length=2)
    else:
        fig = corner.corner(dev, labels=labels, **kw)
        for ax in fig.get_axes():
            ax.tick_params(labelsize=13)
    if mle_dev is not None:
        overlay_mle(fig, dev, mle_dev, cov, kw["bins"])
    fig.set_size_inches(size, size)
    fig.savefig(path)
    plt.close(fig)


def main(segment: int = 0) -> None:
    dev, labels, n_tm, mle_dev, cov = load(segment)
    tm, oms = slice(0, n_tm), slice(n_tm, None)
    make_corner(dev[:, tm], labels[tm], FIG / "fig_corner_tm.png", big=False, mle_dev=mle_dev[tm], cov=cov[tm, tm])
    make_corner(dev[:, oms], labels[oms], FIG / "fig_corner_oms.png", big=False, mle_dev=mle_dev[oms], cov=cov[oms, oms])
    sd = dev.std(axis=0)
    print("posterior width (dex) per knot:", " ".join(f"{s:.2f}" for s in sd))
    print("figures written to", FIG)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
