"""Figures that need only the MLE output of ``run_mle.py`` (no chain).

- ``paper/figures/fig_model_ingredients.png``  seed spectra, knots, ghosts, a prior draw

The whitened residual at the zoom maximum is drawn by ``fig_mle_mcmc.py``
(bottom right of its figure); ``whiteness_mle_segment{k}.json`` holds its tests.

Usage: ``.venv/bin/python paper/fig_mle_only.py [segment]``
"""

from __future__ import annotations

import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyse import whiteness_tests  # noqa: E402
from common import FIG, OUT, SEED, save_json, setup  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def fig_ingredients(S, out=None, ff: bool = False) -> None:
    """The seed spectra with the free and ghost knots and one prior draw, two
    stacked panels. In requirement units by default, where the knots cluster
    about the minimum of the test-mass spectrum; ``ff`` draws them in the
    fractional-frequency units of Eq. 6 of the paper on one shared scale."""
    from lisa_noise.modelled.compute_covariance import _unit_conversions
    from lisa_noise.spline import spline_basis

    fgrid = np.geomspace(S.freq[0] * 0.6, S.freq[-1] * 1.7, 600)
    rng = np.random.default_rng(SEED)
    specs = (
        ("tma", r"$S_{\rm tm}$ [m$^2$ s$^{-4}$ Hz$^{-1}$]", r"$S^{\rm ff}_{\rm tm}$ [Hz$^{-1}$]", "test-mass acceleration (TM)"),
        ("oms", r"$S_{\rm oms}$ [m$^2$ Hz$^{-1}$]", r"$S^{\rm ff}_{\rm oms}$ [Hz$^{-1}$]", "readout (OMS)"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 7.8), sharex=True, sharey=ff, gridspec_kw=dict(hspace=0.16))
    for ax, (comp, unit, unit_ff, title) in zip(axes, specs):
        kd = S.knots[comp]
        ghost = kd["ghost_mask"]
        seed = kd["log10_value"]
        draw = seed.copy()
        draw[~ghost] += rng.uniform(-2, 2, size=(~ghost).sum())  # prior draw, narrowed to ±2 dex
        B = spline_basis(kd["freq"], fgrid)
        c_grid = dict(zip(("tma", "oms"), _unit_conversions(fgrid)))[comp] if ff else 1.0
        c_knot = dict(zip(("tma", "oms"), _unit_conversions(kd["freq"])))[comp] if ff else 1.0
        ax.loglog(fgrid, 10 ** (B @ seed) * c_grid, "k", lw=2.0, label="seed (injected)")
        ax.loglog(fgrid, 10 ** (B @ draw) * c_grid, "C1", lw=1.5, ls="--", label=r"one prior draw ($\pm2$ in $\log_{10}$)")
        ax.plot(kd["freq"][~ghost], 10 ** seed[~ghost] * np.asarray(c_knot)[~ghost] if ff else 10 ** seed[~ghost], "o", color="C0", ms=7, label="free knots")
        ax.plot(kd["freq"][ghost], 10 ** seed[ghost] * np.asarray(c_knot)[ghost] if ff else 10 ** seed[ghost], "x", color="C3", ms=9, mew=2.0, label="ghost knots")
        ax.axvspan(S.freq[0], S.freq[-1], color="0.93", zorder=0)
        if comp == "tma":
            f_turn = kd["freq"][~ghost][np.argmin(seed[~ghost])]
            ax.axvline(f_turn, color="0.5", ls=":", lw=1.0)
            if ff:
                from matplotlib.transforms import blended_transform_factory

                ax.text(f_turn * 1.15, 0.04, r"$f_{\rm turn}$", fontsize=13, color="0.4",
                        transform=blended_transform_factory(ax.transData, ax.transAxes))
            else:
                ax.text(f_turn * 1.1, 10 ** seed.min() * 3, r"$f_{\rm turn}$", fontsize=13, color="0.4")
        ax.set_ylabel(unit_ff if ff else unit, fontsize=15)
        ax.set_title(title, fontsize=16)
        ax.tick_params(labelsize=12)
    axes[-1].set_xlabel("f [Hz]", fontsize=15)
    axes[0].legend(fontsize=12, loc="upper center")  # the entries are the same in both panels
    fig.savefig(out or FIG / "fig_model_ingredients.png")
    plt.close(fig)


def main(segment: int = 0) -> None:
    S = setup(segment)
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    x0, x_single, x_zoom = mle["x0"], mle["x_single"], mle["x_zoom20"]
    fig_ingredients(S)
    q = {
        k: S.whitened(S.model(S.freq, x))
        for k, x in (("injected", x0), ("single", x_single), ("zoom", x_zoom))
    }
    tests = {k: whiteness_tests(v, k) for k, v in q.items()}
    save_json(OUT / f"whiteness_mle_segment{segment}.json", tests)
    for k, t in tests.items():
        print(
            f"{k:9s} mean {t['mean']:.4f} var {t['var']:.3f} KS p {t['ks_p']:.3f} A2 {t['ad_stat']:.3f} p {t['ad_p']:.3f}"
        )
    print("figures written to", FIG)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
