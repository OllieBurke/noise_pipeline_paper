"""Figures that need only the MLE output of ``run_mle.py`` (no chain).

- ``paper/figures/fig_model_ingredients.png``  seed spectra, knots, ghosts, a prior draw
- ``paper/figures/fig_whiteness.png``          whitened residual: distribution, QQ, band means

``analyse.py`` regenerates the whiteness figure once the chain exists.

Usage: ``.venv/bin/python paper/fig_mle_only.py [segment]``
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import stats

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


def fig_ingredients(S) -> None:
    """Single-column, stacked: sized so that 15 pt here prints at about 8 pt."""
    fgrid = np.geomspace(S.freq[0] * 0.6, S.freq[-1] * 1.7, 600)
    rng = np.random.default_rng(SEED)
    from lisa_noise.spline import spline_basis

    fig, axes = plt.subplots(
        2, 1, figsize=(6.4, 7.8), sharex=True, gridspec_kw=dict(hspace=0.16)
    )
    for ax, (comp, unit, title) in zip(
        axes,
        (
            (
                "tma",
                r"$S_{\rm tm}$ [m$^2$ s$^{-4}$ Hz$^{-1}$]",
                "test-mass acceleration (TM)",
            ),
            ("oms", r"$S_{\rm oms}$ [m$^2$ Hz$^{-1}$]", "readout (OMS)"),
        ),
    ):
        kd = S.knots[comp]
        ghost = kd["ghost_mask"]
        seed = kd["log10_value"]
        draw = seed.copy()
        draw[~ghost] += rng.uniform(
            -2, 2, size=(~ghost).sum()
        )  # prior draw, narrowed to ±2 dex
        B = spline_basis(kd["freq"], fgrid)
        ax.loglog(fgrid, 10 ** (B @ seed), "k", lw=2.0, label="seed (injected)")
        ax.loglog(
            fgrid,
            10 ** (B @ draw),
            "C1",
            lw=1.5,
            ls="--",
            label=r"one prior draw ($\pm2$ in $\log_{10}$)",
        )
        ax.plot(
            kd["freq"][~ghost],
            10 ** seed[~ghost],
            "o",
            color="C0",
            ms=7,
            label="free knots",
        )
        ax.plot(
            kd["freq"][ghost],
            10 ** seed[ghost],
            "x",
            color="C3",
            ms=9,
            mew=2.0,
            label="ghost knots",
        )
        ax.axvspan(S.freq[0], S.freq[-1], color="0.93", zorder=0)
        if comp == "tma":
            f_turn = kd["freq"][~ghost][np.argmin(seed[~ghost])]
            ax.axvline(f_turn, color="0.5", ls=":", lw=1.0)
            ax.text(
                f_turn * 1.1,
                10 ** seed.min() * 3,
                r"$f_{\rm turn}$",
                fontsize=13,
                color="0.4",
            )
        ax.set_ylabel(unit, fontsize=15)
        ax.set_title(title, fontsize=16)
        ax.tick_params(labelsize=12)
    axes[-1].set_xlabel("f [Hz]", fontsize=15)
    axes[0].legend(
        fontsize=12, loc="upper center"
    )  # the entries are the same in both panels
    fig.savefig(FIG / "fig_model_ingredients.png")
    plt.close(fig)


def fig_whiteness(S, q_inj, q_zoom) -> None:
    """One panel, single-column: the distribution of the whitened residual at the
    zoom maximum against the Gamma(3, 1) law. Sized so 20 pt prints at ~10 pt."""
    del q_inj  # the band means at the injected spectra are in the tables
    fig, ax = plt.subplots(figsize=(7, 5.2))
    grid = np.linspace(0, 20, 400)
    n_bins = f"{q_zoom.size:,}".replace(",", " ")  # thin space as thousands separator
    ax.hist(
        q_zoom,
        bins=120,
        range=(0, 20),
        density=True,
        color="0.6",
        label=f"whitened residual $q_j$, {n_bins} bins",
    )
    ax.plot(
        grid,
        stats.gamma.pdf(grid, 3.0),
        "C3",
        lw=3.0,
        label=r"Gamma$(3, 1)$: $\frac{1}{2}\,q^{2}e^{-q}$",
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlim(0, 20)
    ax.set_xlabel(r"$q_j$", fontsize=20)
    ax.set_ylabel(r"$p(q_j)$", fontsize=20)
    ax.tick_params(labelsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=15, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_whiteness.png", dpi=200)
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
    fig_whiteness(S, q["injected"], q["zoom"])
    tests = {k: whiteness_tests(v, k) for k, v in q.items()}
    save_json(OUT / f"whiteness_mle_segment{segment}.json", tests)
    for k, t in tests.items():
        print(
            f"{k:9s} mean {t['mean']:.4f} var {t['var']:.3f} KS p {t['ks_p']:.3f} A2 {t['ad_stat']:.3f} p {t['ad_p']:.3f}"
        )
    print("figures written to", FIG)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
