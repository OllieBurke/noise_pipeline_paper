"""The fits across the month: the whitened residual of each segment's fit.

Reads ``output/mle_segment{0..3}.npz`` and writes ``figures/paper/fig_sweep.png``
and ``output/sweep.json``.

The figure: the histogram of the whitened residual q_j at the zoom maximum of
each of the four segments, over the 60 420 bins of its band, against the
Gamma(3, 1) law with the +-2 sigma Poisson scatter of such a histogram as a band.
The pull statistics of the histogram bins go to the JSON.

The JSON: the numbers quoted in Sec. V D, the departures of the single start
and the zoom maximum from the injected knots, the drift of the first zero of X
across the month against c/(4 L̄) from the stored light travel times, and the
wall times per segment.

Usage: ``.venv/bin/python fig_sweep.py``
"""

from __future__ import annotations

import json

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FIG, OUT, save_json, setup  # noqa: E402

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 150})

SEGMENTS = (0, 1, 2, 3)
COLORS = ("C0", "C1", "C2", "C4")
LAB, TICK, LEG, TITLE = 14, 12, 11, 13


def fig_residuals(q: dict[int, np.ndarray]) -> None:
    """The four histograms of q_j inside the band about the Gamma(3, 1) law."""
    n = q[SEGMENTS[0]].size
    edges = np.linspace(0, 20, 101)
    dq = edges[1] - edges[0]
    mid = 0.5 * (edges[1:] + edges[:-1])
    mu = n * np.diff(stats.gamma.cdf(edges, 3.0))  # expected count per histogram bin
    dens, sig = mu / (n * dq), np.sqrt(mu) / (n * dq)  # the law and its Poisson scatter, as densities
    counts = {s: np.histogram(q[s], bins=edges)[0] for s in SEGMENTS}
    grid = np.linspace(0, 20, 400)
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    ax.fill_between(mid, np.clip(dens - 2 * sig, 1e-9, None), dens + 2 * sig, color="C3", alpha=0.25, lw=0,
                    label=r"$\Gamma(3,1)$, $\pm 2\sigma$")
    ax.plot(grid, stats.gamma.pdf(grid, 3.0), color="C3", lw=1.8)
    for s, c in zip(SEGMENTS, COLORS):
        ax.step(edges, np.r_[counts[s], counts[s][-1]] / (n * dq), where="post", color=c, lw=1.1, label=f"segment {s}")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlim(0, 20)
    ax.set_ylabel(r"$p(q_j)$", fontsize=LAB)
    ax.tick_params(labelsize=TICK)
    ax.set_title("whitened residual at the zoom MLE, four segments", fontsize=TITLE)
    ax.legend(fontsize=LEG, loc="upper right")
    ax.set_xlabel(r"$q_j$", fontsize=LAB)
    fig.tight_layout()
    fig.savefig(FIG / "fig_sweep.png")
    plt.close(fig)
    print("written", FIG / "fig_sweep.png")
    ok = mu >= 5  # the pull statistics, where the Poisson scatter is meaningful
    return {s: dict(mean=float(q[s].mean()),
                    pull_rms=float(((counts[s][ok] - mu[ok]) / np.sqrt(mu[ok])).std()),
                    pull_max=float(np.abs((counts[s][ok] - mu[ok]) / np.sqrt(mu[ok])).max()))
            for s in SEGMENTS}


def main() -> None:
    runs, setups = {}, {}
    for s in SEGMENTS:
        runs[s] = dict(
            npz=np.load(OUT / f"mle_segment{s}.npz"),
            js=json.loads((OUT / f"mle_segment{s}.json").read_text()),
        )
        setups[s] = setup(s)  # needed for the LTTs and the instrument covariance
    S0 = setups[0]
    x0 = runs[0]["npz"]["x0"]
    t0s = np.array([setups[s].t0 for s in SEGMENTS])
    days = (t0s - t0s[0]) / 86400.0

    # the first zero of X against c/(4 L̄), for the text
    f_zero, f_pred = [], []
    for s in SEGMENTS:
        S = setups[s]
        C = np.asarray(S.model.unwindowed(S.freq, runs[s]["npz"]["x_zoom20"]))
        j = S.null_centres(C)[0]
        f_zero.append(S.freq[j])
        ltts = np.atleast_2d(S.model.ltts)
        # arms adjacent to spacecraft 1 in segwo order [12, 23, 31, 13, 32, 21]
        L_bar = np.mean(ltts[:, [0, 3, 5, 2]])  # d12, d13, d21, d31 in seconds
        f_pred.append(1.0 / (4.0 * L_bar))
    f_zero, f_pred = np.array(f_zero), np.array(f_pred)
    df = 1.0 / (S0.N * S0.dt)
    t_single = [runs[s]["js"]["single"]["time"] for s in SEGMENTS]
    t_zoom = [runs[s]["js"]["zoom_20"]["time"] for s in SEGMENTS]
    t_setup = [runs[s]["js"]["setup_seconds"] for s in SEGMENTS]

    # the whitened residual at each segment's zoom maximum
    q = {s: setups[s].whitened(np.asarray(setups[s].model(setups[s].freq, runs[s]["npz"]["x_zoom20"]))) for s in SEGMENTS}
    residuals = fig_residuals(q)

    summary = dict(
        segments=list(SEGMENTS),
        t0=t0s.tolist(),
        days=days.tolist(),
        f_zero_mHz=(f_zero * 1e3).tolist(),
        f_pred_mHz=(f_pred * 1e3).tolist(),
        zero_drift_bins=float((f_zero[-1] - f_zero[0]) / df),
        setup_s=t_setup,
        single_s=t_single,
        zoom_s=t_zoom,
        single_nit=[runs[s]["js"]["single"]["nit"] for s in SEGMENTS],
        single_dlogL=[
            runs[s]["js"]["single"]["logL"] - runs[s]["js"]["logL_injected"]
            for s in SEGMENTS
        ],
        zoom_dlogL=[
            runs[s]["js"]["zoom_20"]["logL"] - runs[s]["js"]["logL_injected"]
            for s in SEGMENTS
        ],
        max_abs_single_minus_inj=[
            float(np.abs(runs[s]["npz"]["x_single"] - x0).max()) for s in SEGMENTS
        ],
        constrained_max_abs_zoom_minus_inj=[
            float(
                np.abs(
                    (runs[s]["npz"]["x_zoom20"] - x0)[[3, 4, 5, 13, 14, 15, 16]]
                ).max()
            )
            for s in SEGMENTS
        ],
        # every knot but the two test-mass knots above 10 mHz, which are
        # bounded from above only (their index: 7, 8)
        max_abs_zoom_minus_inj_below_10mHz=[
            float(np.abs(np.delete(runs[s]["npz"]["x_zoom20"] - x0, [7, 8])).max())
            for s in SEGMENTS
        ],
        max_abs_zoom_minus_inj=[
            float(np.abs(runs[s]["npz"]["x_zoom20"] - x0).max()) for s in SEGMENTS
        ],
        # departures in units of the Laplace width at the zoom maximum
        max_zoom_pull=[
            float(
                np.abs(
                    (runs[s]["npz"]["x_zoom20"] - x0) / runs[s]["npz"]["sigma_laplace"]
                ).max()
            )
            for s in SEGMENTS
        ],
        laplace_positive_definite=[
            bool(runs[s]["js"]["laplace"]["positive_definite"]) for s in SEGMENTS
        ],
        whitened_residual=residuals,
    )
    save_json(OUT / "sweep.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
