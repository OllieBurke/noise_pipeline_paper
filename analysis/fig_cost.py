"""The cost of the pipeline as a figure (Fig. ``fig:cost``).

Reads the timings of ``timings.py``, the fits of ``run_mle.py`` and the chain of
``run_mcmc.py`` on segment 0 and draws them as horizontal bars on a log axis:
per likelihood call (instrument covariance only, full data model, the same on
the numpy backend, the Fisher matrix from 34 gradients) and per segment (JIT
compilation, single start, zoom scheme over the +-10 box, MCMC).

Writes ``figures/paper/fig_cost.png``. Usage: ``.venv/bin/python fig_cost.py``
"""

from __future__ import annotations

import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from common import FIG, OUT

matplotlib.use("Agg")


def label(v: float) -> str:
    if v < 0.1:
        return f"{v * 1e3:.1f} ms"
    if v < 60:
        return f"{v:.1f} s"
    return f"{v / 60:.0f} min"


def main() -> None:
    t = json.load(open(OUT / "timings_segment0.json"))
    m = json.load(open(OUT / "mle_segment0.json"))
    c = json.load(open(OUT / "mcmc_segment0.json"))
    per_call = [
        ("instrument covariance only", t["ms_instrument"] * 1e-3),
        ("full data model", t["ms_full"] * 1e-3),
        ("full data model, numpy backend", t["ms_numpy"] * 1e-3),
        ("Fisher matrix from 34 gradients", t["s_hessian"]),
    ]
    per_seg = [
        ("JIT compilation", t["setup_seconds"]),
        ("single start from the seed", m["single"]["time"]),
        ("zoom scheme, $\\pm 10$ in $\\log_{10}$", m["zoom_20"]["time"]),
        ("MCMC, 80 000 samples", c["time_seconds"]),
    ]
    rows = per_call + per_seg
    vals = np.array([v for _, v in rows])
    colors = ["C0"] * len(per_call) + ["C3"] * len(per_seg)
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=150)
    ax.barh(y, vals, color=colors, height=0.65)
    for yi, v in zip(y, vals):
        ax.text(v * 1.3, yi, label(v), va="center", fontsize=11)
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 2e4)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in rows], fontsize=12)
    ax.set_xlabel("wall time [s]", fontsize=14)
    ax.tick_params(axis="x", labelsize=12)
    sep = len(per_seg) - 0.5
    ax.axhline(sep, color="k", lw=0.8)
    ax.text(1.2e4, y.max(), "per likelihood call", fontsize=11, color="C0", ha="right", va="center")
    ax.text(1.2e4, sep - 1.55, "per segment", fontsize=11, color="C3", ha="right", va="center")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_cost.png")
    print("written", FIG / "fig_cost.png")


if __name__ == "__main__":
    main()
