"""Table ``tab:seed_mc`` as a figure: the single start from random seeds.

Reads ``output/seed_mc_segment0.json`` (written by ``run_seed_mc.py``) and draws,
against the half width of the box about the seed from which the twenty starts
were drawn, the fraction of starts that reach the maximum (bars, with the count
over each) and the median wall time of one start (line, right axis).

Writes ``figures/paper/fig_seed_mc.png``. Usage: ``.venv/bin/python fig_seed_mc.py``
"""

from __future__ import annotations

import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from common import FIG, OUT

matplotlib.use("Agg")


def main() -> None:
    rows = json.load(open(OUT / "seed_mc_segment0.json"))["rows"]
    hw = np.array([r["half_width"] for r in rows])
    n = np.array([r["n"] for r in rows])
    ok = np.array([r["n_success"] for r in rows])
    t_med = np.array([r["time_median"] for r in rows])
    x = np.arange(len(hw))

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.bar(x, ok / n, color="C0", width=0.6, label="starts that reach the maximum")
    for xi, k, m in zip(x, ok, n):
        ax.text(xi, k / m + 0.02, f"{k}/{m}", ha="center", fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("fraction arrived", fontsize=14, color="C0")
    ax.tick_params(axis="y", labelsize=12, colors="C0")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\pm{h:g}$" for h in hw], fontsize=12)
    ax.set_xlabel("half width of the start box about the seed [$\\log_{10}$]", fontsize=14)
    bx = ax.twinx()
    bx.plot(x, t_med, "o-", color="C3", ms=7, lw=1.5, label="median wall time of a start")
    bx.set_ylim(0, 2.2)
    bx.set_ylabel("wall time [s]", fontsize=14, color="C3")
    bx.tick_params(axis="y", labelsize=12, colors="C3")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = bx.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_seed_mc.png")
    print("written", FIG / "fig_seed_mc.png")


if __name__ == "__main__":
    main()
