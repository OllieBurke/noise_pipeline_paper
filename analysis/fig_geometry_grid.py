"""Figure and table from ``geometry_grid.py``: the epochs a segment of length T needs.

Heat map of the predicted mean whitened residual over the bottom seven bins of
the first zero, minus 3, over segment length T and the number of geometry
epochs n_e (the two frozen geometries as extra rows), each cell annotated.
The expected log-likelihood loss is printed as a table. Also prints a LaTeX
table of the same numbers.

Writes ``figures/paper/fig_geometry_grid.png``. Usage: ``.venv/bin/python fig_geometry_grid.py``
"""

from __future__ import annotations

import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from common import FIG, OUT

matplotlib.use("Agg")

ROWS = ["t_0", "t_mid", "2", "4", "8", "16", "32"]
ROW_LABELS = ["frozen, $t_0$", "frozen, $t_{\\rm mid}$", "2", "4", "8", "16", "32"]


def main() -> None:
    g = json.load(open(OUT / "geometry_grid.json"))
    T = np.array([g[k]["T_days"] for k in g])
    order = np.argsort(T); keys = [list(g)[i] for i in order]; T = T[order]
    loss = np.array([[g[k]["rows"][r]["kl_total"] for k in keys] for r in ROWS])
    qb = np.array([[g[k]["rows"][r]["q_bottom"] for k in keys] for r in ROWS])
    drift = np.array([g[k]["drift_bins"] for k in keys])

    # cell edges: log in T, unit steps in the row index (frozen rows at 0, 1; n_e = 2^(i-1) at row i+1)
    lt = np.log2(T)
    xe = np.concatenate([[lt[0] - 0.5 * (lt[1] - lt[0])], 0.5 * (lt[1:] + lt[:-1]), [lt[-1] + 0.5 * (lt[-1] - lt[-2])]])
    ye = np.arange(len(ROWS) + 1) - 0.5

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, ax = plt.subplots(figsize=(5.4, 4.3), dpi=200)
    dev = qb - 3.0
    floor = 1e-3
    im = ax.pcolormesh(xe, ye, np.maximum(dev, floor), norm=LogNorm(vmin=floor, vmax=1e3), cmap="viridis_r", edgecolors="w", linewidth=0.6)
    for i in range(len(ROWS)):
        for j in range(len(T)):
            v = dev[i, j]
            txt = (f"{v:.0f}" if v >= 100 else f"{v:.2g}") if v >= 0.01 else (f"{v:.1g}" if v >= 1e-3 else "<10$^{-3}$")
            ax.text(lt[j], i, txt, ha="center", va="center", fontsize=8,
                    color="white" if v > 0.3 else "black")
    ax.axhline(1.5, color="k", lw=0.8)
    ax.set_xticks(lt); ax.set_xticklabels([f"{t:g}" for t in T])
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels(ROW_LABELS)
    ax.set_xlabel("segment length $T$ [days]")
    ax.set_ylabel("geometry epochs $n_e$")
    ax2 = ax.secondary_xaxis("top")
    ax2.set_xticks(lt); ax2.set_xticklabels([f"{d:.0f}" if d >= 10 else f"{d:.2g}" for d in drift]); ax2.set_xlabel("drift of the first zero [bins]")
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(r"$\bar{q} - 3$ at the bottom of the 30 mHz zero")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_geometry_grid.png")
    print("written", FIG / "fig_geometry_grid.png")

    # LaTeX table: rows T, columns geometry; entries expected loss [nats]
    def fmt(v):
        if v < 1e-3:
            return "$<10^{-3}$"
        if v < 1:
            return f"{v:.3f}" if v < 0.1 else f"{v:.2f}"
        return f"{v:.1f}" if v < 100 else f"{v:.0f}"
    print("\nT [days] & bins & drift [bins] & " + " & ".join(ROW_LABELS) + " \\\\")
    for j, k in enumerate(keys):
        print(f"{T[j]:g} & {g[k]['n_bins']} & {drift[j]:.1f} & " + " & ".join(fmt(loss[i, j]) for i in range(len(ROWS))) + " \\\\")
    print("\npredicted q at the bottom of the first zero:")
    for j, k in enumerate(keys):
        print(f"{T[j]:g} & " + " & ".join(f"{qb[i, j]:.2f}" for i in range(len(ROWS))) + " \\\\")


if __name__ == "__main__":
    main()
