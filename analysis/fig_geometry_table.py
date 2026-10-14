"""Table ``tab:geometry`` as a figure: the kernels frozen or averaged, on the data.

Reads ``output/geometry_table_segment0.json`` (written by ``geometry_table.py``)
and draws, against the number of epochs the kernels are averaged over (the
frozen midpoint geometry first): the whitened residual over the 41 bins about
each zero of the transfer and over the whole band, with the log-likelihood of
the injected spectra relative to n_e = 16 written over the 30 mHz points; and,
below, the set-up time of the model and the cost of a likelihood call.

Writes ``figures/paper/fig_geometry_table.png``. Usage: ``.venv/bin/python fig_geometry_table.py``
"""

from __future__ import annotations

import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from common import FIG, OUT

matplotlib.use("Agg")
LABELS = ["t_mid", "2", "4", "6", "8", "10", "16"]


def main() -> None:
    g = json.load(open(OUT / "geometry_table_segment0.json"))
    cfg = g["configs"]
    z = g["zeros_mHz"]

    def row(c, name):
        return next(v for n, v, _ in cfg[c]["rows"] if n == name)

    q = {k: [row(c, f"zero {z[i]:.0f} mHz, 20") for c in LABELS] for i, k in enumerate(("30", "60", "90"))}
    q_all = [row(c, "all") for c in LABELS]
    dlogl = [cfg[c]["dlogl"] for c in LABELS]
    setup = [cfg[c]["t_setup"] for c in LABELS]
    call = [cfg[c]["t_call_ms"] for c in LABELS]
    x = np.arange(len(LABELS))
    ticks = ["frozen\n$t_{\\rm mid}$"] + LABELS[1:]

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 6.8), dpi=150, sharex=True,
                                 gridspec_kw=dict(hspace=0.12, height_ratios=[1.3, 1]))
    se = np.sqrt(3.0 / 41)
    ax.axhspan(3 - 2 * se, 3 + 2 * se, color="k", alpha=0.10, lw=0)
    ax.axhline(3, color="k", lw=0.9)
    ax.plot(x, q["30"], "o-", color="C3", ms=7, lw=1.5, label="30 mHz zero")
    ax.plot(x, q["60"], "s-", color="C0", ms=6, lw=1.2, label="60 mHz zero")
    ax.plot(x, q["90"], "^-", color="C2", ms=6, lw=1.2, label="90 mHz zero")
    ax.plot(x, q_all, "d-", color="0.4", ms=6, lw=1.2, label="whole band")
    for xi, d, y in zip(x, dlogl, q["30"]):
        ax.annotate(f"{d:+.2f}" if abs(d) < 10 else f"{d:+.0f}", (xi, y), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=10, color="C3")
    ax.set_ylim(2.3, 4.5)
    ax.set_ylabel(r"$\bar{q}$ over $\pm 20$ bins", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
              handlelength=1.6, columnspacing=1.0)
    ax.text(0.02, 0.04, r"red numbers: $\Delta\ln\mathcal{L}$ of the injected spectra against $n_e = 16$",
            transform=ax.transAxes, fontsize=9.5, color="C3", va="bottom")

    bx.bar(x, setup, color="0.6", width=0.6, label="set-up [s]")
    bx.set_ylabel("set-up [s]", fontsize=14)
    bx.tick_params(labelsize=12)
    bx.set_ylim(0, 80)
    cx = bx.twinx()
    cx.plot(x, call, "o", color="C1", ms=6, label="likelihood call [ms]")
    cx.set_ylim(0, 5)
    cx.set_ylabel("likelihood call [ms]", fontsize=14, color="C1")
    cx.tick_params(labelsize=12, colors="C1")
    bx.set_xticks(x)
    bx.set_xticklabels(ticks, fontsize=12)
    bx.set_xlabel("epochs $n_e$ averaged over", fontsize=14)
    h1, l1 = bx.get_legend_handles_labels()
    h2, l2 = cx.get_legend_handles_labels()
    bx.legend(h1 + h2, l1 + l2, fontsize=11, loc="upper left")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_geometry_table.png", bbox_inches="tight")
    print("written", FIG / "fig_geometry_table.png")


if __name__ == "__main__":
    main()
