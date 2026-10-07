"""The conditioning figure of Sec. III.B, the one main.tex includes.

Three rows, nothing re-run:

- top: the X row of ``fig_pipeline.py``'s frequency-domain figure, the
  periodogram of post-processed segment 0 against the SEGWO instrument
  covariance from 20 uHz to Nyquist (left) and the zooms at the three zeros
  (right), from the baseline (beta = 31) processed file;
- middle and bottom: the two rows of ``beta_experiment.py``'s figure, TDI T at
  the low-frequency edge and TDI X at the 60 mHz zero, each for the Kaiser
  parameter beta = 5 (left) and beta = 31 (right), periodogram against the data
  model and the instrument covariance at the injected spectra. Both processed
  files are read; the beta = 31 file is not regenerated here (that is
  ``beta_experiment.py``'s job, and it only does it when the file is missing).

Writes ``paper/figures/fig_conditioning.png``.

Usage: ``.venv/bin/python paper/fig_conditioning.py``
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import beta_experiment as be  # noqa: E402
import fig_pipeline as fp  # noqa: E402
from common import DATA_FILES, FIG  # noqa: E402

SEGMENT = 0  # beta_experiment.analyse() compares segment 0; so does the top row

# The top row at fig_pipeline's sizes; rows two and three at beta_experiment's
# (an rc context around their drawing), so every panel prints as it did.
plt.rcParams.update(fp.RC)


def fig_conditioning(fd: dict, res: list[dict]) -> None:
    """Top: ``fd`` from fig_pipeline. Middle, bottom: ``res`` from beta_experiment."""
    fig = plt.figure(figsize=(16, 11.2))
    outer = fig.add_gridspec(
        3, 1, hspace=0.48, left=0.06, right=0.98, top=0.95, bottom=0.06
    )

    # ── top: fig_freq's X row ────────────────────────────────────────────────
    gs_top = outer[0].subgridspec(1, 2, width_ratios=[2.6, 3.0], wspace=0.13)
    gs_zoom = gs_top[1].subgridspec(1, 3, wspace=0.08)
    ax_full = fig.add_subplot(gs_top[0])
    fp.draw_full_band(ax_full, 0, fd, flow_label=True)
    ax_full.set_title(f"post-processed segment {fd['segment']}")
    ax_full.set_ylabel(r"$S_X$ [Hz$^{-1}$]")  # the unit as the rows below write it
    ax_full.set_xlabel("f [Hz]")
    ax_full.legend(
        handles=fp.spectrum_handles(), loc="lower right", framealpha=0.95, handlelength=1.8
    )
    # y tick labels on the right of the last zoom, clear of the full-band panel
    fp.draw_zooms(
        fig,
        [gs_zoom[c] for c in range(3)],
        0,
        fd,
        titles=True,
        xlabels=True,
        ylabels="right",
    )

    # ── middle and bottom: fig_T_beta's two rows ─────────────────────────────
    with plt.rc_context(be.RC):
        rows = []
        for k, spec in enumerate(be.beta_rows(res)):
            gs = outer[k + 1].subgridspec(1, 2, wspace=0.08)
            axes = [fig.add_subplot(gs[c]) for c in range(2)]
            be.draw_beta_row(axes, res, spec)
            for ax in axes:  # ticks are made at draw time: pin their size now
                ax.tick_params(labelsize=be.RC["xtick.labelsize"])
            rows.append(axes)
        # the legend in the beta = 31 T panel, whose upper left is empty
        rows[0][1].legend(loc="upper left")

    fig.savefig(FIG / "fig_conditioning.png")
    plt.close(fig)
    print("written", FIG / "fig_conditioning.png")


def main() -> None:
    t = time.perf_counter()
    fd = fp.frequency_domain(SEGMENT)
    res = [
        be.analyse(DATA_FILES[5.0], "beta = 5"),
        be.analyse(DATA_FILES[31.0], "beta = 31"),
    ]
    print(f"data and models: {time.perf_counter() - t:.0f} s")
    fig_conditioning(fd, res)


if __name__ == "__main__":
    main()
