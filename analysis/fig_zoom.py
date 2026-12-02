"""The zoom scheme in action, as a figure (replacing the old Table ``tab:zoom``).

Re-runs the ±10 dex zoom scheme of ``run_mle.py`` on segment 0 with the same
seed, so that it reproduces the paper's maximum, and records every start:
the box it was drawn in, where it started, where the optimiser left it and
the log-likelihood there. The record is cached in
``output/zoom_history_segment0.npz`` (about five minutes on first run).

Draws ``fig_zoom.png`` (Fig. ``fig:zoom``), one column, two panels: the
log-likelihood of every end point relative to the polished maximum, round by
round; and the plane of the two least constrained knots, with the nested boxes
of the rounds and the end points closing in.

Usage: ``python fig_zoom.py [out_dir]`` (default ``../figures/paper``)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from common import FIG, OUT, SEED, setup  # noqa: E402
from lisa_noise.inference.mle import _jax_objective  # noqa: E402
from lisa_noise.modelled.prior import build_bounds  # noqa: E402
from run_mle import N_ROUNDS, N_STARTS, POLISH_TOL, TOL, TOP_K, ZOOM, lbfgsb  # noqa: E402

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else FIG
HISTORY = OUT / "zoom_history_segment0.npz"
WIDTH = 20.0  # the paper's prior, ±10 dex
LAB, TICK, LEG, TITLE = 14, 12, 11, 13
ROUND_COLORS = ["0.5", "C1", "C2"]  # one per round of the zoom
GOLD = dict(color="gold", mec="k", mew=1.0)  # the polished maximum
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 150})


def record(segment: int = 0) -> dict:
    """``run_mle.zoom_with_stats`` with every start kept."""
    S = setup(segment)
    objective = _jax_objective(S.logl)
    (lb, ub), _ = build_bounds(S.knots, WIDTH)
    rng = np.random.default_rng(SEED)
    centres = [(lb.copy(), ub.copy())]
    n_this_round = N_STARTS
    rows: list[tuple] = []  # (round, centre, converged, logL, x0..., x...)
    boxes: list[tuple] = []  # (round, centre, lb..., ub...)
    best = None
    t = time.perf_counter()
    for round_idx in range(N_ROUNDS):
        for c, (lb_c, ub_c) in enumerate(centres):
            boxes.append((round_idx, c, *lb_c, *ub_c))
        results = []
        starts_per_centre = max(1, n_this_round // len(centres))
        for c, (lb_c, ub_c) in enumerate(centres):
            for x0 in rng.uniform(lb_c, ub_c, size=(starts_per_centre, len(lb))):
                r = lbfgsb(objective, x0, lb_c, ub_c, TOL)
                results.append((r, c, x0))
                rows.append((round_idx, c, bool(r.success and r.nit > 1), float(-r.fun), *x0, *r.x))
                if best is None or -r.fun > best[0]:
                    best = (float(-r.fun), r.x.copy())
        conv = [(r, c, x0) for r, c, x0 in results if r.success and r.nit > 1]
        top = sorted(conv or results, key=lambda rc: -rc[0].fun, reverse=True)[:TOP_K]
        half_width = (ub - lb) * (ZOOM ** (round_idx + 1)) / 2
        centres = [(np.clip(r.x - half_width, lb, ub), np.clip(r.x + half_width, lb, ub)) for r, _, _ in top]
        print(f"round {round_idx}: {len(results)} starts, best {max(-r.fun for r, _, _ in results):.2f}, {time.perf_counter() - t:.0f} s", flush=True)
        n_this_round = max(TOP_K, n_this_round // 2)
    r = lbfgsb(objective, best[1], lb, ub, POLISH_TOL)
    out = dict(
        rows=np.array(rows, dtype=float),
        boxes=np.array(boxes, dtype=float),
        x_polish=r.x,
        logL_polish=float(-r.fun),
        x0=S.x0,
        names=np.array(S.names),
        knot_f=S.knot_f,
        lb=lb,
        ub=ub,
        ndim=S.ndim,
    )
    np.savez(HISTORY, **out)
    print(f"polished maximum {out['logL_polish']:.2f}; written {HISTORY} in {time.perf_counter() - t:.0f} s")
    return out


def load() -> dict:
    if not HISTORY.exists():
        return record()
    z = np.load(HISTORY)
    return {k: z[k] for k in z.files}


def unpack(h: dict):
    n = int(h["ndim"])
    rows, boxes = h["rows"], h["boxes"]
    rnd, cen, conv, logl = rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2] > 0, rows[:, 3]
    x0, x = rows[:, 4 : 4 + n], rows[:, 4 + n : 4 + 2 * n]
    b_rnd, b_cen = boxes[:, 0].astype(int), boxes[:, 1].astype(int)
    b_lb, b_ub = boxes[:, 2 : 2 + n], boxes[:, 2 + n : 2 + 2 * n]
    return rnd, cen, conv, logl, x0, x, b_rnd, b_cen, b_lb, b_ub


def top_k(rnd, conv, logl, r):
    """Indices of the TOP_K end points of round ``r`` that seed the next boxes."""
    idx = np.flatnonzero((rnd == r) & conv)
    if idx.size == 0:
        idx = np.flatnonzero(rnd == r)
    return idx[np.argsort(logl[idx])[::-1][:TOP_K]]


def draw_funnel(ax, h: dict, rng) -> None:
    """Log-likelihood of every end point relative to the polished maximum, which sits at zero."""
    rnd, cen, conv, logl, *_ = unpack(h)
    y = logl - h["logL_polish"]  # at most zero
    labels = []
    for r in range(N_ROUNDS):
        s = rnd == r
        jit = rng.uniform(-0.22, 0.22, s.sum())
        ax.plot(r + jit, y[s], "o", color=ROUND_COLORS[r], ms=4.5, alpha=0.85, mec="none")
        if r + 1 < N_ROUNDS:
            k = top_k(rnd, conv, logl, r)
            ax.plot(np.full(k.size, r), y[k], "*", color="C3", ms=13, mec="k", mew=0.6, zorder=4)
        half = (h["ub"][0] - h["lb"][0]) * ZOOM**r / 2
        n_in = int((y[s] > -10).sum())
        labels.append(f"round {r + 1}\n{s.sum()} starts\nboxes of $\\pm{half:g}$\n{100 * n_in / s.sum():.0f}% reach $\\lambda_{{\\rm MLE}}$")
    ax.axhline(-10, color="k", lw=0.8, ls=":")
    ax.plot([N_ROUNDS], [0], "D", ms=9, zorder=5, **GOLD)
    ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
    ax.set_ylim(-5e6, 1.2)
    ax.set_yticks([0] + [-(10.0**k) for k in range(0, 7)])
    ax.set_yticklabels(["$0$"] + [f"$-10^{{{k}}}$" for k in range(0, 7)])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(-0.5, N_ROUNDS + 0.5)
    ax.set_xticks(range(N_ROUNDS + 1))
    ax.set_xticklabels(labels + ["polish\n$\\lambda_{\\rm MLE}$"], fontsize=TICK - 1)
    for lab, c in zip(ax.get_xticklabels(), ROUND_COLORS + ["k"]):
        lab.set_color(c)
    ax.tick_params(axis="y", labelsize=TICK)
    ax.set_ylabel(r"$\ln\mathcal{L} - \ln\mathcal{L}_{\rm MLE}$ at the end point", fontsize=LAB)


def draw_nested(ax, h: dict, pair: tuple[str, str]) -> None:
    """All rounds in one plane: the boxes nest, the end points close in on the injected value."""
    rnd, cen, conv, logl, x0, x, b_rnd, b_cen, b_lb, b_ub = unpack(h)
    names = list(h["names"])
    i, j = names.index(pair[0]), names.index(pair[1])
    for r in range(N_ROUNDS):
        sb = b_rnd == r
        for lb_, ub_ in zip(b_lb[sb], b_ub[sb]):
            ax.add_patch(Rectangle((lb_[i], lb_[j]), ub_[i] - lb_[i], ub_[j] - lb_[j], fill=False,
                                   ec=ROUND_COLORS[r], lw=1.6 if r else 1.2, ls="-" if r else "--", zorder=2))
    dl = h["logL_polish"] - logl
    for r in range(N_ROUNDS):
        s = rnd == r
        good = s & (dl < 10)  # filled: within 10 of the maximum in log-likelihood; open: the rest
        ax.plot(x[good, i], x[good, j], "o", color=ROUND_COLORS[r], ms=5.5, mec="none", alpha=0.9, zorder=3)
        ax.plot(x[s & ~good, i], x[s & ~good, j], "o", mfc="none", mec=ROUND_COLORS[r], ms=5.5, mew=1.2, zorder=3)
        if r + 1 < N_ROUNDS:
            k = top_k(rnd, conv, logl, r)
            ax.plot(x[k, i], x[k, j], "*", color="C3", ms=13, mec="k", mew=0.6, zorder=4)
    ax.plot(h["x0"][i], h["x0"][j], "+", color="k", ms=16, mew=2.2, zorder=5, label="injected")
    ax.plot(h["x_polish"][i], h["x_polish"][j], "D", ms=9, zorder=6, label=r"polished maximum, $\lambda_{\rm MLE}$", **GOLD)
    pad = 0.04 * (h["ub"][i] - h["lb"][i])
    ax.set_xlim(h["lb"][i] - pad, h["ub"][i] + pad)
    ax.set_ylim(h["lb"][j] - pad, h["ub"][j] + pad)
    lab = lambda nm: nm.replace("tma_", r"$\lambda_{\rm tm," ).replace("oms_", r"$\lambda_{\rm oms,") + "}$"  # noqa: E731
    ax.set_xlabel(lab(pair[0]), fontsize=LAB)
    ax.set_ylabel(lab(pair[1]), fontsize=LAB)
    ax.tick_params(labelsize=TICK)
    ax.legend(fontsize=LEG, loc="lower right", framealpha=0.95)


def fig_zoom(h: dict, pair: tuple[str, str], name: str = "fig_zoom.png") -> None:
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 9.6), dpi=150, gridspec_kw=dict(height_ratios=[1, 1.1]))
    draw_funnel(ax, h, np.random.default_rng(0))
    draw_nested(bx, h, pair)
    fig.tight_layout()
    fig.savefig(OUT_DIR / name)
    plt.close(fig)
    print("written", OUT_DIR / name)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    h = load()
    rnd, cen, conv, logl, *_ = unpack(h)
    for r in range(N_ROUNDS):
        s = rnd == r
        print(f"round {r + 1}: {s.sum()} starts, {conv[s].sum()} converged, "
              f"{(logl[s] > h['logL_polish'] - 10).sum()} within 10 of the maximum")
    fig_zoom(h, ("tma_7", "tma_8"))  # the paper's figure


if __name__ == "__main__":
    main()
