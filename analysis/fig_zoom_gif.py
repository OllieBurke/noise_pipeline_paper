"""An animated illustration of the zoom scheme, for talks.

A two-parameter toy log-likelihood with one global and two local maxima stands in
for the seventeen-knot problem. The animation shows the scheme of Sec. IV D:
starts drawn uniformly over the prior box, each optimised with L-BFGS-B, the best
three kept as centres of boxes of half the width, the starts halved in number and
shared among those boxes, three rounds, then the best point polished.

Writes ``figures/zoom_scheme.gif``.  Usage: ``.venv/bin/python fig_zoom_gif.py``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize
from matplotlib.patches import Rectangle

matplotlib.use("Agg")

OUT = Path(__file__).resolve().parent.parent / "figures" / "zoom_scheme.gif"
N_STARTS, TOP_K, N_ROUNDS, ZOOM = 100, 3, 3, 0.5
HALF = 10.0  # the prior box is [-10, 10]^2, like the +-10 dex box of the paper
FPS = 5


def log_like(p):
    x, y = p
    # a narrow global maximum that few random starts find, and two broad local
    # maxima that catch most of them: the case the zoom scheme is for
    return (
        10.0 * np.exp(-((x - 2) ** 2 + (y + 1) ** 2) / 1.0)
        + 7.0 * np.exp(-((x + 5) ** 2 + (y - 4) ** 2) / 14)
        + 6.0 * np.exp(-((x - 6) ** 2 + (y + 6) ** 2) / 12)
    )


def optimise(x0, lb, ub):
    """L-BFGS-B from x0 inside the box, returning the iterates."""
    path = [np.array(x0, float)]
    r = scipy.optimize.minimize(
        lambda p: -log_like(p), x0, method="L-BFGS-B",
        bounds=scipy.optimize.Bounds(lb, ub), callback=lambda p: path.append(np.array(p)),
    )
    path.append(np.array(r.x))
    return np.array(path), float(-r.fun)


def run_scheme(rng):
    """The zoom scheme of lisa_noise.inference.mle.find_mle_zoom, keeping the paths."""
    lb0, ub0 = np.array([-HALF, -HALF]), np.array([HALF, HALF])
    centres = [(lb0, ub0)]
    n_this = N_STARTS
    rounds = []
    best = None
    for r in range(N_ROUNDS):
        per_centre = max(1, n_this // len(centres))
        paths, values, starts = [], [], []
        for lb, ub in centres:
            for x0 in rng.uniform(lb, ub, size=(per_centre, 2)):
                path, v = optimise(x0, lb, ub)
                paths.append(path); values.append(v); starts.append(x0)
                if best is None or v > best[1]:
                    best = (path[-1], v)
        order = np.argsort(values)[::-1][:TOP_K]
        half = HALF * ZOOM ** (r + 1)
        new_centres = [
            (np.clip(paths[i][-1] - half, lb0, ub0), np.clip(paths[i][-1] + half, lb0, ub0)) for i in order
        ]
        rounds.append(dict(boxes=centres, paths=paths, values=np.array(values), top=order, new_boxes=new_centres))
        centres = new_centres
        n_this = max(TOP_K, n_this // 2)
    polish, _ = optimise(best[0], lb0, ub0)
    return rounds, polish


def main() -> None:
    rng = np.random.default_rng(6)
    rounds, polish = run_scheme(rng)

    # background: the log-likelihood surface
    g = np.linspace(-HALF, HALF, 300)
    X, Y = np.meshgrid(g, g)
    Z = log_like((X, Y))

    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=100)
    ax.contourf(X, Y, Z, levels=np.linspace(0, 10.5, 36), cmap="Greys", alpha=0.85)
    ax.contour(X, Y, Z, levels=np.linspace(0.5, 10, 12), colors="white", linewidths=0.4, alpha=0.6)
    ax.set_xlim(-HALF - 0.6, HALF + 0.6); ax.set_ylim(-HALF - 0.6, HALF + 0.6)
    ax.set_xlabel("knot value 1  [log$_{10}$ S]", fontsize=12)
    ax.set_ylabel("knot value 2  [log$_{10}$ S]", fontsize=12)
    ax.set_xticks([-10, -5, 0, 5, 10]); ax.set_yticks([-10, -5, 0, 5, 10])
    ax.set_aspect("equal")
    title = ax.set_title("", fontsize=13, loc="left")
    ax.add_patch(Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False, ls="--", lw=1.2, ec="k"))
    ax.text(-HALF + 0.3, HALF - 0.3, "prior box, $\\pm 10$", fontsize=10, va="top")

    colors = ["C3", "C1", "C2"]
    artists: list = []

    def clear():
        for a in artists:
            a.remove()
        artists.clear()

    # ── script of frames ────────────────────────────────────────────────────
    n_move = 10
    frames = []
    for r, rd in enumerate(rounds):
        n = len(rd["paths"])
        frames.append(("starts", r, 0))
        for t in np.linspace(0, 1, n_move)[1:]:
            frames.append(("move", r, t))
        frames.append(("done", r, 0))
        frames += [("keep", r, 0)] * 3
    frames += [("polish", 0, 0)] * 2
    frames += [("final", 0, 0)] * 6

    def draw(frame):
        kind, r, t = frame
        clear()
        rd = rounds[r]
        n = len(rd["paths"])
        # boxes of this round
        for (lb, ub), c in zip(rd["boxes"], colors if r > 0 else ["k"]):
            if r > 0:
                artists.append(ax.add_patch(Rectangle(lb, *(ub - lb), fill=False, lw=1.8, ec=c)))
        if kind == "starts":
            pts = np.array([p[0] for p in rd["paths"]])
            artists.append(ax.plot(pts[:, 0], pts[:, 1], "o", ms=4, color="C0", alpha=0.9)[0])
            title.set_text(f"round {r + 1}: {n} starts drawn over the " + ("prior box" if r == 0 else f"{len(rd['boxes'])} boxes"))
        elif kind == "move":
            pts = []
            for p in rd["paths"]:
                k = t * (len(p) - 1); i = int(np.floor(k)); f = k - i
                pts.append(p[i] * (1 - f) + p[min(i + 1, len(p) - 1)] * f)
            pts = np.array(pts)
            artists.append(ax.plot(pts[:, 0], pts[:, 1], "o", ms=4, color="C0", alpha=0.9)[0])
            title.set_text(f"round {r + 1}: each start optimised with L-BFGS-B")
        elif kind in ("done", "keep"):
            ends = np.array([p[-1] for p in rd["paths"]])
            artists.append(ax.plot(ends[:, 0], ends[:, 1], "x", ms=6, mew=1.4, color="C0", alpha=0.9)[0])
            if kind == "done":
                n_best = int((rd["values"] > rd["values"].max() - 1.0).sum())
                title.set_text(f"round {r + 1}: {n} maxima found, {n_best} at the global one")
            else:
                for i, c, (lb, ub) in zip(rd["top"], colors, rd["new_boxes"]):
                    e = rd["paths"][i][-1]
                    artists.append(ax.plot(e[0], e[1], "o", ms=9, mfc="none", mec=c, mew=2)[0])
                    artists.append(ax.add_patch(Rectangle(lb, *(ub - lb), fill=False, lw=1.8, ec=c, ls="-")))
                nxt = (max(TOP_K, n // 2) // TOP_K) * TOP_K
                title.set_text(f"keep the best {TOP_K}, halve the boxes: {nxt} starts next" if r < N_ROUNDS - 1 else f"keep the best {TOP_K}: polish the best point")
        elif kind in ("polish", "final"):
            e = polish[-1]
            artists.append(ax.plot(e[0], e[1], "*", ms=18, color="gold", mec="k", mew=1.2, zorder=5)[0])
            title.set_text("polished at tight tolerance: the maximum of the likelihood" if kind == "polish" else
                           f"maximum found: {sum(len(rd['paths']) for rd in rounds) + 1} optimisations in all")
        return artists + [title]

    from PIL import Image

    images, durations = [], []
    hold = {"starts": 1200, "move": 180, "done": 1500, "keep": 1000, "polish": 1500, "final": 700}
    last = None
    for fr in frames:
        if last is not None and fr[0] == last[0] and fr[0] in ("keep", "final", "polish"):
            durations[-1] += hold[fr[0]]  # repeated frames extend the pause
            continue
        draw(fr)
        fig.canvas.draw()
        images.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("P", palette=Image.ADAPTIVE, colors=128))
        durations.append(hold[fr[0]])
        last = fr
    OUT.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=False)
    print("wrote", OUT, "frames:", len(images), "length %.1f s" % (sum(durations) / 1000))


if __name__ == "__main__":
    main()
