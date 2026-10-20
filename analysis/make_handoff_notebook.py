"""Writes the standalone hand-off notebook and README into output/handoff/.

The notebook reads only ``segment0.npz`` (from ``export_covariance.py``) and needs
only numpy and matplotlib. Written as JSON here because nbformat is not installed.
``python make_handoff_notebook.py --check`` also concatenates the code cells into a
script and runs it, saving the figures, as a test.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HANDOFF = Path(__file__).resolve().parent / "output" / "handoff"

cells: list[dict] = []


def md(text: str) -> None:
    cells.append(dict(cell_type="markdown", metadata={}, source=text))


def code(text: str) -> None:
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text))


md(r"""# The LISA noise covariance of segment 0: build it, plot it, whiten with it

From the noise pipeline paper (Burke, Bayley, Hoy, Nuttall). One data file, `segment0.npz`, holds the posterior-median noise model of the first seven-day segment and the conditioned data of that segment. This notebook needs only **numpy** and **matplotlib**.

1. Build the $3\times3$ covariance $\Sigma(f)$ of the Michelson channels $\{X, Y, Z\}$, cross-spectra included, on 60 420 bins from $10^{-4}$ to $10^{-1}$ Hz.
2. Plot it against the periodogram of the data.
3. Whiten the data with it and check the residual against the $\Gamma(3,1)$ law.

**Convention.** Channels in the order X, Y, Z. One-sided, units (fractional frequency)$^2$/Hz. $\mathbb{E}[\tilde d_j \tilde d_j^\dagger] = (N/2\Delta t)\,\Sigma(f_j)$ for the unnormalised DFT $\tilde d_j = \sum_n d_n e^{-2\pi i jn/N}$ of the conditioned, tapered samples, $\Delta t = 5$ s, $N = 120\,960$. Equivalently the periodogram $(2\Delta t/N)|\tilde d_j|^2$ has expectation $\mathrm{diag}\,\Sigma(f_j)$.

Two covariances are in the file. The **data model** has the conditioning folded in (band-pass filter, decimation with its aliased power, Tukey taper). It is what a direct fit to this data should recover. The **instrument covariance** has none of it. To test a covariance of your own, put it in place of `Sigma` in step 3 on the same frequency grid.""")

code(r"""import numpy as np
import matplotlib.pyplot as plt

z = np.load("segment0.npz")
freq, d, N, dt = z["freq"], z["d_fft"], int(z["N"]), float(z["dt"])
print(f"{freq.size} bins from {freq[0]:.2e} to {freq[-1]:.2e} Hz, spacing {freq[1] - freq[0]:.3e} Hz")
print(f"data {d.shape} {d.dtype}, N = {N}, dt = {dt} s")
print("contents:", sorted(z.files))""")

md(r"""## 1. Build the covariance

The file stores the six unique entries per bin. Assemble the Hermitian $3\times3$ matrix at every bin.""")

code(r"""def build(z, which):
    """ + '"""' + r"""(N_f, 3, 3) complex Hermitian covariance from the six stored entries; which = 'data' or 'inst'.""" + '"""' + r"""
    C = np.zeros((z["freq"].size, 3, 3), dtype=complex)
    for c, lab in enumerate("XYZ"):
        C[:, c, c] = z[f"{which}_{lab}{lab}"]
    for i, j, lab in ((0, 1, "XY"), (1, 2, "YZ"), (2, 0, "ZX")):
        C[:, i, j] = z[f"{which}_{lab}"]
        C[:, j, i] = np.conj(z[f"{which}_{lab}"])
    return C

Sigma = build(z, "data")       # the data model, conditioning folded in
Sigma_inst = build(z, "inst")  # the instrument covariance alone
print(Sigma.shape, "Hermitian:", np.allclose(Sigma, np.conj(np.swapaxes(Sigma, 1, 2))),
      " positive definite:", bool(np.all(np.linalg.eigvalsh(Sigma) > 0)))""")

md(r"""The knots behind it, in $\log_{10}$ of the spectrum in requirement units ($S_{\rm tm}$ in m$^2$ s$^{-4}$ Hz$^{-1}$, $S_{\rm oms}$ in m$^2$ Hz$^{-1}$):""")

code(r"""for n, f, inj, m, lo, hi in zip(z["knot_names"], z["knot_freq"], z["knot_injected"],
                                z["knot_median"], z["knot_p16"], z["knot_p84"]):
    print(f"{n:6s} {f * 1e3:8.3f} mHz   injected {inj:8.3f}   posterior median {m:8.3f}  [{lo:.3f}, {hi:.3f}]")

n_tm = sum(str(n).startswith("tma") for n in z["knot_names"])
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, key, sl, unit in ((axes[0], "S_tm", slice(0, n_tm), "$S_{\\rm tm}$ [m$^2$ s$^{-4}$ Hz$^{-1}$]"),
                          (axes[1], "S_oms", slice(n_tm, None), "$S_{\\rm oms}$ [m$^2$ Hz$^{-1}$]")):
    ax.loglog(freq, z[key], color="C4", lw=2, label="posterior median")
    m, lo, hi = z["knot_median"][sl], z["knot_p16"][sl], z["knot_p84"][sl]
    ax.errorbar(z["knot_freq"][sl], 10**m, yerr=[10**m - 10**lo, 10**hi - 10**m],
                fmt="o", color="C4", ms=5, capsize=3, label="knots, 16th to 84th percentile")
    ax.plot(z["knot_freq"][sl], 10**z["knot_injected"][sl], "k+", ms=12, mew=2, label="injected")
    ax.set_xlabel("f [Hz]"); ax.set_ylabel(unit); ax.grid(alpha=0.3)
axes[0].legend(); fig.tight_layout()""")

md(r"""## 2. Plot against the data

The periodogram $(2\Delta t/N)|\tilde d_j|^2$ against the diagonal of $\Sigma$, then the cross-periodograms $(2\Delta t/N)\,\tilde d_a \tilde d_b^*$, averaged over 41 bins to be visible, against the off-diagonals.""")

code(r"""P = (2 * dt / N) * np.abs(d) ** 2
fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
for c, (ax, lab) in enumerate(zip(axes, "XYZ")):
    ax.loglog(freq, P[:, c], color="0.65", lw=0.5, label="periodogram")
    ax.loglog(freq, np.real(Sigma_inst[:, c, c]), color="C0", lw=1.5, ls="--", label="instrument covariance")
    ax.loglog(freq, np.real(Sigma[:, c, c]), color="C3", lw=1.5, label="data model")
    ax.set_ylabel(f"$S_{{{lab}}}$ [Hz$^{{-1}}$]"); ax.set_ylim(1e-47, 1e-36); ax.grid(alpha=0.3)
axes[0].legend(loc="upper left"); axes[-1].set_xlabel("f [Hz]"); fig.tight_layout()""")

code(r"""def running_mean(x, n=41):
    # mean over the n bins around each bin; the ends average over the bins that exist
    return np.convolve(x, np.ones(n), mode="same") / np.convolve(np.ones(x.size), np.ones(n), mode="same")

fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
for row, (i, j, lab) in enumerate(((0, 1, "XY"), (1, 2, "YZ"), (2, 0, "ZX"))):
    X = (2 * dt / N) * d[:, i] * np.conj(d[:, j])
    for col, (part, name) in enumerate(((np.real, "Re"), (np.imag, "Im"))):
        ax = axes[row, col]
        ax.plot(freq, running_mean(part(X)), color="0.5", lw=0.7, label="cross-periodogram, 41-bin mean")
        ax.plot(freq, part(Sigma_inst[:, i, j]), color="C0", lw=1.3, ls="--", label="instrument covariance")
        ax.plot(freq, part(Sigma[:, i, j]), color="C3", lw=1.3, label="data model")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-46); ax.grid(alpha=0.3)
        ax.set_ylabel(f"{name} $\\Sigma_{{{lab}}}$ [Hz$^{{-1}}$]")
axes[0, 0].legend(loc="upper left", fontsize=9)
for ax in axes[-1]:
    ax.set_xlabel("f [Hz]")
fig.tight_layout()""")

md(r"""## 3. Whiten the data and check the residual

With $\Sigma_j = L_j L_j^\dagger$ per bin, $\tilde z_j = \sqrt{2\Delta t/N}\, L_j^{-1}\tilde d_j \sim \mathcal{CN}(0, \mathbb{1}_3)$ and $q_j = \tilde z_j^\dagger \tilde z_j = \sum_{k=1}^3 |\tilde z_{j,k}|^2 \sim \Gamma(3,1)$, density $\tfrac12 q^2 e^{-q}$, mean 3. The band mean of $q_j$ has standard error $\sqrt{3/N_f} = 0.007$. A wrong covariance moves the mean and fattens the tail.""")

code(r"""def whiten(Sigma, d, N, dt):
    L = np.linalg.cholesky(Sigma)                                   # (N_f, 3, 3), lower triangular per bin
    zw = np.sqrt(2 * dt / N) * np.linalg.solve(L, d[:, :, None])[:, :, 0]
    return zw, np.sum(np.abs(zw) ** 2, axis=1)

zw, q = whiten(Sigma, d, N, dt)
_, q_inst = whiten(Sigma_inst, d, N, dt)
print(f"data model:            mean q = {q.mean():.4f}   (expect 3 +- {np.sqrt(3 / q.size):.3f})")
print(f"instrument covariance: mean q = {q_inst.mean():.1f}")
edges = [1e-4, 1e-3, 1e-2, 3e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2, 1e-1]
for a, b in zip(edges[:-1], edges[1:]):
    s = (freq >= a) & (freq < b)
    print(f"   {a:.0e} to {b:.0e} Hz: {q[s].mean():.3f} +- {np.sqrt(3 / s.sum()):.3f}")""")

code(r"""grid = np.linspace(0, 20, 400)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
ax.hist(q, bins=120, range=(0, 20), density=True, color="0.6", label=f"whitened residual $q_j$, {q.size:,} bins")
ax.plot(grid, 0.5 * grid**2 * np.exp(-grid), color="C3", lw=2.5, label=r"$\Gamma(3,1)$: $\frac{1}{2} q^2 e^{-q}$")
ax.set_yscale("log"); ax.set_ylim(1e-6, 1); ax.set_xlim(0, 20)
ax.set_xlabel("$q_j$"); ax.set_ylabel("$p(q_j)$"); ax.grid(alpha=0.3); ax.legend(fontsize=9)
ax = axes[1]
ax.plot(freq, running_mean(q), color="C3", lw=0.8, label="41-bin running mean of $q_j$")
ax.axhspan(3 - 2 * np.sqrt(3 / 41), 3 + 2 * np.sqrt(3 / 41), color="k", alpha=0.12, lw=0, label="3 $\\pm$ 2 standard errors")
ax.axhline(3, color="k", lw=0.8)
ax.set_xscale("log"); ax.set_ylim(1.5, 4.5); ax.set_xlabel("f [Hz]"); ax.set_ylabel("$q_j$"); ax.grid(alpha=0.3); ax.legend(fontsize=9)
fig.tight_layout()""")

md(r"""## Using your own covariance

Put your $\Sigma(f)$ on the grid `freq` as an array of shape `(60420, 3, 3)`, Hermitian per bin, in the convention above, and call `whiten(your_Sigma, d, N, dt)`. A consistent covariance gives a band mean of $3 \pm 0.007$, 3 in every sub-band, and a histogram on the $\Gamma(3,1)$ law out to the last populated bin.""")

README = """# LISA noise covariance hand-off, segment 0

Two files. `segment0.npz` holds the posterior-median noise model and the conditioned
data of the first seven-day segment. `noise_covariance_handoff.ipynb` needs only numpy
and matplotlib: run it in this folder and it builds the 3 x 3 covariance of X, Y, Z at
every frequency bin, plots it against the periodogram, and whitens the data with it.
The convention and the contents of the file are described at the top of the notebook.

Produced by `analysis/export_covariance.py` and `analysis/make_handoff_notebook.py` of
the noise pipeline paper repository.
"""


def main() -> None:
    HANDOFF.mkdir(parents=True, exist_ok=True)
    nb = dict(cells=cells, nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                            language_info=dict(name="python")))
    (HANDOFF / "noise_covariance_handoff.ipynb").write_text(json.dumps(nb, indent=1))
    (HANDOFF / "README.md").write_text(README)
    print("written", HANDOFF / "noise_covariance_handoff.ipynb")
    if "--check" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--check") + 1]).resolve()
        script = "import matplotlib\nmatplotlib.use('Agg')\n"
        script += "\n\n".join(c["source"] for c in cells if c["cell_type"] == "code")
        script += f"\n\nfor i in plt.get_fignums():\n    plt.figure(i).savefig(r'{out}' + f'/check_{{i}}.png', dpi=90)\n"
        (out / "nb_check.py").write_text(script)
        subprocess.run([sys.executable, str(out / "nb_check.py")], cwd=HANDOFF, check=True)


if __name__ == "__main__":
    main()
