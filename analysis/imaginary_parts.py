"""What dropping the imaginary parts of the cross-spectra would do to the noise inference.

For the paper's segment-0 geometry and for the most asymmetric constellation in two
years of ESA orbits, writes ``output/imaginary_parts.json`` with, for a model that
keeps only the real parts of the instrument covariance:

- the size of the imaginary parts, |Im C_XY| / sqrt(C_XX C_YY);
- the expected log-likelihood it loses (the Kullback-Leibler divergence summed over
  the band);
- its pseudo-true knot values, i.e. the maximum of the expected log-likelihood, which
  coincide with the truth exactly: tr(S A) = 0 for S symmetric and A antisymmetric, so
  the expected log-likelihood of a real model depends on the true covariance only
  through its real part;
- Xi, the width it quotes over the width of the full model (information lost), and
  Upsilon, the scatter of its maximum over the width it quotes (Godambe-White),
  both exact: H_ab = sum_j tr(C^-1 dC_a C^-1 dC_b) and J_ab = sum_j tr(G_a C_t G_b C_t)
  with G_a = C^-1 dC_a C^-1.

The two-year light travel times are read from the Mojito L1 file named below.

Usage: ``python imaginary_parts.py``
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize

from common import DATA_DIR, OUT, save_json, setup
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel

jax.config.update("jax_enable_x64", True)

# A two-year L1 file, used only to find the most asymmetric constellation; the
# script skips that part when the file is absent. Override with LISA_NOISE_L1_FILE.
L1_FILE = Path(os.environ.get(
    "LISA_NOISE_L1_FILE",
    DATA_DIR.parent / "mojito_data" / "noise_data" / "NOISE_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5",
)).expanduser()
ORDER = ["12", "23", "31", "13", "32", "21"]


def most_asymmetric_epoch(path, every_seconds=6 * 3600, fs=4.0):
    """Light travel times, in segwo order, at the epoch of largest arm spread."""
    step = int(every_seconds * fs)
    with h5py.File(path, "r") as f:
        L = np.stack([f[f"ltts/ltt_{k}"][::step] for k in ORDER], 1)
    spread = (L.max(1) - L.min(1)) / L.mean(1)
    j = int(np.argmax(spread))
    return L[j], float(spread[j]), j * step / fs / 86400.0, spread


def model_at(S, ltts6):
    """Instrument covariance model at one set of light travel times (segwo order)."""
    return TDI2NoiseModel(S.freq, np.asarray(ltts6, dtype=float)[None, :], S.knots, jnp)


def information(dC, Cinv, Ct):
    G = jnp.einsum("fij,afjk,fkl->afil", Cinv, dC, Cinv)
    H = jnp.real(jnp.einsum("afij,bfji->ab", G, dC))
    GC = jnp.einsum("afij,fjk->afik", G, Ct)
    J = jnp.real(jnp.einsum("afij,bfji->ab", GC, GC))
    return np.asarray(H), np.asarray(J)


def analyse(S, name, ltts6):
    freq, x0 = S.freq, jnp.asarray(S.x0)
    m = model_at(S, ltts6)
    Ct = m(freq, x0)
    Ct_np = np.asarray(Ct)
    im = np.abs(np.imag(Ct_np[:, 0, 1])) / np.sqrt(np.real(Ct_np[:, 0, 0]) * np.real(Ct_np[:, 1, 1]))
    re = np.abs(np.real(Ct_np[:, 0, 1])) / np.sqrt(np.real(Ct_np[:, 0, 0]) * np.real(Ct_np[:, 1, 1]))

    def expected_lnl(p, real_only):
        C = m(freq, p)
        if real_only:
            C = jnp.real(C) + 0j
        logdet = jnp.sum(jnp.log(jnp.linalg.eigvalsh(C)))
        tr = jnp.real(jnp.einsum("fij,fji->f", jnp.linalg.inv(C), Ct)).sum()
        return -(logdet + tr)

    f_full = jax.jit(lambda p: expected_lnl(p, False))
    f_re = jax.jit(lambda p: expected_lnl(p, True))
    vg = jax.jit(jax.value_and_grad(lambda p: -f_re(p)))
    obj = lambda x: (float(vg(jnp.asarray(x))[0]), np.asarray(vg(jnp.asarray(x))[1], float))
    lb, ub = S.bounds
    r = scipy.optimize.minimize(obj, np.asarray(S.x0), jac=True, method="L-BFGS-B",
                                bounds=scipy.optimize.Bounds(lb, ub), options=dict(gtol=1e-10, maxiter=2000))

    jac = jax.jacfwd(lambda p: jnp.stack([jnp.real(m(freq, p)), jnp.imag(m(freq, p))]))(x0)
    dCf = jnp.moveaxis(jac[0] + 1j * jac[1], -1, 0)
    dCr = jnp.moveaxis(jac[0], -1, 0) + 0j
    H_re, J_re = information(dCr, jnp.linalg.inv(jnp.real(Ct) + 0j), Ct)
    F_full, _ = information(dCf, jnp.linalg.inv(Ct), Ct)
    Hinv, Finv = np.linalg.pinv(H_re), np.linalg.pinv(F_full)
    w_full = np.sqrt(np.diag(Finv))
    w_re = np.sqrt(np.diag(Hinv))
    w_scatter = np.sqrt(np.diag(Hinv @ J_re @ Hinv))
    names = list(S.names) if hasattr(S, "names") else [f"p{i}" for i in range(len(S.x0))]
    return dict(
        geometry=name,
        ltts=[float(v) for v in ltts6],
        im_over_sqrt_median_below_10mHz=float(np.median(im[freq < 1e-2])),
        im_over_sqrt_max=float(im.max()),
        im_over_sqrt_argmax_mHz=float(1e3 * freq[np.argmax(im)]),
        re_over_sqrt_median_below_10mHz=float(np.median(re[freq < 1e-2])),
        expected_lnL_loss_nats=float(f_full(x0) - f_re(x0)),
        pseudo_true_shift_dex_max=float(np.abs(r.x - np.asarray(S.x0)).max()),
        pseudo_true_shift_over_width_max=float(np.abs((r.x - np.asarray(S.x0)) / w_full).max()),
        xi_min=float((w_re / w_full).min()), xi_max=float((w_re / w_full).max()),
        upsilon_min=float((w_scatter / w_re).min()), upsilon_max=float((w_scatter / w_re).max()),
        upsilon={n: float(u) for n, u in zip(names, w_scatter / w_re)},
    )


def main():
    S = setup(0)
    seg0 = np.asarray(S.ltts).reshape(-1, 6).mean(0)
    out = {"segment_0": analyse(S, "segment 0 of the paper, mean of its epochs", seg0)}
    if L1_FILE.exists():
        ltts, spread, day, all_spread = most_asymmetric_epoch(L1_FILE)
        out["most_asymmetric"] = analyse(S, f"day {day:.0f} of the two-year orbits, spread {100 * spread:.2f}%", ltts)
        out["arm_spread_two_years"] = dict(median=float(np.median(all_spread)), p90=float(np.percentile(all_spread, 90)),
                                          max=float(all_spread.max()), day_of_max=float(day),
                                          paper_segments=[float(all_spread[(np.arange(len(all_spread)) * 0.25 > 1) & (np.arange(len(all_spread)) * 0.25 < 29)].min()),
                                                          float(all_spread[(np.arange(len(all_spread)) * 0.25 > 1) & (np.arange(len(all_spread)) * 0.25 < 29)].max())])
    save_json(OUT / "imaginary_parts.json", out)
    import json
    print(json.dumps(json.loads((OUT / "imaginary_parts.json").read_text()), indent=1))


if __name__ == "__main__":
    main()
