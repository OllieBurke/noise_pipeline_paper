"""Does the averaged geometry describe a long record? The data test of Table
``tab:geometry`` on 14- and 28-day segments.

Reprocesses the raw L1 month exactly as for the paper's data set (same filters,
beta = 31, one-day trim, Tukey taper) but cut into 14-day segments (two) and
one 28-day segment, then, at the injected spectra and with the full data
model, evaluates the whitened residual per band and through the zeros with the
kernels frozen at the midpoint and averaged over 8 and 32 epochs, and the
log-likelihood of the injected spectra for each. A correct covariance gives 3.

Writes ``lisa_data/processed_..._T{14,28}d.h5`` next to the paper's data file
(skipped if present) and ``output/geometry_long.json``.

Usage: ``.venv/bin/python geometry_long.py``
"""

from __future__ import annotations

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from beta_experiment import BAND_EDGES, RAW_FILE, pipeline_params
from common import DATA_FILES, OUT, SCIENCE_BAND, save_json
from lisa_noise.io.read import load_segment
from lisa_noise.likelihood.likelihood import data_covariance, log_likelihood_from_data_cov
from lisa_noise.linalg import _inverse_and_logdet_3x3
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.prior import build_bounds
from lisa_noise.modelled.window import build_window

BASE = DATA_FILES[31.0]
T_DAYS = (14.0, 28.0)
CONFIGS = [("t_mid", 1, 0.5), ("8", 8, 0.0), ("32", 32, 0.0)]


def long_file(T_d: float) -> Path:
    return BASE.with_name(BASE.stem + f"_T{T_d:g}d.h5")


def reprocess(T_d: float) -> Path:
    """The paper's conditioning with the segment length changed."""
    from MojitoProcessor.io.read import load_file
    from MojitoProcessor.io.write import write
    from MojitoProcessor.process.sigprocess import process_pipeline

    out = long_file(T_d)
    if out.exists():
        print(f"{out.name} exists, not reprocessing", flush=True)
        return out
    p = pipeline_params(BASE)
    filter_kwargs = dict(highpass_cutoff=p["filter"]["highpass_cutoff"],
                         lowpass_cutoff=p["filter"]["lowpass_cutoff"], order=int(p["filter"]["order"]))
    downsample_kwargs = dict(target_fs=p["downsample"]["target_fs"], kaiser_window=float(p["downsample"]["kaiser_window"]))
    trim_kwargs = dict(fraction=p["trim"]["fraction"])
    truncate_kwargs = dict(days=float(T_d))
    window_kwargs = dict(window=str(p["window"]["window"]), alpha=p["window"]["alpha"])
    print(f"reprocessing with segments of {T_d:g} days:", filter_kwargs, downsample_kwargs, trim_kwargs, window_kwargs, flush=True)
    t = time.perf_counter()
    data = load_file(str(RAW_FILE), load_days=None)
    segments = process_pipeline(data, filter_kwargs=filter_kwargs, downsample_kwargs=downsample_kwargs,
                                trim_kwargs=trim_kwargs, truncate_kwargs=truncate_kwargs, window_kwargs=window_kwargs)
    write(out, segments, raw_data=data, filter_kwargs=filter_kwargs, downsample_kwargs=downsample_kwargs,
          trim_kwargs=trim_kwargs, truncate_kwargs=truncate_kwargs, window_kwargs=window_kwargs)
    print(f"written {out} ({len(segments)} segments) in {time.perf_counter() - t:.0f} s", flush=True)
    return out


def analyse(path: Path, segment: int) -> dict:
    seg = load_segment(str(path), segment, SCIENCE_BAND)
    freq, d, N, dt, t0 = seg.freq, seg.data_xyz, seg.n_samples, seg.delta_t, seg.t0
    T = N * dt
    knots = build_knots(freq, science_band=SCIENCE_BAND)
    _, x0 = build_bounds(knots, prior_width_dominant=20, prior_width_subdominant=20)
    x0 = jnp.asarray(x0)
    window = build_window(seg.window_kwargs["window"], N, seg.window_kwargs.get("alpha"))
    freq_j, D_j = jnp.asarray(freq), jnp.asarray(data_covariance(d, None, np))

    def whitened(C):
        inv, _ = _inverse_and_logdet_3x3(np.asarray(C), np)
        return (2.0 * dt / N) * np.real(np.einsum("fi,fij,fj->f", np.conj(d), inv, d))

    rows = {}
    centres = None
    for label, n_e, shift in CONFIGS:
        t = time.perf_counter()
        m = TDI2NoiseModel(freq, seg.ltts, knots, t0=t0 + shift * T, xp=jnp, window=window,
                           delta_t=dt, duration=T, n_ltt_epochs=n_e, response=seg.processing_kwargs)
        t_setup = time.perf_counter() - t
        if centres is None:
            Cxx = np.real(np.asarray(m.unwindowed(freq, x0))[:, 0, 0])
            centres = []
            for f0 in (0.03, 0.06, 0.09):
                sel = (freq > 0.97 * f0) & (freq < 1.03 * f0)
                centres.append(int(np.flatnonzero(sel)[np.argmin(Cxx[sel])]))
        q = whitened(m(freq, x0))
        logl = float(jax.jit(lambda p, m=m: log_likelihood_from_data_cov(p, freq_j, D_j, m, N, dt, mask=None, xp=jnp))(x0))
        bands = [("all", float(q.mean()), int(q.size))]
        for a, b in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
            s = (freq >= a) & (freq < b)
            bands.append((f"{a:g}-{b:g}", float(q[s].mean()), int(s.sum())))
        for j in centres:
            bands.append((f"zero {freq[j] * 1e3:.0f} mHz, 20", float(q[j - 20 : j + 21].mean()), 41))
        for j in centres:
            bands.append((f"zero {freq[j] * 1e3:.0f} mHz, 3", float(q[j - 3 : j + 4].mean()), 7))
        rows[label] = dict(n_e=n_e, shift=shift, bands=bands, logl=logl, t_setup=t_setup)
        print(f"  T = {T / 86400:g} d segment {segment} {label:>5s}: set-up {t_setup:.0f} s, q all {q.mean():.4f}, "
              f"zeros ±20 {[round(b[1], 2) for b in bands[-6:-3]]}, ±3 {[round(b[1], 2) for b in bands[-3:]]}, lnL {logl:.2f}", flush=True)
    return dict(T_days=T / 86400, N=int(N), n_bins=int(freq.size), t0=float(t0),
                zeros_mHz=[float(1e3 * freq[j]) for j in centres], rows=rows)


def main() -> None:
    out: dict = {}
    for T_d in T_DAYS:
        path = reprocess(T_d)
        import h5py
        with h5py.File(path, "r") as f:
            n_seg = len([k for k in f["processed"] if k.startswith("segment")])
        for k in range(n_seg):
            out[f"T{T_d:g}d_segment{k}"] = analyse(path, k)
            save_json(OUT / "geometry_long.json", out)
    print("\nsummary (q: all bins | 30 mHz ±20 | ±3 | 60 ±20 | 90 ±20 | lnL - lnL(32))")
    for key, r in out.items():
        ref = r["rows"]["32"]["logl"]
        for label, row in r["rows"].items():
            b = {name: v for name, v, _ in row["bands"]}
            z = r["zeros_mHz"]
            print(f"{key:>16s} {label:>5s}: {b['all']:.4f} | {b[f'zero {z[0]:.0f} mHz, 20']:.2f} | {b[f'zero {z[0]:.0f} mHz, 3']:.2f} | "
                  f"{b[f'zero {z[1]:.0f} mHz, 20']:.2f} | {b[f'zero {z[2]:.0f} mHz, 20']:.2f} | {row['logl'] - ref:+.2f}")


if __name__ == "__main__":
    main()
