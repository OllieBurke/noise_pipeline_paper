"""Shared set-up for the paper scripts (modelled route, lisa-noise).

Every script in this directory builds the same objects through :func:`setup`:
the conditioned segment, the knots and prior box, the full data model of the
paper (taper convolution, filter/decimation response, aliased power, geometry
averaged over eight epochs, no mask) and the compiled JAX likelihood with its
gradient, in the form with the data outer product ``d d^dagger`` precomputed. Results go to ``analysis/output``, figures to ``figures/paper`` (where
``main.tex`` reads them).

The scripts need the ``lisa-noise`` package (``pip install lisa-noise``, 0.0.3 or
later) and the processed data files, which are not part of this repository.
Point ``LISA_NOISE_DATA`` at the directory holding them and run every script
from this directory with an interpreter that has ``lisa_noise`` installed, e.g.

    cd analysis && LISA_NOISE_DATA=/path/to/data python run_mle.py 0
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from lisa_noise.config import load_config  # noqa: E402
from lisa_noise.io.read import load_segment  # noqa: E402
from lisa_noise.likelihood.likelihood import (  # noqa: E402
    data_covariance,
    log_likelihood_from_data_cov,
)
from lisa_noise.linalg import _inverse_and_logdet_3x3  # noqa: E402
from lisa_noise.modelled.compute_covariance import (  # noqa: E402
    SPEED_OF_LIGHT,
    build_data_model,
    ltts_at_epochs,
)
from lisa_noise.modelled.knots import Knots, build_knots  # noqa: E402
from lisa_noise.modelled.prior import build_bounds  # noqa: E402
from lisa_noise.modelled.window import U_AET  # noqa: E402
from lisa_noise.spline import spline_basis  # noqa: E402

logging.getLogger().setLevel(logging.WARNING)

HERE = Path(__file__).resolve().parent
# The directory with the data files of the paper (see ../README.md); override
# with LISA_NOISE_DATA. The default is where they live on the first author's machine.
DATA_DIR = Path(os.environ.get("LISA_NOISE_DATA", "~/Documents/Work/Code/lisa-noise/lisa_data")).expanduser()
# The two conditionings of the same L1 record, by the Kaiser parameter of the
# anti-alias FIR. beta = 31 is the baseline of the paper; beta = 5 is kept as the
# stress test of the data model and is selected with LISA_NOISE_BETA=5, which
# also sends the results and figures to their own directories.
DATA_FILES = {
    31.0: DATA_DIR / "processed_L1_30d_0p2Hz_hp5e-5_trim1d_beta31.h5",
    5.0: DATA_DIR / "processed_L1_30d_0p2Hz_hp5e-5_trim1d.h5",
}
BETA = float(os.environ.get("LISA_NOISE_BETA", "31"))
DATA_FILE = DATA_FILES[BETA]
_TAG = "" if BETA == 31.0 else f"_beta{BETA:g}"
OUT = HERE / f"output{_TAG}"
FIG = HERE.parent / "figures" / f"paper{_TAG}"  # main.tex reads figures/paper
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SCIENCE_BAND = (1e-4, 1e-1)  # Hz
# The parametric instrument spectra the knots are seeded from (the simulation's
# settings, Table I): lisa-noise's defaults.
INSTRUMENT = load_config()["modelled"]["instrument"]
N_LTT_EPOCHS = 8  # geometry averaged over the segment
PRIOR_DEX = 20.0  # full width of the uniform prior box per knot (±10 dex)
SEED = 11_07_1993

XYZ = ("X", "Y", "Z")
PAIRS = ((0, 1, "XY"), (1, 2, "YZ"), (2, 0, "ZX"))
BAND_EDGES = np.array([1e-4, 1e-3, 1e-2, 3e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2, 0.1])


@dataclass
class Setup:
    """Everything the scripts share for one segment."""

    segment: int
    freq: np.ndarray
    data: np.ndarray  # (Nf, 3) complex, conditioned & tapered rfft
    N: int
    dt: float
    t0: float
    knots: Knots
    names: list[str]
    knot_f: np.ndarray
    n_free_tma: int
    bounds: tuple[np.ndarray, np.ndarray]
    x0: np.ndarray  # parametric seed (= injected spectra here)
    model: Any  # the data model of Eq. (18): WindowedModel(ConditionedModel(TDI2NoiseModel))
    logl: Callable[[Any], Any]  # jitted, params -> scalar
    logl_batch: Callable[[Any], Any]  # jitted vmap, (n, ndim) -> (n,)
    grad: Callable[[Any], Any]  # jitted gradient
    t_setup: float
    info: dict = field(default_factory=dict)
    data_cov: Any = None  # (Nf, 3, 3) d d^dagger, precomputed for the likelihood
    ltts: Any = None  # (n_epochs, 6) light travel times the kernels are averaged over

    # ── convenience ────────────────────────────────────────────────────────
    @property
    def ndim(self) -> int:
        return int(self.x0.size)

    def periodogram(self) -> np.ndarray:
        """One-sided periodogram (2Δt/N)|d|², shape (Nf, 3)."""
        return (2.0 * self.dt / self.N) * np.abs(self.data) ** 2

    def cross_periodogram(self, i: int, k: int) -> np.ndarray:
        return (2.0 * self.dt / self.N) * self.data[:, i] * np.conj(self.data[:, k])

    def instrument(self, params: Any) -> np.ndarray:
        """Instrument covariance Sigma_inst of Eq. (17) at ``params``, science grid."""
        return instrument_covariance(self.model, params)

    def conditioned(self, params: Any) -> np.ndarray:
        """R Sigma_inst + A of Eq. (21), no taper, at ``params``, science grid."""
        return conditioned_covariance(self.model, params)

    def whitened(self, C: Any) -> np.ndarray:
        """Per-bin whitened residual q_j = (2Δt/N) d† C⁻¹ d (mean 3 if correct)."""
        inv, _ = _inverse_and_logdet_3x3(np.asarray(C), np)
        return (2.0 * self.dt / self.N) * np.real(
            np.einsum("fi,fij,fj->f", np.conj(self.data), inv, self.data)
        )

    def null_centres(self, C: Any) -> list[int]:
        """Bin indices of the three zeros of the X transfer in the instrument covariance."""
        Cxx = np.real(np.asarray(C)[:, 0, 0])
        out = []
        for f0 in (0.03, 0.06, 0.09):
            sel = (self.freq > 0.97 * f0) & (self.freq < 1.03 * f0)
            out.append(int(np.flatnonzero(sel)[np.argmin(Cxx[sel])]))
        return out

    def spectrum(self, comp: str, x_free: np.ndarray, fgrid: np.ndarray) -> np.ndarray:
        """Spline spectrum of one component (requirement units) on ``fgrid``."""
        kd = getattr(self.knots, comp)
        vals = kd.log10_value.copy()
        vals[~kd.ghost_mask] = x_free
        return 10.0 ** (spline_basis(kd.freq, fgrid) @ vals)

    def split(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x[: self.n_free_tma], x[self.n_free_tma :]

    def band_means(self, q: np.ndarray, edges: np.ndarray = BAND_EDGES) -> list[dict]:
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            s = (self.freq >= a) & (self.freq < b)
            rows.append(
                dict(
                    lo=float(a),
                    hi=float(b),
                    mean=float(q[s].mean()),
                    sigma=float(np.sqrt(3.0 / s.sum())),
                    n=int(s.sum()),
                )
            )
        return rows


def to_aet(C: np.ndarray) -> np.ndarray:
    """``U C U^T`` for every matrix of a ``(..., 3, 3)`` stack, XYZ to AET."""
    return np.einsum("ab,fbc,dc->fad", U_AET, np.asarray(C), U_AET)


def unit_conversions(freq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eq. (6): acceleration and displacement to fractional frequency."""
    omega = 2 * np.pi * np.asarray(freq, dtype=float)
    with np.errstate(divide="ignore"):
        tma = np.where(omega > 0, 1.0 / (omega * SPEED_OF_LIGHT) ** 2, 0.0)
    return tma, (omega / SPEED_OF_LIGHT) ** 2


def _band_rows(model: Any) -> slice:
    """Rows of a windowed model's inner (guard-grid) models that are the science band."""
    info = getattr(model, "info", None)
    if info is None or "i_lo" not in info:  # not windowed: already on the science grid
        return slice(None)
    assert info["i_lo"] - info["half_width"] <= 0, "guard grid must start at DC"
    return slice(info["i_lo"], info["i_hi"] + 1)


def instrument_covariance(model: Any, params: Any) -> np.ndarray:
    """Sigma_inst of the innermost model of ``model``, on its science grid."""
    inner = model
    while hasattr(inner, "inner"):
        inner = inner.inner
    return np.asarray(inner(None, params))[_band_rows(model)]


def conditioned_covariance(model: Any, params: Any) -> np.ndarray:
    """The model one layer below the taper (R Sigma_inst + A), science grid."""
    inner = model.inner if hasattr(model, "info") and "i_lo" in model.info else model
    return np.asarray(inner(None, params))[_band_rows(model)]


def data_model(
    freq: np.ndarray,
    seg: Any,
    knots: Knots,
    *,
    t0: float,
    n_ltt_epochs: int,
    xp: Any = jnp,
    taper: bool = True,
    response: bool = True,
    method: str = "patches",
    n_samples: int | None = None,
    delta_t: float | None = None,
    ltt_data: dict | None = None,
) -> Any:
    """The paper's covariance model on ``freq`` for a segment, with any of the
    conditioning layers switched off: the kernels averaged over ``n_ltt_epochs``
    of the segment starting at ``t0``, the taper and the filter/decimation
    response as the processed file records them."""
    n_samples = int(seg.n_samples if n_samples is None else n_samples)
    delta_t = float(seg.delta_t if delta_t is None else delta_t)
    ltts = ltts_at_epochs(
        seg.ltts if ltt_data is None else ltt_data, t0, n_samples * delta_t, n_ltt_epochs
    )
    return build_data_model(
        freq,
        ltts,
        knots,
        xp,
        processing=seg.processing_kwargs if response else None,
        taper=dict(seg.window_kwargs) if taper else None,
        n_samples=n_samples,
        delta_t=delta_t,
        method=method,
    )


def setup(
    segment: int = 0,
    prior_dex: float = PRIOR_DEX,
    response: bool = True,
    n_ltt_epochs: int = N_LTT_EPOCHS,
    n_oms_knots: int = 8,
    knots: Knots | None = None,
) -> Setup:
    """Load a segment and build the paper's data model and compiled likelihood.

    ``knots`` overrides the default placement (used by the knot study); otherwise
    ``build_knots`` is called with ``n_oms_knots`` readout knots.
    """
    t_start = time.perf_counter()
    seg = load_segment(str(DATA_FILE), segment, SCIENCE_BAND)
    freq, data, N, dt, t0 = seg.freq, seg.data_xyz, seg.n_samples, seg.delta_t, seg.t0
    if knots is None:
        knots = build_knots(freq, INSTRUMENT, science_band=SCIENCE_BAND, n_oms_knots=n_oms_knots)
    bounds, x0 = build_bounds(knots, prior_dex)
    n_free_tma, names = knots.n_tma, knots.param_names
    knot_f = np.concatenate(
        [knots.tma.freq[~knots.tma.ghost_mask], knots.oms.freq[~knots.oms.ghost_mask]]
    )

    ltts = ltts_at_epochs(seg.ltts, t0, N * dt, n_ltt_epochs)
    model = data_model(freq, seg, knots, t0=t0, n_ltt_epochs=n_ltt_epochs, response=response)

    # The quadratic form is Tr(C^-1 D) with D = d d^dagger fixed, so D is formed
    # once here and the data never enter the compiled likelihood.
    data_cov = data_covariance(data, None, np)
    freq_j, D_j = jnp.asarray(freq), jnp.asarray(data_cov)

    def _logl(p):
        return log_likelihood_from_data_cov(p, freq_j, D_j, model, N, dt, mask=None, xp=jnp)

    logl = jax.jit(_logl)
    logl_batch = jax.jit(jax.vmap(_logl))
    grad = jax.jit(jax.grad(_logl))
    logl(jnp.asarray(x0)).block_until_ready()
    grad(jnp.asarray(x0)).block_until_ready()
    t_setup = time.perf_counter() - t_start

    info = dict(
        window=dict(seg.window_kwargs),
        processing=dict(seg.processing_kwargs or {}),
        window_info=dict(model.info),
        response_info=dict(model.inner.info) if response else {},
        n_bins=int(freq.size),
        N=int(N),
        dt=float(dt),
        t0=float(t0),
        n_ltt_epochs=int(n_ltt_epochs),
        prior_dex=float(prior_dex),
    )
    return Setup(
        segment,
        freq,
        data,
        int(N),
        float(dt),
        float(t0),
        knots,
        names,
        knot_f,
        n_free_tma,
        bounds,
        x0,
        model,
        logl,
        logl_batch,
        grad,
        t_setup,
        info,
        data_cov,
        ltts,
    )


# ── Laplace approximation from finite differences of the AD gradient ─────────


def hessian_fd(grad: Callable, x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """Hessian of the log-likelihood by central differences of the AD gradient."""
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        gp = np.asarray(grad(jnp.asarray(x + e)))
        gm = np.asarray(grad(jnp.asarray(x - e)))
        H[:, j] = (gp - gm) / (2.0 * h)
    return 0.5 * (H + H.T)


def laplace(grad: Callable, x: np.ndarray, h: float = 1e-4) -> dict:
    """Observed information Γ = −H, its eigenvalues and (if PD) the covariance."""
    H = hessian_fd(grad, x, h)
    gamma = -H
    evals, evecs = np.linalg.eigh(gamma)
    out = dict(
        gamma=gamma,
        eigenvalues=evals,
        eigenvectors=evecs,
        positive_definite=bool(evals.min() > 0),
    )
    if out["positive_definite"]:
        cov = np.linalg.inv(gamma)
        out["cov"] = cov
        out["sigma"] = np.sqrt(np.diag(cov))
    else:
        # Widths from the positive eigen-directions only (pseudo-inverse); the
        # negative/near-zero directions are reported separately.
        pos = evals > 1e-6 * evals.max()
        cov = (evecs[:, pos] / evals[pos]) @ evecs[:, pos].T
        out["cov_pseudo"] = cov
        out["sigma"] = np.sqrt(np.maximum(np.diag(cov), 0.0))
        out["n_nonpositive"] = int((~pos).sum())
    return out


# ── small I/O helpers ─────────────────────────────────────────────────────────


def save_json(path: Path, obj: dict) -> None:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=default))
