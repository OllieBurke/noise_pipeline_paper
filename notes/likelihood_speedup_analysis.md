# Likelihood Speedup Analysis

With JAX vmap + JIT already in place the per-evaluation cost is near-optimal for the
current algorithm. The remaining gains fall into two tiers:

1. **Within-evaluation micro-optimisations** — reduce FLOPs / memory traffic in the
   hot path (runs `NTEMPS × NWALKERS × NSTEPS = 720,000` times per segment).
2. **Structural / algorithmic wins** — fewer evaluations per segment, or many segments
   running concurrently.

At ~45 min per segment and 104 segments (731 / 7 days), sequential execution totals
~78 hours. That context shapes which optimisations matter.

---

## Micro-optimisations

### 1. Precompute the sample covariance matrix `D = d d†`

**Where:** `lisa_noise/likelihood/likelihood.py` → `_log_likelihood_from_cov`

**What:** `data` (shape `(Nf, 3)`) is currently passed into every likelihood call.
The quadratic form is:

```
quad[f] = d†[f] C⁻¹[f] d[f]
        = Σᵢⱼ conj(dᵢ) C⁻¹ᵢⱼ dⱼ
        = Tr(D · C⁻¹)
```

where `D[f, i, j] = conj(d[f,i]) * d[f,j]` (shape `(Nf, 3, 3)`, Hermitian).

If `D` is precomputed once before MCMC, the two-einsum chain:

```python
v    = einsum("fij,fj->fi",  inv_cov, data)      # C⁻¹ d
quad = einsum("fi,fi->f",    conj(data), v)       # d† v
```

collapses to a single Frobenius inner product:

```python
quad = real(einsum("fij,fij->f", D, inv_cov))
```

- ~25 % fewer FLOPs per call (12 → 9 multiply-adds per frequency bin)
- All tensors in the hot path become `(Nf, 3, 3)` — uniform access pattern for XLA
- `data` is no longer needed inside the JIT closure
- The mask can also be pre-applied once:
  `D_masked = jnp.where(mask[:, None, None], D, 0.0)` — removes one `where` from the
  hot path entirely

**Implementation sketch:**

```python
def precompute_data_cov(data, mask, xp=np):
    """Precompute D[f,i,j] = conj(data[f,i]) * data[f,j], with mask applied."""
    D = xp.einsum("fi,fj->fij", xp.conj(data), data)
    if mask is not None:
        D = xp.where(mask[:, None, None], D, xp.zeros_like(D))
    return D
```

Then `_log_like_single` closes over `D_masked` rather than `data_arr_jax + mask_jax`.

---

### 2. Remove `.copy()` from `linalg.py` for the JAX path

**Where:** `lisa_noise/linalg.py` → `_inverse_and_logdet_3x3`

The `.copy()` at the end of the stack-reshape-transpose chain exists solely to
restore C-contiguity for NumPy's einsum. Inside `jax.jit` it forces premature buffer
materialisation and may inhibit XLA kernel fusion across the linalg → likelihood
boundary. Fix: make it conditional on `xp is np`.

---

## Structural wins

### 3. Warm-starting across segments (~3× throughput gain, free)

LISA's noise PSD evolves slowly. The posterior median for segment N is an excellent
starting position (`x0`) for segment N+1. Currently every segment burns ~3,000 steps
from a cold start. Warm-starting reduces that to ~300–500 steps per subsequent segment.

Savings: `103 × 2,700 × 120 ≈ 33.5 M` evaluations recovered — equivalent to ~3 full
segments of compute.

**Implementation:** After each segment's MCMC completes, read `param_median` from the
backend and pass it as the initial position for the next segment. The
`backend.initialized` + `get_last_sample()` pattern in `sample_noise.ipynb` already
supports this; it just needs wiring into a loop.

---

### 4. Process-level segment parallelism (~N_cores× gain)

Each segment's MCMC is fully independent. Running K segments concurrently on a
K-core machine gives near-linear speedup. Since JAX already uses XLA threading
internally, the correct level to parallelise is at the **process** level, with JAX's
intra-op thread count capped per process:

```
XLA_FLAGS="--xla_cpu_multi_thread_eigen_intraop_parallelism=1" OMP_NUM_THREADS=1
```

Each worker process runs one segment's MCMC using JAX vmap + JIT without competing
for threads with the others.

**Implementation:** Build out `lisa_noise/cli/lisa_noise_pipe.py` (currently
`def main(): pass`) with:
- `--processed-file`, `--backend-dir`, `--knots-file` paths
- `--segments` list / range (default: all)
- `--workers N` (default 1) — `multiprocessing.ProcessPoolExecutor` at segment level
- `--warm-start` flag (default True)
- Extract notebook sampling logic into `lisa_noise/modelled/run_segment.py` so it can
  be imported by both the CLI and the notebooks

**Combined gain:** On an 8-core machine, warm-starting + 8-way parallelism:
`78 h ÷ (8 × 3) ≈ 3.3 hours` for all 104 segments.

---

## Future / longer-term

### 5. Gradient-based sampling via BlackJAX

The full forward model is JAX-differentiable — `jax.grad(log_like_jax)` is
available for free. BlackJAX's NUTS for a 17-dimensional well-behaved posterior
typically needs O(100–500) samples (with ~10 leapfrog steps each = 1,000–5,000
evaluations) vs the current 240,000. Potential 50–100× reduction in evaluations
per segment.

Requires: `pip install blackjax`, refactoring sampling cell in `sample_noise.ipynb`,
validation that the posterior is sufficiently unimodal for NUTS to explore efficiently
(check trace plots from current eryn run for multimodality).

---

## Prioritised summary

| # | Change | Files | Impact |
|---|--------|-------|--------|
| 1 | Precompute `D_masked` | `likelihood.py`, `sample_noise.ipynb` | ~15–25 % per eval |
| 2 | Skip `.copy()` for JAX | `linalg.py` | small / enables XLA fusion |
| 3 | Warm-start across segments | new `run_segment.py`, `lisa_noise_pipe.py` | ~3× total throughput |
| 4 | Process-level parallelism | `lisa_noise_pipe.py` | ~N_cores× on top of 3 |
| 5 | BlackJAX NUTS | `sample_noise.ipynb` | ~50–100× evals (future) |

Items 3 + 4 dominate in wall-clock impact. Items 1 + 2 are low-risk clean-ups worth
doing alongside any other `likelihood.py` work. Item 5 is the long-term prize.
