# lisa-noise: conditioning-aware covariance, results on the 30-day L1 simulation

Status note for the paper *Methodologies for estimating instrumental noise for non-stationary LISA data*
(`main.tex` in this directory). Written 2026-09-23 from the `lisa-noise` working tree on branch
`53-account-for-window-in-noise-pe` (nothing committed yet; the last commit is `303a244`).
Repository: `/Users/ollie.burke/Documents/Work/Code/lisa-noise`.

The purpose of this note is to let whoever edits the draft (person or assistant) know (1) what the code
now does, (2) which numbers and figures exist, (3) which statements in the current draft are superseded,
and (4) what is still missing. Section 6 maps every item onto the draft's placeholders.

---

## 1. What changed in the code, in one paragraph

The likelihood is unchanged (multivariate Whittle in X, Y, Z, Eq. 13 of the draft). What changed is the
covariance handed to it. `TDI2NoiseModel` now returns the covariance of the *conditioned, tapered* data,

    C_data(f_j) = Σ_p k[j − p] · [ R(f_p) C(f_p; λ) + Σ_{k≠0} R(|f_p + k f_s|) C(|f_p + k f_s|; λ) ],

i.e. the instrument covariance `C` (splines through the TDI kernels, kernels averaged over the light-travel-time
drift within the segment), multiplied by the response `R = |H_bw|⁴ |H_fir|²` of MojitoProcessor's zero-phase
Butterworth filter and anti-alias FIR, folded about multiples of the decimated rate `f_s` (aliasing, with
`C(−g) = C(g)*`), and finally convolved with the squared spectral window `k[m] = |w̃_m|²/N²` of the Tukey taper
(Eq. 91 of Burke et al., applied entry by entry to the 3×3 matrix). All conditioning parameters are read from the
processed HDF5 file; nothing about the conditioning is fitted. Everything θ-independent is precomputed at set-up,
so the per-call cost is 4.8 ms for a 7-day segment (60,420 bins) under JAX on a laptop CPU. The null mask is no
longer needed and is off in the example configuration.

---

## 2. Files changed or added (lisa-noise)

| File | Change |
|---|---|
| `lisa_noise/modelled/window.py` (new) | Taper rebuild (`build_window`, mirrors MojitoProcessor's defaults), spectral kernel `k[m]`, guard half-width, FFT-based exact convolution of a Hermitian 3×3 stack (`windowed_covariance`, `linear_windowed_covariance`), AET rotation `U_AET`/`rotate_basis`, leakage-region finder. |
| `lisa_noise/modelled/response.py` (new) | `read_processing_kwargs(file)` reads `/pipeline_params` (filter, downsample) and infers the Level-1 rate from the raw LTT samples; `butterworth_sos`, `decimation_taps` reproduce MojitoProcessor's designs exactly (`resample_poly`'s internal `firwin(2·10·max(up,down)+1, 1/max(up,down), ("kaiser", β))`); `conditioning_response(f, proc)` = R(f); `alias_offsets(proc)` = the alias orders k. |
| `lisa_noise/modelled/compute_covariance.py` | `TDI2NoiseModel(freq, data, knots, t0, xp, *, window, delta_t, method="patches"\|"exact", patch_tol, kernel_tol, instru_cfg, duration, n_ltt_epochs, response)`. New methods: `__call__` → data model; `unwindowed()` → instrument C (used by `get_XYZ_cov` and the mask); `conditioned()` → R C + A before the taper. Properties `windowed`, `has_response`; dicts `window_info` (patches, self-check vs exact convolution), `response_info`. Kernels averaged over `n_ltt_epochs` epochs. Aliased power: θ-independent orders pre-summed; orders whose source lies inside the knot range kept as fitted blocks. Convolution on "patches" (regions where `k ⊛ C ≠ mean(w²) C` at the seed), in the AET basis, split by dynamic range, mirrored about Nyquist when the band reaches it. `model_from_result(..., windowed=True)` rebuilds the full data model from a result file. |
| `lisa_noise/io/read.py`, `lisa_noise/io/write.py`, `lisa_noise/types.py` | `SegmentData.window_kwargs`, `SegmentData.processing_kwargs`; geometry record gains `duration`, `n_ltt_epochs` and the per-epoch LTTs; extras gain `window` and `response` records so the data model can be rebuilt without the data. |
| `lisa_noise/pipeline/pipeline.py` | Reads the new config keys, builds the taper and response from the file, logs patches/self-check/response, warns if the mask is off with an untapered model. |
| `lisa_noise/modelled/modelled_default.yaml` | New keys: `geometry.n_ltt_epochs: 8`, `windowed_covariance: {enabled: true, method: patches, patch_tol: 1e-5, kernel_tol: 1e-10, window_kwargs: null}`, `conditioning_response: {enabled: true}`. `mask.enabled` still defaults to `true` in the package (see Sec. 5). |
| `examples/modelled/modelled_config.yaml` | Same blocks; `mask.enabled: false` with a comment. |
| `lisa_noise/diagnostics/verify.py` | Overlays the taper-convolved (and response-folded) model on the periodogram. |
| `docs/pipeline.md` | Sections "Windowed (taper-convolved) covariance", "Geometry drift and the null mask", "Filter and decimation response". |
| `tests/test_window.py`, `tests/test_response.py` (new), `tests/test_modelled.py`, `tests/test_io_results.py`, `tests/test_cli.py` | Brute-force checks of the convolution, Monte-Carlo check of the taper normalisation, brute-force check of the alias fold, exact-vs-patches self-check, JAX parity, persistence round trips. **148 tests pass, ruff clean.** |
| Notebooks (`examples/modelled/notebooks/`) | `windowed_covariance.ipynb` (taper convolution investigation, segwo cross-check, mask investigation); `conditioned_mle.ipynb` / `conditioned_mle_L1.ipynb` (MLE with and without the response); `conditioning_tutorial.ipynb` / `conditioning_tutorial_L1.ipynb` (step-by-step demonstration, writes PNGs to `figures/conditioning_tutorial[_L1]/`). The `_L1` versions are on the paper data set. Generators: `notes/make_conditioned_nb.py`, `notes/make_tutorial_nb.py` (`python make_*.py DATA TAG DESC SEGMENT`). |

---

## 3. The paper data set and its conditioning

Source: `lisa_data/simulated_noise_30_days_L1_ext.h5` (lisainstrument + pytdi, 30 days at 4 Hz, N = 10,368,000,
ν₀ = 2.816e14 Hz, LTTs 8.29–8.35 s drifting by 12–26 ms over the month).

Processed with MojitoProcessor `read_and_process` into `lisa_data/processed_L1_30d_0p2Hz_hp5e-5_trim1d.h5`:

| step | setting |
|---|---|
| units | divide by ν₀ |
| filter | Butterworth order 2, zero phase (`sosfiltfilt`), band-pass **50 µHz** – 0.16 Hz (= 0.8 × 0.2 Hz) |
| decimation | `resample_poly` 4 Hz → **0.2 Hz** (down = 20), Kaiser β = 5 anti-alias FIR (401 taps) |
| trim | **1 day at each end** (`fraction = 2/30`) |
| segments | 4 × 7 days, non-overlapping; N = 120,960, Δt = 5 s; t₀ = 124,329,729 + n × 604,800 s |
| taper | Tukey **α = 0.05** per segment |
| analysis band | [1e-4, 0.1] Hz, N_f = 60,420 bins; **0.1 Hz is Nyquist of the decimated data** |

These are MojitoProcessor's defaults from `Example_Notebooks/gw_processing_pipeline.ipynb` except for the two
bold items, which were changed after the transient check below. **The draft's Table I (5 µHz, Tukey 0.025, no
decimation) is superseded.**

**Edge-transient check (fills the "trim to be confirmed" placeholder).** With the 5 µHz corner the zero-phase
Butterworth rings for about three days at the record start: the 6-hour means of the processed X in segment 0
decay from 1.4e-19 through a sign change to 1e-21 over three days against a noise level of 2e-20 per sample.
With a 2 % trim (7 h) segment 0 was off by a factor 3e5 at 0.1 mHz and segment 3 was affected up to 0.6 mHz,
while segments 1 and 2 were clean; a 3-day trim still left the lowest quarter-decade of segment 0 contaminated,
and 4.5-day trims would leave only three segments. With a 50 µHz corner and 1-day trims all four segments are
clean (whitened residual 2.7–3.2 in every band below 1 mHz at the injected spectra); the corner's roll-off
(|H|⁴ = 0.885 at 0.1 mHz) is part of R and therefore modelled.

---

## 4. Results (all on segment 0 of the file above unless stated)

### 4.1 Model consistency at the injected spectra

Mean whitened residual q_j = (2Δt/N) d̃ⱼ† C_data⁻¹ d̃ⱼ (expect 3), per band and per model stage:

| band [Hz] | taper only, k⊛C | + R | + aliased power (Σk·A) | full k⊛(RC + A) | 1σ |
|---|---|---|---|---|---|
| 1e-4 – 1e-3 | 123,711 | 129,474 | 2.94 | 2.94 | 0.074 |
| 1e-3 – 1e-2 | 12.26 | 12.25 | 3.00 | 3.00 | 0.023 |
| 1e-2 – 3e-2 | 3.00 | 3.00 | 3.00 | 3.00 | 0.016 |
| 3e-2 – 5e-2 | 2.97 | 2.99 | 2.99 | 2.99 | 0.016 |
| 5e-2 – 6e-2 | 22.6 | 23.5 | 2.96 | 2.96 | 0.022 |
| 6e-2 – 7e-2 | 277 | 288 | 3.02 | 3.02 | 0.022 |
| 7e-2 – 8e-2 | 2.72 | 2.99 | 2.99 | 2.99 | 0.022 |
| 8e-2 – 9e-2 | 3.10 | 3.85 | 2.97 | 2.97 | 0.022 |
| 9e-2 – 0.1 | 9.11 | 14.5 | 3.01 | 3.01 | 0.022 |
| dip 30.0 mHz, ±20 bins | 3.45 | 3.45 | 3.30 | 3.30 | 0.27 |
| dip 60.0 mHz, ±20 bins | 2317 | 2407 | 2.76 | 2.76 | 0.27 |
| dip 90.0 mHz, ±20 bins | 480 | 675 | 3.23 | 3.23 | 0.27 |

Same table on the other three segments (full model, low-frequency bands): 2.7–3.2 everywhere.

**Where each ingredient matters.** R deviates from 1 by more than 1 % above 40 mHz (R = 0.96 at 60 mHz, 0.71 at
90 mHz, 0.19 at 0.1 Hz: the band top is the anti-alias filter's transition band mirrored onto itself). The
aliased power exceeds the direct term around the 60 mHz dip (up to 10³ at its bottom) and above 85 mHz; in the
T-like combination it exceeds the direct term below 2.6 mHz (10² – 10⁴), which matters for identifiability
(Sec. 4.4). The taper leakage matters at all three dips and at the low band edge.

**Monte-Carlo check of R** (tutorial Sec. 5): unit-variance white noise through MojitoProcessor's own
`SignalProcessor.filter` and `.downsample`; the averaged periodogram matches Σ_k R(f + k f_s)·2Δt to 1–2 % per
band (within the scatter), confirming |H|⁴ for the zero-phase filter, the FIR design, the alias fold and the
absence of any 1/D factor.

### 4.2 Maximum-likelihood fit (multi-start L-BFGS-B, 100 starts × 3 rounds, prior ±10 dex, no mask)

| | full model | taper-only model |
|---|---|---|
| log L at the maximum | 16,503,863 | 16,276,182 (Δ = −227,681) |
| wall time | 221 s | 139 s |
| residual, band means | 2.96 – 3.02 everywhere | 0.27 – 9.95 |
| residual through the dips (±20 bins) | 3.32 / 2.76 / 3.24 | 3.52 / 83 / 216 |

Recovered knots (log10 of the spectrum in requirement units, fit − injected, dex):

| knot | f [mHz] | full | taper only | | knot | f [mHz] | full | taper only |
|---|---|---|---|---|---|---|---|---|
| tm₀ | 0.100 | +0.006 | −10.0 | | oms₀ | 0.100 | +0.82 | +4.76 |
| tm₁ | 0.280 | +0.010 | +1.08 | | oms₁ | 0.268 | −7.71 | +4.38 |
| tm₂ | 0.786 | +0.045 | −10.0 | | oms₂ | 0.720 | −2.54 | +2.81 |
| tm₃ | 1.31 | +0.046 | −0.15 | | oms₃ | 1.93 | −0.077 | +0.74 |
| tm₄ | 2.62 | −0.033 | −10.0 | | oms₄ | 5.18 | +0.005 | +0.079 |
| tm₅ | 5.24 | +0.007 | +0.93 | | oms₅ | 13.9 | +0.000 | −0.024 |
| tm₆ | 7.86 | +0.001 | −10.0 | | oms₆ | 37.3 | −0.010 | −0.23 |
| tm₇ | 28.0 | +0.28 | −1.99 | | oms₇ | 100 | −0.003 | −1.48 |
| tm₈ | 100 | +0.13 | +1.84 | | | | | |

Knots where the component holds most of the power are recovered to 0.3–5 %; the others lie on degenerate
directions (Sec. 4.4). Fitted total X spectrum vs injected: within 1–9 % at every knot.

### 4.3 The masking procedure on the same kind of data

Run on Mojito-brick segment 0 processed identically (0.2 Hz, β = 5, 5 µHz, Tukey 0.05): untapered, unconditioned
model with the default ±100-bin null mask (1406 of 60,420 bins removed). In the *kept* bins the residual is
2.82 (60–70 mHz, 8σ off), 3.34 (80–90 mHz, 15σ), 2.58 (90–100 mHz, 18σ); the readout knot at 0.1 Hz comes out
45 % low, the readout knots at 5–37 mHz within 0.02–0.05 dex, and every test-mass knot at a prior bound. The mask
cannot help because the misspecification (response, aliasing) is thousands of bins wide. On undecimated 4 Hz data
the earlier investigation (`windowed_covariance.ipynb`) found masked and windowed fits agreeing within 1.5σ on
constrained knots, the null bins carrying ≈1 % of the information, and the taper's mean(w²) = 0.984 giving a
0.007 dex bias when ignored.

### 4.4 Identifiability of the two components (Laplace analysis, Mojito segment 0; same physics applies)

- log L(fit) − log L(injected) = 9.3, against 8.5 ± 2.9 expected for 17 parameters: the fit is statistically
  consistent with the truth.
- The departures pair along the TMA–OMS degeneracy: corr(tm₂, oms₂) = −0.97, corr(tm₈, oms₇) = −0.99. The
  readout noise holds 5 / 11 / 14 / 37 / 86 % of the X power at 0.28 / 0.79 / 1.3 / 2.6 / 5.2 mHz, so the two
  spectra can trade off below ~3 mHz.
- The combination that separates them at low frequency is T-like, and with the β = 5 anti-alias filter the
  aliased power exceeds the direct T-like term by 10²–10⁴ below 1.3 mHz. That is why the split is poorly
  constrained on this data set; it is a property of the conditioning, not of the fit.
- The Laplace covariance at the fit has one negative eigenvalue and gives χ² = 114 for the departures where the
  direct likelihood difference gives 19: the quadratic approximation is invalid along the degenerate directions.
  Marginal Laplace widths of the constrained readout knots: 0.004–0.013 dex; of tm₇, tm₈: 0.4–0.6 dex.

### 4.5 Cost (JAX, CPU, Apple M3 Max, one 7-day segment, 60,420 bins, 17 parameters)

| quantity | value |
|---|---|
| likelihood, untapered + mask | 2.3 ms |
| likelihood, taper only | 3.8 ms |
| likelihood, taper + response + aliasing | 4.8 ms |
| gradient (JAX), full model | 10.4 ms |
| likelihood, numpy, full model | 19 ms |
| set-up per segment (kernels at 8 epochs × 20 alias orders, patches, self-check) | 37 s |
| multi-start MLE, 100 starts × 3 rounds | 221 s |
| Hessian | `jax.hessian` returns NaN (pre-existing); central differences of the AD gradient: 34 gradients ≈ 0.4 s |

Patches: 5 regions, 9,467 of 60,420 bins convolved exactly per call; set-up self-check against the exact
convolution over the whole band: 2.9e-6. Exact convolution everywhere (`method: exact`) costs ≈ 2× the patches.

---

## 5. Caveats and recommendations the paper should state

1. **Aliased power above the band.** Orders whose source lies above the upper ghost knot (0.15 Hz) use the
   seed's parametric shape, i.e. the model assumes the instrument spectrum above the band. For the simulations
   here (Mojito brick and L1 file) that is true to ≈1 %. With a shallow anti-alias filter this assumption enters
   at leading order in the T-like direction at low frequency; the remedy for real data is a longer Kaiser FIR
   (120–140 dB, 1600–2400 taps, passed to `resample_poly` as an explicit window), after which the aliased term is
   negligible everywhere except the very bottom of the 60 mHz dip, or a higher decimated rate (0.4–0.5 Hz).
2. **Nyquist at the band top.** With f_s = 0.2 Hz the 85–100 mHz region is the anti-alias transition band mirrored
   onto itself; modelled correctly, but it carries little information.
3. **The mask.** Recommendation: default `mask.enabled` to `auto` (on only when the taper is not modelled); keep the
   code for the untapered model, for locating the dips from the LTTs (Fig. 7b of the draft) and as a generic
   bin-exclusion facility for lines and glitch residuals. Not yet implemented; the package default is still `true`.
4. **Component identifiability** below ~3 mHz (Sec. 4.4): a physical prior on the subdominant component,
   combining segments, or a deeper anti-alias filter.
5. **Hessian.** The draft claims an exact AD Hessian; `jax.hessian` currently returns NaN and finite differences of
   the AD gradient are used. Not fixed.
6. **Edge transient.** Any corner below ~50 µHz needs several days of trim on this simulation (Sec. 3).

---

## 6. Mapping onto the draft

| draft location | what to change / fill |
|---|---|
| Abstract, Introduction | "convolving the taper" → taper, filter response and aliasing; the mask is no longer required. |
| Table I | Replace: high-pass 50 µHz; add low-pass 0.16 Hz; add decimation 4 Hz → 0.2 Hz (Kaiser β = 5); trim 1 day; taper Tukey α = 0.05; N_f = 60,420 unchanged; segments 4 × 7 days. |
| Sec. II.D Conditioning | Add a "Decimation" paragraph; high-pass paragraph: 50 µHz, ringing ≈ 3 days at 5 µHz (fills "Quantify!"); trim paragraph: 1 day suffices at 50 µHz. |
| Sec. III.B Mixing / zeros | Mask paragraph: "the mask is then optional" is now "unnecessary"; 1406 (not 1425) bins would be removed at ±100 bins on this grid. Whitened residual through the zeros with 8-epoch averaging: 3.3 / 2.8 / 3.2. |
| Sec. III.C Windowed covariance | Add the response and aliasing before the convolution (Sec. 1 of this note gives the equation); patches cover 9,467 of 60,420 bins, per-call cost 4.8 vs 3.8 ms, self-check 2.9e-6; exact ≈ 2× the patches. |
| Fig. 1 (preprocessing) | Build from `figures/conditioning_tutorial_L1/fig07a_fit_full_band.png` (periodogram vs model) and `fig01_response_and_aliasing.png`; caption must mention aliasing, not only leakage. |
| Fig. 3 (ingredients) | `fig02_taper_kernel.png` (kernel, Σk = 0.975 for α = 0.05), `fig03_geometry_drift.png` (kernel at 8 epochs), `fig04_model_stages_at_dips.png` (C, RC, RC+A, k⊛ at each dip). |
| Fig. 5 (segment recovery) | `fig07b_fit_zoom_dips_xyz.png` (XYZ zooms), `fig07c` (cross-spectra, averaged real part), `fig07d` (AET), `fig08_recovered_spectra.png`, `fig06_whitened_residuals.png`. |
| Sec. V.B (taper, geometry, zeros) | Numbers in Secs. 4.1–4.3 of this note; the "one caveat" paragraph should become the identifiability discussion of Sec. 4.4. |
| Table IV (cost) | Sec. 4.5. MCMC rows not yet run on this data set. |
| Sec. VI Future work | Deep anti-alias FIR; prior on the subdominant component; Hessian. |

**Still to do for the paper:** segments 1–3 fits (one command each with the generators), the MCMC validation and
Laplace comparison (Table II), the knot-count study (Table III), the sweep figure (Fig. 7), PDF versions of the
figures in the paper repository, and the `paper/` scripts named in the captions. All figures above are PNGs from
the notebooks; the generators reproduce them.

---

## 7. Provenance of the numbers

Every number in Sec. 4 is printed in an executed notebook: `conditioned_mle_L1.ipynb` (4.2), `conditioning_tutorial_L1.ipynb`
(4.1, cost), `conditioned_mle.ipynb` and `conditioning_tutorial.ipynb` (Mojito-brick counterparts), and the
session transcript for 4.3–4.4 (masked-procedure run and Laplace analysis, both reproducible in a few minutes
from the saved `conditioned_mle_segment_0.npz`). The white-noise Monte Carlo is in tutorial Sec. 5.
