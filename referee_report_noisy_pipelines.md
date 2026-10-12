# Referee report — "Noisy Pipelines: Noise inference accounting for post-processed LISA flight-like data"

Burke, Bayley, Hoy, Nuttall — draft dated 12 October 2026

## Summary and recommendation

The manuscript presents a two-stage pipeline: MojitoProcessor conditions TDI data (band-pass, decimate, trim, segment, taper) and lisa-noise infers the two secondary-noise spectra as log–log splines, propagated through the 2nd-generation TDI mixing matrix with kernels averaged over the within-segment drift of the light travel times, with the conditioning (filter response, aliasing, taper convolution) folded into the 3×3 cross-spectral matrix. The likelihood is evaluated in closed form via the adjugate at ~3 ms per call; MLE, a multi-start "zoom" and PT-MCMC are compared; adequacy is checked with the whitened residual q_j ~ Γ(3,1).

The central contribution — that a physically-motivated instrument model must have the conditioning folded into its covariance, and that the aliased term is the ingredient without which the zeros of the transfer cannot be whitened — is correct, clearly demonstrated (Table III, Fig. 1), and useful to the global-fit community. The verification methodology is the right one and is the part that transfers to flight data.

**Recommendation:** publication in PRD after revision. The required changes are mostly bookkeeping and qualification of claims, plus one robustness test; none threatens the conclusions.

---

## Major points

### 1. Normalisation of Σ_η and Σ_inst is inconsistent across Eqs. (3), (5), (10), (11) and App. A

Eq. (3) defines E[d̃d̃†] = (N/2Δt) Σ. Eq. (5a) defines [Σ_η] = (2Δt/N) E[η̃η̃*] and then sets this equal to (2Δt/N)(2S_tm + S_oms) — the second equality carries a spurious factor 2Δt/N; by Eq. (2) it should read 2S^ff_tm + S^ff_oms, so that Σ_η is a PSD-level matrix. Eq. (10) then defines Σ_inst ≡ E[d̃d̃†] = (N/2Δt) MΣ_ηM†, but Eq. (11) and everything downstream use Σ_inst = S_tm K_tm + S_oms K_oms = MΣ_ηM† with no N/2Δt.

**Fix:** Σ_inst ≡ MΣ_ηM†, E[d̃d̃†] = (N/2Δt) Σ_inst, consistent with (3); same correction in App. A ("The equation above can be defined as Σ_inst"). For a paper whose stated purpose is to document an implementation's conventions, this must be clean.

### 2. The aliased term A depends on the spectrum above the band, which is fixed to the seed, and the ghost knots are fixed at the truth

From (D11), the in-band bin f takes aliased power from g = f_s − f ∈ [0.1, 0.2] Hz. For f ∈ [0.05, 0.1] Hz the source is [0.1, 0.15] Hz, carried by the spline between the 0.1 Hz free knot and the ghost at 0.15 Hz which is *held at the seed*; for f < 0.05 Hz the source is [0.15, 0.2] Hz, evaluated at the seed outright. In flight there is no truth above Nyquist. The residuals at the 60 and 90 mHz zeros and the top band — the places the paper identifies as where A is decisive — therefore rest partly on an assumption that cannot be checked from the decimated data.

**Required:**

- (a) A robustness test — regenerate or recondition with the true spectrum above 0.1 Hz perturbed (amplitude ×3, knee shifted) while keeping the seed, and report q̄ at the two upper zeros and in 9×10⁻²–10⁻¹ Hz.
- (b) The same for the ghost values (±1 dex) on the band-edge knots.
- (c) An explicit statement of the mitigations: decimate to 0.4 Hz and analyse to 0.1 Hz; a sharper FIR with cutoff at ~0.8 f_Nyq at the price of [0.08, 0.1] Hz; free knots above the band constrained only through A.

### 3. The kernel averaging of Eq. (15) is presented as exact; it is a leading-order locally-stationary approximation

The conclusions state Eq. (17) "is exact for the variance of every bin". It is exact for a stationary input (the diagonal of the windowed covariance is exactly the |w̃|² convolution; it is the off-diagonals that are dropped). With drifting geometry the DFT covariance is not the time-average of kernels — cross-terms between epochs exist and are small only when the drift per segment is small on the scale of the kernel's frequency structure. Say so, cite the evolutionary-spectrum literature (Priestley; Dahlhaus), and present Table II / Fig. 3 as the empirical validation.

Note also that the correct average weights epochs by w(t)²: ∫w²K dt / ∫w² dt. For Tukey α = 0.05 this is immaterial, but the paper advertises the arbitrary-window facility for gaps, where it is not.

### 4. Fig. 3 — define the reference and the metric

- (a) Values of 10⁻³ cannot come from a noise realisation on 7 bins (standard error √(3/7) = 0.65), so Fig. 3 must be an analytic expectation Tr(Σ_model⁻¹ Σ_ref) − 3; the caption must say so, and say what Σ_ref is (n_e → large? exact time-domain?).
- (b) The 7-bin window centred on the true zero makes frozen-t₀ look *better* than frozen-t_mid at T = 14 and 28 d (2.4 vs 21; 2.9 vs 331). That is an artefact: the t₀ model's null lies outside the window, so its mismatch is invisible there, whereas Table II's Δln L row (−169 vs −10.4) shows t₀ is far worse. Use a window-independent metric (Δln L, or the ±20-bin mean) for the grid.

### 5. The Δln L reference is misstated in two places

Sec. V A ("4.1 to 4.3 above the spectra using the (true) instrumental covariance matrix absent of conditioning") and Sec. V C ("better than the injected spectra do (without conditioning), by the four units"). If the reference were the injected spectra in Σ̄_inst without conditioning, the difference would be ~10⁵ nats (Table III). The reference is evidently the injected spectra in the full data model (17), as Table VI's caption says. Correct both.

While there: with 17 parameters (two bounded one-sided), E[Δln L_max − Δln L_true] ≈ k/2 ≈ 7–8; the four segments' 3.5–8.3 is consistent with χ²_k/2 and worth stating as a further check.

### 6. Table V and the accompanying text do not agree

The text assigns "several thousand nats" misses to low-frequency local maxima and "a few nats" misses to the 5–30 mHz TM/OMS ridge. The table shows the ±10 misses at a median 1059 nats with *the same* knots astray (TM 5.2, 7.9, 28 mHz) as the ±5 misses at 17 nats. So the 5–30 mHz region also hosts a deep local maximum. Reconcile; the one ±2 miss at 1392 nats with the 0.28/0.79/2.6 mHz knots astray is the low-frequency 4S_tm + S_oms degeneracy of App. C and should be identified as such.

### 7. Whiteness is tested on the mean of q_j only

Mean 3 is necessary, not sufficient (a model wrong by a factor that varies with sign across a band preserves the mean). Add the per-band variance (should be 3) and a KS or Anderson–Darling statistic against Γ(3,1) to the Fig. 5 table. Also note the test at the zoom maximum is in-sample.

### 8. Posterior/MLE calibration rests on one realisation per segment

At 1.6 s per single start, a 100-realisation study of (λ̂ − λ_inj)/σ_L per knot costs minutes and would turn "within 2σ at every knot" into a calibrated statement. Strongly suggested; cheap.

### 9. Knot placement "through trial and error"

Show insensitivity: refit with (n_tm, n_oms) = (12, 11) and report Δln L_max and q̄ per band unchanged, or give an information-criterion comparison. One table row suffices.

### 10. What is in the simulation?

Table I lists a six-laser locking scheme, which implies laser noise is simulated and suppressed by TDI 2.0; clock, ranging and sideband noises are not mentioned. The model contains only TM and OMS. State explicitly which noises are present and that residual laser (and any other) noise is below relevance, even at the zeros where Σ_inst drops seven orders — the whitened residual supports this empirically, but a reader needs the statement. If only TM + OMS are simulated, "flight-like" should be scoped to format and orbits.

---

## Moderate points

### 11. The LTT assumption is not the limitation the paper says it is

f₀ = 1/(4d̄) so δf₀/f₀ = δd/d. PRN ranging at the metre level gives δd ≈ 3 ns, δd/d ≈ 4×10⁻¹⁰, δf₀ ≈ 10⁻¹¹ Hz — five orders below Δf = 1.65 µHz. Even a 1 km error moves the zero by 10⁻² of a bin. The kernels are insensitive to LTT uncertainty at any plausible level; what ranging error does is leave residual laser noise in the data, a separate additive issue. Say this and drop it from the "significant assumptions"; it strengthens the paper.

### 12. The 3 % deficit of Σ_inst alone has a closed form

Table III, column 1 shows 2.88–2.91. For a Tukey taper, (1/N)Σw² = 1 − 5α/8 = 0.969 at α = 0.05. State it — it is the mean-square of the taper and a one-line sanity check of the convolution normalisation.

### 13. Anti-alias filter design

For Kaiser β = 31, A ≈ β/0.1102 + 8.7 ≈ 290 dB and the transition width is Δω ≈ (A − 8)/(2.285 M) with M = 400, i.e. Δf ≈ 0.2 Hz — the whole upper decade, which is why R falls to 0.19 at 100 mHz. This is modelled, so it is not a bias, but it enlarges the region in which A (and hence point 2) matters. State the trade-off and the alternatives (4001 taps gives a ten-fold sharper transition for negligible cost against a one-day trim; cutoff at 0.8 f_Nyq sacrificing [0.08, 0.1] Hz). Also state that the Butterworth low-pass corner at 0.16 Hz is above the decimated Nyquist, so only its high-pass section acts in band.

### 14. Appendix G can be done per bin, removing the pseudo-inverse and the time-domain footnote

Per bin, Σ = A + iB with A real symmetric, B real antisymmetric; A = Re Σ is positive definite (vᵀAv = Re v†Σv > 0 for real v), so no pseudo-inverse. Complex Whittle:

- Γ'_αβ = Σ_j Tr(A⁻¹A_α A⁻¹A_β)
- ⟨Δλ_α⟩ = Γ'⁻¹_αβ Σ_j Tr[A⁻¹A_β A⁻¹(iB)] = i Γ'⁻¹ Σ_j Tr(S_β B) = 0, since S_β is symmetric and B antisymmetric.

For (G5), with C = S^{1/2} B S^{1/2} antisymmetric, Tr[(SB)²] = Tr C² = −‖C‖²_F ≤ 0, so the correction is non-negative: the model Fisher *underestimates* the scatter, consistent with Ξ ≥ 1.

The unitarity footnote is loose (the frequency-domain antisymmetric B corresponds to a symmetric odd-lag block in the time domain, so the argument does not transfer literally); the per-bin complex form avoids it.

**Υ_α is used but never defined.**

### 15. Intro framing

The statement that no prior work folds conditioning into the covariance is true of physical models but not of nonparametric ones: a free spline of the TDI auto/cross spectra (Strub et al.; the P-spline line of work) absorbs conditioning automatically. The paper's problem exists *because* it fits a two-spectrum instrument model through known kernels. Make the trade-off explicit (parameter count 17 vs ~hundreds, cross-channel consistency, instrument diagnostics) — it is the paper's real justification.

### 16. Harmonise numbers

- Zoom wall time: "four and six minutes" (IV D), "∼6 minutes" (V A), 109/205/268 s (Table IV), "four to five minutes" (VI).
- Single start: "∼1 second" (IV D) vs 1.6 s.
- MCMC: 500 + 2000 steps in text vs `nsteps: 6000` in the App. E config.
- N_seg (IV D) vs N_f elsewhere.

### 17. Notation

- Eq. (14) writes B_i(f) but the spline is in log f; write B_i(log₁₀ f).
- The scale "w²" in IV C 3 is undefined (it is 1 − 5α/8).
- Eq. (21a) has no (21b).

### 18. Table II

Columns n_e = 4, 6, 8, 10, 16 are identical at the quoted precision; keep t₀, t_mid, 2, 8, 16 and let Fig. 3 carry the rest.

---

## Minor and presentation

- Roadmap (end of Sec. I): "propagation through TDI … (Sec. II A)" should be IV B; "pipeline and its products (Sec. E)" should be App. E; "Four appendices" — there are seven.
- "Computational Cost:" is a run-in heading inside IV D; make it a subsection or fold it in.
- Sec. II B: "Data sets that are asymptotically Toeplitz are equivalent to circulant processes" — Gray's result is that Toeplitz matrices in the Wiener class are asymptotically equivalent to circulant ones; rephrase. "Circulant process" should be defined (covariance matrix circulant).
- "Convergence is guaranteed for tight priors" → "observed in 20/20 starts within ±1 dex".
- IV A: "eleven and ten knots respectively for OMS and test mass" is reversed (OMS 8 + 2 = 10, TM 9 + 2 = 11). "Knots are placed once per segment (and common across all segments)" is self-contradictory.
- V D: "zoom maxima … scatter below the truth at the two undetermined test-mass knots" — segment 0 tm7 is +0.53 above (Table VII, Fig. 6).
- Nyquist bin at exactly 0.1 Hz is real-valued and not CN(0,1); exclude j = N/2 or write the band as half-open. One bin, but the pipeline should do it.
- Fisher via central differences of the gradient: jax.hessian (forward-over-reverse) is exact and cheaper at 17 parameters; at least say why not.
- Future work: "RJMCMC to determine the number of epochs" — n_e is a numerical discretisation, not a model dimension; drop or rephrase. "Noise model of Eqs. (A1) and (5)" — (A1) is the η ordering.
- Abstract/intro: define "secondary noises" (TM and OMS, as opposed to laser noise) for the PRD readership.
- Data availability: "run_all.sh there runs them in" is truncated; a Zenodo DOI for the analysis repository is standard for PRD.
- App. C, Eq. (C3): include [K_tm]_TT = 8R(1 − cos x)² alongside the others rather than in running text; "Refs. [108]" → "Ref."
- Table III: a sentence explaining why "+R" *raises* the residual at 9×10⁻²–10⁻¹ (105 → 254) before A fixes it — R < 1 lowers the model, so the unmodelled aliased data look louder — will save the reader a stumble.

## Typos

- "allows to write down" → "allow one to"
- "Power spectrums"
- "of of the mixing"
- "explicitely"
- "fequency"
- "0.007.for the the three"
- "Tab.II demonstrates this two fixed epoch times"
- "In Fig.(II)" → Fig. 3
- "with three units"
- "[86],reads"
- "visually unimpactful X, Y, Z" (missing "in")
- "started in a ball around the zoom maximum a Fisher-based" (missing "with")
- "d(L_ij(t_k)) are read … are read"
- "−f11/2" in (D1)
- "c.f." → "cf."
- "Tab." vs "Table" — pick one
- ref. [92] "Permormance" (check against the thesis title)
- refs. [39], [82], [84] missing years

---

The physics is right and the engineering is careful; the revisions above are about making the paper's claims match exactly what was done, and closing the one open flank (the above-band spectrum) before a referee finds it.
