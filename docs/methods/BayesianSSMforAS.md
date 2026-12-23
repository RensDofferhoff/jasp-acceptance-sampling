# Methods Card: Bayesian State-Space Sampling (`BayesianSSMforAS`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, data preprocessing, validation guardrails, decision rules, tables, plots, diagnostics, and footnotes in `jasp-acceptance-sampling` (`src/jasp_acceptance_sampling/{bayesian_ssm.py, _ssm_engine.py}`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 09: Bayesian State-Space Model for Acceptance Sampling](../../../../../tmp/jaspbayes-rs/docs/methods/09-ssm-acceptance.md)).

- **Analysis ID:** `BayesianSSMforAS`
- **Source:** `python/modules/jasp-acceptance-sampling/src/jasp_acceptance_sampling/{bayesian_ssm.py, _ssm_engine.py}`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs.sample_ssm_acceptance`) — Chapter 09 Equations `(0.1)`–`(0.2)`, `(1.1)`–`(1.3)`, `(2.1)`–`(2.5)`, `(3.1)`–`(3.3)`; pure-Python NumPy/SciPy fallback in `_ssm_engine.py` when `jaspbayes_rs.sample_ssm_acceptance` is unavailable.
- **Reference R Implementation:** `jaspAcceptanceSampling` (`R/bayesianSSMforAS.R`, `inst/stan/simple.stan`, `inst/stan/complex.stan`, `inst/include/mixture_transport.hpp`, `rstan::sampling`, `rstan::Rhat`, `rstan::ess_bulk`, `rstan::ess_tail`).

---

## 1. Statistical Model & Analysis Scope

`BayesianSSMforAS` models sequential lot-by-lot defect rates $\theta_\ell \in (0, 1)$ ($\ell = 1, \dots, T$, sorted by unique numeric `lotNumber`) with a logit-scale state-space random walk driven by exact normal-mixture jump innovations and optional standardized lot-level numeric covariates $X^{\ast} \in \mathbb{R}^{T \times K}$ (Chapter 09, Eqs. `(0.1)`–`(0.2)`, `(1.1)`–`(1.3)`, `(2.1)`–`(2.5)`):

```math
\begin{aligned}
y_\ell \mid \theta_\ell &\stackrel{\text{ind}}{\sim} \mathrm{Binomial}(n_\ell,\, \theta_\ell),
&
\theta_\ell &= \mathrm{logit}^{-1}(\mu_\ell), \\
\mu_\ell &= \nu_\ell + \sum_{k=1}^{K} \beta_k X_{\ell k}^{\ast},
&
\nu_1 &= \mu_1 = \mathrm{logit}(p_0), \quad \nu_\ell = \nu_{\ell - 1} + \eta_{\ell - 1}\ (\ell = 2, \dots, T), \\
\eta_{\ell - 1} \mid \sigma_\eta &\stackrel{\text{i.i.d.}}{\sim} (1 - q)\,\mathcal{N}(0, \sigma_\eta^2) + q\,\mathcal{N}(0, \sigma_\eta^2 + \delta^2),
&
q &= 0.05,\quad \delta = 1.5,
\end{aligned}
```

with exact non-centered quantile transport $\eta_j = T(z_j;\ \sigma_\eta, q, \delta)$ from $z_j \sim \mathcal{N}(0, 1)$ (`@method:ssm-mixture-transport`) and independent priors:

- Initial baseline probability: $p_0 = \mathrm{logit}^{-1}(\mu_1) \sim \mathrm{Beta}(\alpha_0, \beta_0)$ (default $\alpha_0 = \beta_0 = 1$).
- Baseline innovation scale: $\sigma_\eta \sim \mathcal{N}^{+}(0, s_\sigma^2)$ (half-normal, default $s_\sigma = 1$).
- Standardized covariate effects (when $K \ge 1$): $\beta_k \stackrel{\text{i.i.d.}}{\sim} \mathrm{Cauchy}(0, s_\beta)$ (default $s_\beta = 0.707$).

For the current (final, largest-numbered) lot $T$ with total size $s_T$, inspected count $n_T$, and observed defects $y_T$, posterior predictive total defects are sampled per retained draw as $D_T = y_T + Y_{\mathrm{rem}, T}$ with $Y_{\mathrm{rem}, T} \mid \theta_T \sim \mathrm{Binomial}(s_T - n_T, \theta_T)$ (Chapter 09, Eq. `(3.2)`, `@method:ssm-nuts-sample`).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field (`BayesianSSMforASOptions`) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| **Defect Count** | `defectCount` | `""` | Observed defect count $y_\ell$ per lot (required; Scale). |
| **Sample Size (Tested Items)** | `sampleSize` | `""` | Inspected item count $n_\ell$ per lot (required; Scale). |
| **Lot Size (Total Items)** | `lotSize` | `""` | Total lot size $s_\ell$ per lot (required; Scale). |
| **Lot Number** | `lotNumber` | `""` | Unique numeric ordering index $t_\ell$ (required; Scale or numeric-labeled Ordinal). Determines ordering only, not spacing variance. |
| **Covariates (Optional)** | `covariates` | `[]` | $K \ge 0$ numeric predictors standardized across all $T$ lots (unweighted mean and sample SD with `ddof = 1`). |
| **Acceptable quality level (AQL)** | `settingsAcceptableQualityLevel` | `0.05` | Proportion in $[0, \mathrm{RQL}]$ defining count limit $c_{\mathrm{AQL}}$ (Section 4). Does not refit MCMC (CAS hit). |
| **Rejectable quality level (RQL / LTPD)** | `settingsRejectableQualityLevel` | `0.10` | Proportion in $[\mathrm{AQL}, 1]$ defining count limit $c_{\mathrm{RQL}}$. Does not refit MCMC. |
| **Accept if P(above RQL) <** | `settingsAcceptanceThreshold` | `0.10` | Acceptance threshold $a \in [0, 1]$ on $H = P(D_T > c_{\mathrm{RQL}} \mid \mathbf{D})$. |
| **Reject if P(above RQL) > a and P(below AQL) <** | `settingsRejectionThreshold` | `0.05` | Rejection threshold $r \in [0, 1]$ on $L = P(D_T < c_{\mathrm{AQL}} \mid \mathbf{D})$. |
| **Latent state trajectory** | `plotStateTimeSeries` | `True` | Plot posterior mean & pointwise 95% CrI of $100 \theta_\ell$ across lots (`ssm_statePlot`). |
| **Posterior predictive for current lot** | `plotPosteriorPredictive` | `True` | Plot binned posterior predictive PMF of $D_T$ with AQL/RQL vertical rules (`predPlot`). |
| **Posterior for latest defect rate** | `plotLatestDefectRate` | `False` | Gaussian KDE density of $100 \theta_T$ (`postDist`). |
| **Posteriors for predictor coefficients** | `plotPredictorCoefficient` | `False` | Per-covariate Gaussian KDE densities of $\beta_k$ with zero reference rule (`betaPlot`, shown when $K > 0$). |
| **$\theta_1$ alpha / beta** | `modelInitialBaselineAlpha`, `modelInitialBaselineBeta` | `1.0`, `1.0` | Positive finite Beta shape parameters $(\alpha_0, \beta_0)$ for $p_0 = \mathrm{logit}^{-1}(\mu_1)$. |
| **Half-normal prior scale** | `modelInnovationPriorScale` | `1.0` | Positive finite scale $s_\sigma$ for $\sigma_\eta \sim \mathcal{N}^{+}(0, s_\sigma^2)$. |
| **Cauchy scale** | `modelPredictorCauchyScale` | `0.707` | Common positive finite Cauchy scale $s_\beta$ for each standardized predictor coefficient $\beta_k$. |
| **Diagnostic report** | `mcmcDiagnosticReport` | `False` | Displays full computational diagnostics callout (`samplerDiagnostics`). Checks always execute; warnings appear upfront even when unchecked. |
| **Overview table** + parameter checkboxes | `mcmcDiagnosticOverviewTable`, `...Theta`, `...Sigma`, `...Prediction`, `...Beta` | all `False` | Displays traditional raw-draw mean, SD, ESS (`n_eff`), and unranked split $\hat{R}$ (`mcmcSummary`). |
| **Burnin / Samples / Chains / Thinning** | `advancedMcmcBurnin`, `advancedMcmcSamples`, `advancedMcmcChains`, `advancedMcmcThinning` | `2000`, `5000`, `3`, `1` | Warmup transitions, post-warmup transitions per chain before thinning, parallel Rayon chains, and thinning interval ($\ge 1$). |
| **Seed / Adapt delta / Max tree depth** | `advancedMcmcSeed`, `advancedMcmcAdaptDelta`, `advancedMcmcMaxTreeDepth` | `1`, `0.97`, `15` | Deterministic chain seed, dual-averaging target acceptance clamped to $[0.5, 0.999]$, and NUTS max tree depth clamped to $[5, 20]$. |

---

## 3. Data Preprocessing, Guardrails & Caching

1. **Ready check:** Requires all four core fields (`defectCount`, `sampleSize`, `lotSize`, `lotNumber`). If any is unassigned, emits an empty `summaryTable` with schema intact and returns cleanly.
2. **Strict column projection & completeness (`_validate_and_prepare_ssm_data`):** Projects strictly onto the assigned columns (`data.select(needed_cols)`). Any null or non-finite value in an assigned column aborts with a descriptive error callout (`analysisError`) naming the field — lots are never silently dropped or imputed.
3. **Count, ordering & covariate checks:**
   - `Defect Count`, `Sample Size`, `Lot Size`: finite non-negative integers strictly below $2^{31} - 1 = 2147483647$, satisfying $0 \le y_\ell \le n_\ell \le s_\ell$ for every lot. Zero-sized lots ($s_\ell = n_\ell = y_\ell = 0$) and fully inspected lots ($n_\ell = s_\ell$) are permitted.
   - `Lot Number`: unique numeric values (or Ordinal columns whose labels parse cleanly as finite numbers); rows are sorted ascending via stable mergesort (`np.argsort(..., kind="mergesort")`). Duplicate lot numbers are rejected.
   - `Covariates`: requires $T \ge 2$, unique covariate assignments, strictly positive sample SD (`ddof = 1`), finite standardization $X_{\ell k}^{\ast} = (X_{\ell k} - \bar{X}_k) / \widehat{\mathrm{SD}}(X_k)$, and full column rank of $[\mathbf{1}_T,\ X^{\ast}]$ (`np.linalg.matrix_rank(..., tol=1e-10) == K + 1`).
4. **Content-addressed step caching (`@jasp.step(cache="auto")`):** `_fit_ssm_mcmc_step` keys solely on `(y, n, s, X_flat, K, prior hyperparameters, MCMC settings)`. Adjusting AQL, RQL, acceptance/rejection thresholds, plot toggles, or diagnostic display toggles hits the CAS cache instantaneously without re-running NUTS.
5. **Streaming progress & cooperative cancellation:** Both the Rust `nuts-rs` backend (`@method:ssm-sample-entry`) and the Python fallback emit throttled `jasp.progress(...)` heartbeats every ~150–200 ms and check `jasp.check_cancelled()` both per transition and inside deep leapfrog trees, preventing orchestrator hang-timeout evictions and enabling sub-second cancellation when options change mid-run.

---

## 4. Tables, Decision Rules, Diagnostics & Plots

1. **Exact count limits & strict decision rule (`compute_ssm_count_limit`, `run_bayesian_ssm`):**
   - For proportion $p \in \lbrace \mathrm{AQL}, \mathrm{RQL} \rbrace$ and final lot size $s_T$, let $c = p s_T$. If $\lvert c - \mathrm{round}(c) \rvert \le 2 \varepsilon_{\mathrm{mach}} \lvert c \rvert$, $c$ snaps to $\mathrm{round}(c)$ to remove IEEE-754 ULP noise; genuinely fractional limits remain unrounded.
   - Empirical posterior predictive tail probabilities over all $M = n_{\mathrm{retained}} \cdot C$ draws of $D_T$:
     ```math
     L = \frac{1}{M}\sum_{m=1}^{M} \mathbf{1}\bigl(D_T^{(m)} < c_{\mathrm{AQL}}\bigr),
     \qquad
     H = \frac{1}{M}\sum_{m=1}^{M} \mathbf{1}\bigl(D_T^{(m)} > c_{\mathrm{RQL}}\bigr).
     ```
   - Decision rule (all inequalities strict):
     - **Consider to Accept** if $H < a$;
     - **Consider to Reject** if $H > a$ and $L < r$;
     - **Consider to Continue** otherwise (including boundary ties $H = a$).
   - **Median Pred. Defects:** Smallest integer $d$ in the empirical predictive PMF whose cumulative probability is $\ge 0.5$ (`compute_pmf_median`).
2. **Tables:**
   - `summaryTable` (*Posterior Summary (Current Lot)*): `Lot Nr.`, `Obs. Defects`, `Median Pred. Defects`, `Mass < AQL`, `Mass > RQL`, `Decision`, plus a decision-specific explanatory footnote.
   - `predictorSummary` (*Predictor Coefficients*, auto-shown when $K > 0$): `Predictor`, `Mean`, `Median`, and equal-tailed 95% credible interval (`Lower`, `Upper` = 2.5% and 97.5% percentiles), with a log-odds per one-SD interpretation footnote.
   - `mcmcSummary` (*MCMC Diagnostics*, when `mcmcDiagnosticOverviewTable = True`): traditional raw-draw `Mean`, `SD`, `ESS`, and unranked split `R-hat` (`compute_raw_parameter_summary`) for selected `theta[t]`, `sigma_eta`, `y_pred`, and `beta_predictor[k]` parameters.
3. **Automatic computational checks (`compute_ssm_diagnostics`, `create_diagnostic_messages`):**
   - Evaluates rank-normalized split $\hat{R}$ (maximum of unfolded and folded Blom rank-normal split $\hat{R}$), bulk ESS, and tail ESS (5% and 95% quantiles) via Geyer's initial positive sequence across all sampled parameters (`mu1`, `sigma_eta`, `z_raw[1..T-1]`, `beta_predictor[1..K]`), plus per-chain divergences, max-treedepth hits, and E-BFMI ($\mathrm{mean}(\Delta E^2) / \mathrm{var}(E)$ when `thin == 1`).
   - Triggers explicit warnings whenever: divergences $> 0$, max-treedepth hits $> 0$, chains $< 2$, retained draws per chain $< 6$, constant or non-finite chains, $\max \hat{R} \ge 1.01$, $\min \mathrm{ESS} < 100 \times C$, $\mathrm{E\text{-}BFMI} < 0.3$, or `thin > 1`. All retained draws remain in summaries (divergent draws are never silently discarded).
4. **Vega-Lite v6 Plots:**
   - `ssm_statePlot` (*Latent State Trajectory*): posterior mean line and 95% credible band of $100 \theta_\ell$ across lots (point + vertical rule when $T = 1$).
   - `predPlot` (*Posterior Predictive*): equal-width integer bins ($\le 30$ bins) over the central 0.1%–99.9% range expanded to include $c_{\mathrm{AQL}}$ and $c_{\mathrm{RQL}}$, displaying un-renormalized bin probability mass with dashed AQL/RQL reference rules.
   - `postDist` (*Posterior Defect Rate*) and `betaPlot` (*Predictor Coefficients*): Gaussian KDE densities (`jasp_graphs.gaussian_kde`, Silverman bandwidth, 256 grid points; `betaPlot` always includes $0$ with a dashed reference rule), guarding against constant or non-finite draw arrays with clean warning callouts.

---

## 5. Known Differences vs. `jaspAcceptanceSampling` (`rstan`)

| Aspect | `jaspAcceptanceSampling` (`rstan`) | NEO `jasp-acceptance-sampling` (`jaspBayesCore`) |
|---|---|---|
| **MCMC implementation** | Pre-compiled C++ Stan models (`simple.stan` / `complex.stan`) via `rstan::sampling` (diagonal `diag_e` mass matrix, dual averaging, `parallel::mclapply` / PSOCK). | Pure-Rust `nuts-rs` v0.19 (`DiagNutsSettings`) with Rayon multi-threaded chains, zero-allocation analytic reverse-mode gradients, and linear-space Newton `normal_mixture_transport` (`@method:ssm-mixture-transport`). Exact identical target log-posterior and gradient to double precision. |
| **RNG & Monte Carlo draws** | Stan Boost/PRNG streams; exact draw trajectories differ by seed convention, while posterior distributions and convergence diagnostics agree within Monte Carlo error. | Deterministic `StdRng` (NUTS) and `ChaCha8Rng` (`y_pred`) streams seeded from `advancedMcmcSeed` per chain. |
| **Interactivity & cancellation** | Coarse `jaspBase::startProgressbar(1)` with `refresh = 0` (no intra-chain progress bar or mid-tree abort). | Live progress heartbeats every ~150–200 ms across parallel chains plus inside-tree cooperative cancellation (`SsmEvalError::Cancelled`). |
| **Diagnostics computation** | Calls `rstan::Rhat()`, `rstan::ess_bulk()`, `rstan::ess_tail()`, and `rstan::summary()`. | Pure NumPy/SciPy FFT-based Vehtari et al. (2021) rank-normalized split $\hat{R}$, bulk/tail ESS, and raw-draw overview summaries in `_ssm_engine.py`, matching the exact same warning thresholds and messages. |
