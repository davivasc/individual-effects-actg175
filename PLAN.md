# Analysis plan

**Date written:** 2026-11-16
**Status:** version 1, committed before any outcome was compared between arms.
Changes after this commit are recorded in the change log at the end, never made silently.

## What had been looked at when this plan was written

- Baseline covariates by arm (balance table T1) and arm sizes.
- Missing-value counts.
- Subgroup cell sizes (baseline data and arm sizes only).
- Outcome summaries **pooled over both arms**: event rates of the two candidate binary
  outcomes, the number of patients with `delta = 0`, and the pooled mean and standard
  deviation of `delta`, `cd40` and `cd420`.

Not looked at: any outcome summary split by arm, any effect estimate, any bound.

## Question and estimand

*What can a randomized trial tell us about the effect of a treatment on one specific patient?*

- Trial: ACTG 175 (Hammer et al., N Engl J Med 1996;335:1081-90), UCI release (id 890).
- Arms: ZDV alone (`trt = 0`, control, T = 0) versus ZDV + ddI (`trt = 1`, treated, T = 1).
- Estimand: intention-to-treat effect of assignment, at week 20 (the dataset records that
  37.0% of the two-arm sample went off treatment before week 96; assignment is analysed regardless).
- Known propensity: 0.5 (the design probability; the sample share of treated is 0.495).

## Sample

- UCI file: 2139 rows, no missing values; SHA-256 in `data/raw/actg175.sha256`.
- Two-arm analysis sample: 1054 patients (532 control, 522 treated). No exclusions.
- **Selection caveat.** The trial randomized 2467 patients over four arms (Hammer et al. 1996,
  abstract); the public file has 2139. Neither the UCI page nor the `speff2trial` documentation
  states the inclusion criterion. The analysis sample may therefore be a post-randomization
  subset. This is declared as a limitation; randomization is checked empirically through T1
  (largest |SMD| = 0.089, below the 0.1 threshold).

## Outcomes (1 = good outcome)

- Continuous: `delta = cd420 - cd40`, change in CD4 count to week 20 (cells/mm^3).
- Primary binary: `y_up = 1{delta > 0}`. `delta = 0` (10 patients, pooled) counts as 0.
  Pooled event rate 54.4%: an intermediate rate, which keeps the bounds informative.
- Sensitivity binary: `y_no_drop = 1{cd420 >= 0.5 * cd40}`, aligned with the CD4 component of
  the trial's primary end point but taken as a week-20 snapshot, not time to event.
  Pooled event rate 96.5%: a rare-failure outcome, used to illustrate the width formula.
- `cid` and `time` are not used (censoring; survival analysis is out of scope).

## Subgroups

Pre-specified rule: antiretroviral history (`str2`) x tertiles of baseline CD4 (`cd40`) computed
in the two-arm sample; if any cell has fewer than 60 patients in either arm, fall back to
`str2` x median split of `cd40`.

Outcome of the rule: with tertiles the smallest cell has 58 patients in one arm, so the
**fallback applies: 4 subgroups**, `cd40 <= 340` (low) versus `cd40 > 340` (high).

| Subgroup | n control | n treated |
| --- | --- | --- |
| naive / CD4 low | 92 | 94 |
| naive / CD4 high | 131 | 119 |
| experienced / CD4 low | 165 | 179 |
| experienced / CD4 high | 144 | 130 |

Regression to the mean: `delta` and the subgroups both use `cd40`, so the high-CD4 cells have
mechanically lower `delta` in both arms. This does not bias effects but affects the levels of
the event rates and of Var(delta). Differences in level between CD4 strata are not interpreted.

## Level 1: effects and bounds by subgroup (randomization only)

- In each subgroup: event rates `p1`, `p0` by arm; `tau = p1 - p0`; Tian-Pearl bounds for PNS
  and Harm (plug-in). Same for the sensitivity outcome.
- Bootstrap: B = 1000, stratified by subgroup and arm, percentile 95% intervals for `p1`, `p0`,
  `tau`, `L`, `U`. Also the conservative interval [lower CI limit of L, upper CI limit of U].
- Corner flag (plug-in bounds are non-smooth there): a subgroup is flagged if the bootstrap
  95% interval of `p1 - p0` contains 0 or the interval of `p1 + p0 - 1` contains 0.
- Causal forest: `econml.dml.CausalForestDML`, discrete treatment, constant propensity 0.5,
  honest, 2000 trees, `min_samples_leaf = 20`, fixed seed, covariates = the 15 baseline
  covariates in T1. Run for `y_up` and for `delta`.
- Heterogeneity criterion: Cochran's Q test of equality of the subgroup `tau` estimates,
  alpha = 0.05. If not rejected, the text says "no detectable heterogeneity at this sample
  size" and the forest is used only as a sanity check against the subgroup differences.
  No further interpretation of individual forest estimates in that case.

## Level 2: rank preservation and breakdown points

- Rank-preserved ITE on `delta` within subgroup: mid-ranks `(rank - 0.5) / n`, counterfactual
  read off the other arm's quantile function with the Hazen convention.
- Binary breakdown point: `rho_c`, the largest rho with `PN(rho) >= 0.5` (treated patients with
  a good outcome) and likewise for `PS` (control patients with a bad outcome), under the
  Gaussian copula.
- Continuous breakdown point, per patient: `rho* = a / z` (treated) or `a1 / z0` (control),
  direction given by the sign of the denominator. The reference conclusion is always
  "benefit more likely", i.e. `P(ITE > 0 | y, rho) >= 0.5`.
- Verdict threshold: 0.5 ("more likely than not"), fixed here.
- Classification of each conclusion against the plausible range `[0, r_g]`: holds on the whole
  range, on part of it, or nowhere; conclusions that hold for every rho are marked separately.
- Sampling uncertainty: the Level 1 bootstrap resamples are reused.

### Plausible range of rho (heuristic)

Model: measured outcome = biological response + measurement error, with errors independent
across the two potential worlds. Then `rho <= r_g = sqrt(r_g1 * r_g0)`, with
`r_gt = 1 - sigma_e^2 / Var(delta | g, t)`. Lower limit 0 is an explicit assumption.

Measurement error is proportional to the count, so it is specified as a coefficient of
variation (CV) and converted per subgroup and arm:
`sigma_e^2(g, t) = CV^2 / (1 + CV^2) * mean(cd420^2 | g, t)`.

**Values, approved by the author on 2026-11-16 (see change log):**

| Role | CV | Source |
| --- | --- | --- |
| Primary | 13.7% | Raboud et al. 1995: short-term CV of CD4 count in 30 clinically stable HIV-infected men (laboratory plus physiologic variation) |
| Sensitivity, low | 5.3% | Laboratory share only, derived from the same paper: 15% of the variance, so 13.7% x sqrt(0.15) |
| Sensitivity, high | 25% | Hughes et al. 1994: average within-subject CV in 1020 untreated asymptomatic subjects followed up to 2 years |

If any `r_gt` is negative, the analysis stops and the problem is reported.
Caveats to be stated in the text: `r` bounds the Pearson correlation of the measured outcomes,
which equals the Gaussian-copula rho only under Gaussian margins; with additive error the
copula of the measured outcomes is not exactly Gaussian.

## Level 3: calibrated simulation

- Part A (binary): margins = Level 1 estimates; n in {1, 10, 100} x real n; R = 300; rho in
  {0, 0.5, 1}; the same estimation code as Level 1; CI widths from the binomial bootstrap.
  Comparison across rho is distributional (Monte Carlo tolerance), not exact equality.
- Part B (continuous): margins = empirical distributions of `delta` by subgroup and arm
  (Hazen quantiles); rho on the 21-point grid from -1 to 1; estimators: rank preservation and
  subgroup CATE as a guess for every ITE; metrics: RMSE and share with the correct sign.

## Expected results, written before seeing them

- The average effect on CD4 at week 20 favours the combination. If it does not: stop and report.
- Forest subgroup averages agree with simple differences within the intervals.
- The mean rank-preserved ITE in each subgroup is close to the subgroup difference in means.
- Part A: `tau` unbiased and the distribution of the bound estimates unchanged across rho; CI
  widths shrink like 1/sqrt(n); `U - L` does not shrink.
- Part B: in the Gaussian case, MSE(CATE guess) - MSE(rank preservation) = rho * (sd1 - sd0)^2.
  If the two arms have similar spread, the two curves nearly overlap, and for rho < 0 rank
  preservation is worse. The result is reported as it comes out.
- Signs of a bug: `tau` varying with rho beyond Monte Carlo noise; true PNS outside [L, U];
  `U - L` shrinking with n.

## Deviations from the planning document so far

1. The copula CDF is computed by Gauss-Legendre quadrature of Plackett's identity instead of
   `scipy.stats.multivariate_normal.cdf`, for precision and vectorization; the two are
   cross-checked in the tests (agreement within 2e-5, scipy's own tolerance).
2. The "strictly decreasing" test for PNS(rho) is enforced only where the curve is resolvable
   in double precision; for extreme margins PNS(rho) reaches its lower bound to within 1e-16
   before rho = 1.

## Change log

- 2026-11-16: version 1.
- 2026-11-16: the author approved the three measurement-error CVs (13.7% primary; 5.3% and 25%
  sensitivity) after seeing the sources and the resulting r per subgroup. No effect estimate had
  been computed at that point. Wording of the table header updated accordingly; values unchanged.
- 2026-11-16 (after M2, before M3): changes following a critical review of the M2 output.
  None changes an estimand or a pre-specified threshold.
  1. Reporting added: besides the three robustness classes, each verdict now also reports the
     share of the plausible range [0, r] on which it holds, because "part" lumped together
     verdicts holding on 2% and on 78% of the range.
  2. Fix: the bootstrap interval of rho_c now orders "holds for no rho" below -1 instead of
     dropping those resamples (the earlier interval was computed from the remaining ones only).
  3. Presentation: verdicts that do not depend on rho are labelled as settled by the Tian-Pearl
     bounds (Level 1), and the number of whole-range verdicts is reported as a span over the
     three measurement-error assumptions rather than for the primary one only.
  4. Planned addition for M5: report how far the Pearson-scale bound r is from the
     Gaussian-copula scale, computed with the empirical margins (an exploratory check gave a
     difference of at most 0.025).
- 2026-11-16 (M3): the causal forest's outcome model is a random forest (500 trees); the
  treatment model is the constant design propensity 0.5. Heterogeneity result recorded in
  `results/heterogeneity.json`.
- 2026-11-16 (M4): Part A as planned. Addition: an extended unbiasedness check for tau at the
  real n (3000 repetitions continuing the main run's random streams), added after the first
  300 repetitions showed tau 0.004 below truth (2 to 3 Monte Carlo standard errors) for all
  three values of rho; the extended run shows no bias (|z| < 1.3).
