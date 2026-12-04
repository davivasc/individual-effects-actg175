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
- 2026-11-16 (M5): Level 2 and Part B as planned. Details fixed while implementing:
  1. Other-arm distribution function: mid-distribution function limited to
     `[0.5/n, 1 - 0.5/n]`, as in the planning document. Exact ties at rho = 1 (same quantile in
     both arms) get probability 0.5 and are counted apart; on the real data there are none, and
     the sign of the rank-preserved ITE disagrees with the verdict at rho = 1 for 4 of 1054
     patients (between sample points).
  2. Bootstrap for the class shares: in each Level 1 resample the empirical distributions, the
     scores of the resampled patients and r are recomputed.
  3. Example patients are chosen by a fixed rule among treated patients (median outcome of the
     "every rho" class; share of the plausible range closest to 0.5; closest to 0.1), not by eye.
  4. Pearson-versus-copula check (announced above): r is translated to the Gaussian-copula
     scale with the empirical margins by Monte Carlo (200,000 draws). Largest difference 0.024;
     the class shares change by at most 0.005.
  5. Addition: appendix figure with the distribution of the rank-preserved ITE (the planning
     document sends it to the appendix), and in F3 a reference line with the share of patients
     whose true effect is positive.
  6. Part B streams use five-entry seeds `[seed, 2, i_rho, repetition, 0]`, distinct from Part A.
- 2026-11-16 (M5, literature check before claiming anything as original). Identifiers checked
  through the arXiv and Crossref APIs; the papers were read only in part, so "to our knowledge"
  statements still need a full reading:
  - Masten and Poirier, "Inference on breakdown frontiers", Quantitative Economics 11(1), 2020,
    41-111, doi:10.3982/QE1288: population-level conclusions (ATE, share who benefit).
  - Wu, Ding, Geng and Liu, "Quantifying individual risk for binary outcomes", arXiv:2402.10537:
    bounds and a sensitivity analysis for the fraction negatively affected, with the Pearson
    correlation between the potential outcomes as the sensitivity parameter. Close to our
    binary Level 1/Level 2 analysis.
  - Chaoge, Han, Liu and Wu, "Probabilities of causation for continuous outcomes: bounds and
    identification", arXiv:2605.01883: PN for threshold events of a continuous outcome, copula
    with the parameter restricted to a range from domain knowledge (rho >= 0 as an example).
  - Bodik, Huang and Yu, "Cross-world assumption and refining prediction intervals for
    individual treatment effects", arXiv:2507.12581, and Bodik, "Retrospective counterfactual
    prediction by conditioning on the factual outcome: a cross-world approach",
    arXiv:2603.27320: the cross-world correlation as a sensitivity parameter bounded by domain
    knowledge; the second conditions on the unit's own factual outcome under a Gaussian copula.
  - Cai, van Buuren and Vink, "How to relate potential outcomes: estimating individual
    treatment effects under a given specified partial correlation", arXiv:2208.12931.
  - Wu, Li, Zheng, Zeng, Chen, Liu, Guo and Zhang, "Learning counterfactual outcomes under rank
    preservation", NeurIPS 2025, arXiv:2502.06398 (the Level 2 reference).
  - Also confirmed: Tian and Pearl 2000 (AMAI 28, 287-313); Imbens and Manski 2004
    (Econometrica 72, 1845-1857); Fan and Park 2010 (Econometric Theory 26, 931-951); Heckman,
    Smith and Clements 1997 (RES 64, 487-535); Athey, Tibshirani and Wager 2019 (Annals of
    Statistics 47, 1148-1178); Ding, Feller and Miratrix 2019 (JASA 114, 304-317); Dawid and
    Musio 2022 (Annual Review of Statistics and Its Application 9, 261-287).
  Consequence for the text (M6): sensitivity of individual-level quantities to the dependence
  between potential outcomes, including a restricted range of rho, is existing work. What this
  project adds is narrower: the per-patient critical value of rho in closed form, read against
  a range derived from published CD4 measurement variability, on ACTG 175. In the parts read,
  none of the papers above reports a per-unit critical value or a range based on measurement
  error.
- 2026-11-16 (before M6): further references checked through Crossref, arXiv and PubMed, for
  use in the README and the report:
  - Li and Pearl 2019, "Unit selection based on counterfactual logic", IJCAI 2019, 1793-1799,
    doi:10.24963/ijcai.2019/248.
  - Kallus 2022, "What's the harm? Sharp bounds on the fraction negatively affected by
    treatment", NeurIPS 35, 15996-16009.
  - Lei and Candes 2021, JRSS-B 83(5), 911-938, doi:10.1111/rssb.12445.
  - Wager and Athey 2018, JASA 113(523), 1228-1242, doi:10.1080/01621459.2017.1319839.
  - VanderWeele and Ding 2017, Annals of Internal Medicine 167(4), 268-274.
  - Bareinboim, Correa, Ibeling and Icard 2022, in "Probabilistic and Causal Inference",
    507-556, doi:10.1145/3501714.3501743.
  - Pearl 1999, Synthese 121, 93-149; Pearl 2009, "Causality", 2nd ed., Cambridge University
    Press, doi:10.1017/CBO9780511803161.
  - Li and Pearl 2024, "Probabilities of causation with nonbinary treatment and effect",
    AAAI 38(18), 20465-20472; Li and Pearl 2022, "Probabilities of causation: role of
    observational data", arXiv:2210.08874.
  - Makarov 1982, Theory of Probability and Its Applications 26(4), 803-806.
  - Hammer et al. 1996, NEJM 335(15), 1081-1090 (PMID 8813038); Raboud et al. 1995, JAIDS 10
    Suppl 2, S67-73 (PMID 7552516); Hughes et al. 1994, J Infect Dis 169(1), 28-36
    (PMID 7903975).
  - arXiv:2601.22736 (Rahman, Jiang, Hasson and Kocaoglu): the source of the terms "sample
    uncertainty" and "nonID uncertainty". Its current title is "Uncertainty-aware causal
    decision making via effect bound decomposition"; "Decomposing epistemic uncertainty for
    causal decision making" was the title of version 1. No venue is stated on arXiv, so it is
    cited as an arXiv preprint, not as ICML 2026.
  - The UCI page of the dataset gives no DOI and no licence; cite the repository URL and
    Hammer et al. 1996.
  - Not verified, so not to be cited: Li, Mao and Pearl 2022; the KDD 2025, ICML 2026,
    IJCAI 2026 and AISTATS 2026 items of the planning document; Alaa et al. 2023.
- 2026-11-16 (M6 and M7): README and report. Both are rendered by `scripts/06_report.py` from
  templates in `report/` with the numbers read from `results/` (`src/ite_bounds/report.py`); a
  test checks that `README.md` matches its template and the results. Sentences worded for the
  results as they came out (no exception to the median reading, no corner flag, forest agreement
  in every row) are guarded: the script stops if the results change. Framing as approved by the
  author on 2026-11-16: the contribution is stated narrowly, the closest papers are listed under
  related work, and the two results that limit the exercise (the whole-range class restates the
  verdict at rho = 0; rank preservation gains little within the plausible range) are stated in
  the main text. The report is compiled with tectonic (`make report`).
- 2026-11-17 (after M7, following a review of the finished project). None of these changes an
  estimand, a pre-specified threshold or a previously reported number.
  1. Correction: the UCI page of the dataset does give a DOI, 10.24432/C5ZG8F (the entry of
     2026-11-16 said it gave none). It refers licensing to the original study record
     (ClinicalTrials.gov NCT00000625). The README and the report now cite the DOI.
  2. Stated as a consequence of the construction, no longer as a finding: the continuous verdict
     is linear in rho, so it holds on [0, r] iff it holds at both ends; where the arms do not
     cross at the patient's value (treated: F0(y) >= F1(y); control: F1(y) <= F0(y)), holding at
     rho = 0 implies holding at r. The whole-range class is then the set of patients on the
     favourable side of the other arm's median. Checked on the data
     (`whole_range_mismatch_without_crossing` = 0) and by a property test.
  3. Addition, sensitivity to the lower end of the plausible range: classes recomputed on
     [lower, r] for lower in -1 to 0.75 (step 0.05), with the Level 1 bootstrap resamples
     (`results/level2_lower_end.csv`, figure F6a, grid in `config.yaml`). Exploratory: the lower
     end 0 stays the analysis' assumption. Result: the whole-range share is 66% at -0.5, 72% at 0
     and 89% at 0.5, against 71% to 72% across the three measurement-error CVs; the "nowhere"
     share (3%) does not depend on the lower end.
  4. Addition, per-patient range of P(benefit | own value, rho) over [0, r], exact (single
     critical point at rho = own / other): `p_benefit_min_*`, `p_benefit_max_*` in
     `results/level2_patients.csv`, summary in `results/level2_benefit_intervals.csv`, figure F6b.
  5. Figures: in F1 the "rank preservation" label now points at the end of the PNS curve instead
     of sitting on the tau line; the right panel of F3 (sign accuracy, identical for the two
     guesses and for always answering "benefit") is replaced by the ratio of the two RMSEs. The
     sign-accuracy numbers stay in the text.
