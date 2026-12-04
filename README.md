# What can a randomized trial tell us about the effect of a treatment on one specific patient?

The average effect is identified. The effect on an individual is not: it is only bounded, and any
sharper statement depends on how the two potential outcomes of a patient are linked, which no trial
can show. This repository works that out on the ACTG 175 HIV trial (ZDV + ddI versus ZDV alone),
in three levels: bounds, an explicit dependence assumption with breakdown points, and a calibrated
simulation.

> Methodological illustration on a 1990s trial of superseded therapies. Not clinical guidance.

![F1: the data fix tau but not the probability of benefit](figures/F1_tau_fixed_pns_not.png)

![F4a: binary breakdown points by subgroup](figures/F4a_breakdown_binary.png)

![F4b: per-patient robustness classes](figures/F4b_breakdown_continuous.png)

## Main results

1. **The average effect is clear.** Adding ddI to ZDV raised the probability that a patient's CD4
   count increased by week 20 by 0.22 (95% CI 0.17 to 0.28), and the mean change in CD4 by
   71.5 cells/mm³ (58.2 to 86.5). There is no detectable heterogeneity
   across the four subgroups at this sample size (Cochran's Q, p = 0.58).
2. **The individual effect is only bounded.** The share of patients who individually benefited
   lies between 0.22 and 0.56, and harm to as many as
   35% of patients cannot be excluded. This width of 0.35 is
   non-identifiability, not sampling error: in simulation it stays constant while confidence
   intervals shrink like 1/√n.
3. **Individual verdicts depend on a dependence ρ that the data cannot identify.** Under a Gaussian
   copula, 2 of 8 subgroup verdicts on necessity and sufficiency
   are settled by the bounds; the other 6 flip at a breakdown point ρc. Per patient,
   "benefit more likely than not" holds across the plausible range [0, r] for 72%
   (68% to 78%). That share is set by the assumed lower end of the range, not by the
   upper end derived from CD4 measurement error: it is 66% with a lower end of −0.5
   and 89% with 0.5, but 71% to 72% across the three measurement-error
   assumptions.

### What this repository adds, and what it does not

Sensitivity of individual-level quantities to the dependence between potential outcomes is
existing work, including with a restricted range for the dependence parameter (see
[Related work](#related-work)). What is done here is narrower: for each patient, the critical
value of ρ at which the verdict "benefit more likely than not" flips is written in closed form and
read against a range of ρ derived from published test-retest variability of CD4 counts, on a
public trial, with all code and a dated analysis plan ([`PLAN.md`](PLAN.md)). Two results are
deliberately reported as they came out, because they limit what the exercise shows:

- wherever the two arms' distributions do not cross at the patient's value, the class "holds on
  the whole plausible range" is, by construction, the verdict at ρ = 0 (the patient's position
  relative to the other arm's median); it is therefore set by the assumed lower end of the range,
  not by the measurement-error upper end (F6);
- rank preservation improves the guess of an individual effect over the subgroup average by at
  most 7% within the plausible range of ρ.

## Three levels

| Level | Question | Assumption | Output |
| --- | --- | --- | --- |
| 1 | What does the trial alone say? | Randomization only | τ identified; Tian–Pearl bounds on the probability of benefit (PNS) and of harm |
| 2 | What follows if the link between a patient's two potential outcomes is specified? | Gaussian copula with dependence ρ; ρ = 1 is rank preservation | Rank-preserved individual effects; breakdown points ρc (binary, by subgroup) and ρ* (continuous, by patient) |
| 3 | What is each kind of uncertainty worth, and what does a wrong ρ cost? | Simulation calibrated on the real margins; only ρ is invented | Sample versus nonID uncertainty; error of two guesses of the individual effect |

Notation: Y(1), Y(0) are the potential outcomes with and without ddI; τ = p1 − p0; PNS = P(Y(1) = 1,
Y(0) = 0); Harm = P(Y(1) = 0, Y(0) = 1); PN = P(Y(0) = 0 | Y(1) = 1); PS = P(Y(1) = 1 | Y(0) = 0).
The Tian–Pearl bounds with experimental data are max(0, p1 − p0) ≤ PNS ≤ min(p1, 1 − p0), with width
min(p1, p0, 1 − p1, 1 − p0). Under the copula, PNS(ρ) = p1 − C_ρ(p1, p0), which runs from the upper
bound at ρ = −1 to the lower bound at ρ = 1.

## Reproduce

```bash
make all      # environment, data download, analyses, figures, README and tests
make report   # the PDF report (needs tectonic)
```

Requirements: [uv](https://docs.astral.sh/uv/) and network access for the first run (the data come
from the UCI repository). The whole pipeline takes about one minute on a laptop without a GPU; the
test suite runs in under 10 seconds. Seed 20261116, 1,000 bootstrap resamples, all
settings in [`config.yaml`](config.yaml).

Data file: `data/raw/actg175.csv`, SHA-256 `cf58638c7687764ccb32d037938142518293d505eec349ccec406d4d42ba9532`.
Python 3.11 with numpy 2.4.6, pandas 3.1.1, scipy 1.17.1, scikit-learn 1.9.1, matplotlib 3.11.2, econml 0.17.0, ucimlrepo 0.0.7, pyyaml 6.0.3 (exact versions in `uv.lock`).

## Data

ACTG 175 from the UCI Machine Learning Repository (2,139 patients), restricted to ZDV alone
(532) and ZDV + ddI (522). The primary outcome is binary: the CD4 count rose
between baseline and week 20 (event rate 54% in the two arms pooled). The continuous
outcome is the change in CD4 count. Subgroups are prior antiretroviral treatment × baseline CD4;
tertiles gave a cell of 58 patients, below the pre-specified minimum of
60, so the fallback of a median split at 340 cells/mm³ was used. The largest
standardized mean difference at baseline is 0.089.

## Results

### Level 1: effects and bounds (F5, T2)

![F5: effects and bounds by subgroup](figures/F5_effects_and_bounds.png)

A clearly positive average effect in every subgroup (τ from 0.14 to 0.26) coexists with an
upper bound on harm of 0.18 to 0.36.

| Subgroup | n (ZDV / ZDV + ddI) | p1 | p0 | tau (95% CI) | PNS in [L, U] | Harm at most | Width U - L |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Treatment-naive, CD4 ≤ 340 | 92 / 94 | 0.82 | 0.60 | 0.22 (0.10 to 0.35) | 0.22 to 0.40 | 0.18 | 0.18 |
| Treatment-naive, CD4 > 340 | 131 / 119 | 0.64 | 0.50 | 0.14 (0.03 to 0.26) | 0.14 to 0.50 | 0.36 | 0.36 |
| Treatment-experienced, CD4 ≤ 340 | 165 / 179 | 0.67 | 0.45 | 0.22 (0.13 to 0.32) | 0.22 to 0.55 | 0.33 | 0.33 |
| Treatment-experienced, CD4 > 340 | 144 / 130 | 0.52 | 0.26 | 0.26 (0.14 to 0.37) | 0.26 to 0.52 | 0.26 | 0.26 |
| All patients | 532 / 522 | 0.65 | 0.44 | 0.22 (0.17 to 0.28) | 0.22 to 0.56 | 0.35 | 0.35 |


Intervals are percentile bootstrap intervals, stratified by subgroup and arm. No subgroup is flagged
as near a corner of the min/max formulas. With the sensitivity outcome (CD4 did not fall by half;
event rate 96%) the bounds are narrow, 0.01 to 0.03, because nearly everyone
has the event in both arms. A causal forest (EconML) gives subgroup averages of
0.22 to 0.23, and agrees with the simple differences within the intervals in
10 of 10 comparisons (two outcomes; four subgroups and all patients).

### Level 2: breakdown points

The plausible range of ρ is [0, r]. The upper end comes from a measurement-error model: if the
measured outcome is a biological response plus independent error, the correlation between the two
measured potential outcomes cannot exceed the reliability of the measurement. With a coefficient of
variation of 13.7% for a single CD4 count (Raboud et al. 1995), r is 0.77 to 0.82 by
subgroup; with 5.3% (laboratory variation only) it is 0.97, and
with 25% (Hughes et al. 1994) it is 0.25 to 0.42. The lower end 0 is
an assumption. This choice matters more than anything else in Level 2.

**Binary outcome, by subgroup.** PN and PS decrease in ρ; ρc is the largest ρ at which the
probability is at least 0.5.

| Subgroup | r | PN: ρc | PN: 95% CI | PN: share of [0, r] | PS: ρc | PS: 95% CI | PS: share of [0, r] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Treatment-naive, CD4 ≤ 340 | 0.82 | none: holds for no ρ | – | 0% | none: holds for every ρ | – | 100% |
| Treatment-naive, CD4 > 340 | 0.77 | 0.02 | −0.36 to 0.40 | 2% | 0.45 | 0.18 to 0.82 | 59% |
| Treatment-experienced, CD4 ≤ 340 | 0.82 | 0.24 | −0.08 to 0.63 | 29% | 0.63 | 0.37 to 1.00 | 78% |
| Treatment-experienced, CD4 > 340 | 0.79 | 0.92 | 0.54 to 1.00 | 100% | 0.13 | −0.35 to 0.71 | 17% |


The intervals of ρc are wide. Part of the contrast between subgroups is mechanical: at ρ = 0,
PN = 1 − p0 and PS = p1, and the levels of p0 and p1 differ across baseline CD4 strata partly
through regression to the mean.

**Continuous outcome, by patient.** For a treated patient with observed change y, let z and a be
the normal scores of y in the treated and in the control distribution of the subgroup. Then
P(benefit | y, ρ) = Φ((a − ρz)/√(1 − ρ²)), and the verdict "benefit more likely than not" holds
exactly when a − ρz ≥ 0, so it flips at most once, at ρ* = a/z (symmetrically for controls).

| Subgroup | n | Every ρ | Whole range (95% CI) | Part | Nowhere |
| --- | --- | --- | --- | --- | --- |
| Treatment-naive, CD4 ≤ 340 | 186 | 62% | 78% (63% to 85%) | 20% | 2% |
| Treatment-naive, CD4 > 340 | 250 | 55% | 64% (54% to 80%) | 30% | 5% |
| Treatment-experienced, CD4 ≤ 340 | 344 | 62% | 74% (65% to 82%) | 24% | 2% |
| Treatment-experienced, CD4 > 340 | 274 | 63% | 73% (64% to 84%) | 24% | 3% |
| All patients | 1054 | 61% | 72% (68% to 78%) | 25% | 3% |


Because the verdict is linear in ρ, it holds on the whole range [0, r] exactly when it holds at
both ends. Where the treated distribution lies above the control one at the patient's value
(F0(y) ≥ F1(y) for a treated patient, and symmetrically for a control), holding at ρ = 0 implies
holding at r, so the whole-range class is the set of patients on the favourable side of the other
arm's median. This is a consequence of the construction, not a finding. The arms cross at the
value of 20 patients, and even there the two sets coincide: 760 patients in the
class, 760 on the favourable side, 0 differences. The upper end r
only splits the other patients between "part" and "nowhere" (3% nowhere in the
primary analysis, 16% with the largest error), so the whole-range share is
71% to 72% under the three measurement-error assumptions. Translating r from the
Pearson scale to the copula scale with the empirical margins moves it by at most
0.024 and the class shares by at most 0.005.

**The lower end decides (F6).** The lower end 0 is an assumption, and it is what sets the
whole-range share. Moving it with r fixed at its primary value (all patients):

| Lower end | Whole range (95% CI) | Part | Nowhere | Whole range, CV 25% |
| --- | --- | --- | --- | --- |
| −0.50 | 66% (62% to 69%) | 31% | 3% | 66% |
| −0.25 | 67% (64% to 72%) | 30% | 3% | 67% |
| 0.00 | 72% (68% to 78%) | 25% | 3% | 72% |
| 0.25 | 82% (74% to 86%) | 15% | 3% | – (some r below it) |
| 0.50 | 89% (83% to 93%) | 8% | 3% | – (some r below it) |


The share of verdicts that hold nowhere stays at 3% for every lower end,
because those verdicts hold only above r. The lower end decides "whole range" against "part"; the
upper end decides "part" against "nowhere".

![F6: lower end of the plausible range and per-patient ranges of the probability of benefit](figures/F6_lower_end_and_intervals.png)

**Per-patient range of the probability of benefit.** The verdict uses the threshold 0.5. The
probability itself is not monotone in ρ, but its exact range over [0, r] is available in closed
form: (a − ρz)/√(1 − ρ²) has a single critical point, ρ = z/a, so the extremes lie at the two ends
or there. Over the primary range the probability moves by a median of 0.14 (10th to
90th percentile: 0.04 to 0.43). For 25% of patients, exactly the
"part" class, the range contains 0.5; for 52% the probability of benefit is at least 0.7
throughout. With the smallest measurement error (r near 1) the median range widens to
0.27.

Three treated patients, chosen by a fixed rule (see `PLAN.md`):

| Example | Subgroup | Change in CD4 | Percentile, own arm / ZDV arm | Rank-preserved effect | 'Benefit more likely than not' holds |
| --- | --- | --- | --- | --- | --- |
| robust | Treatment-naive, CD4 ≤ 340 | +104 | 57 / 83 | +67 | for every ρ |
| intermediate | Treatment-experienced, CD4 ≤ 340 | −37 | 17 / 35 | +40 | only for ρ ≥ 0.41 (50% of [0, r]) |
| fragile | Treatment-experienced, CD4 > 340 | −179 | 7 / 14 | +44 | only for ρ ≥ 0.71 (10% of [0, r]) |


**Rank preservation (ρ = 1)** is a reference point, not an estimate: the plausible range excludes
it. Under it, 98% of the imputed individual effects are positive
(93% to 99.5%), their mean matches the subgroup difference in means to within
0.1 cells/mm³, and the share of patients who benefit in the binary sense reproduces
the Tian–Pearl lower bound to within 0.006. The sign of the rank-preserved effect and
the verdict at ρ = 1 disagree for 4 of 1,054 patients, between sample
points. The distribution is in `figures/A1_rank_preserved_ite.png`.

### Level 3: simulation (F2, F3)

![F2: sample versus nonID uncertainty](figures/F2_sample_vs_nonid.png)

Trials simulated with the estimated event rates and ρ in {0, 0.5, 1} give statistically
indistinguishable estimates (45 Kolmogorov–Smirnov tests, smallest p = 0.10): the
observed data do not depend on ρ. Confidence-interval widths fall with n with log-log slopes of
−0.50 to −0.48; the width U − L has slopes of −0.003 to 0.001. At the real sample size, sampling
uncertainty is still the larger of the two in 1 of the four subgroups.

![F3: error of two guesses of the individual effect](figures/F3_ite_guess_error.png)

With the empirical distributions of the change in CD4 and an invented ρ, the root mean squared
error of the rank-preserved effect is 33 cells/mm³ at ρ = 1, against 51
for the subgroup average; at ρ = 0.8 it is 84 against 91, at ρ = 0.5
126 against 129, and for ρ ≤ −0.1 the subgroup average is
slightly better. Both guesses get the sign of the effect right for 67% of patients at ρ = 0
and 98% at ρ = 1, which is what answering "benefit" for everyone achieves.

### Balance (T1)

| Covariate | Mean, ZDV | Mean, ZDV + ddI | SMD |
| --- | --- | --- | --- |
| age | 35.23 | 35.23 | +0.000 |
| wtkg | 76.06 | 74.87 | -0.089 |
| hemo | 0.08 | 0.08 | +0.013 |
| homo | 0.64 | 0.66 | +0.046 |
| drugs | 0.12 | 0.14 | +0.064 |
| karnof | 95.43 | 95.54 | +0.018 |
| oprior | 0.03 | 0.02 | -0.084 |
| z30 | 0.55 | 0.55 | +0.010 |
| preanti | 374.55 | 379.11 | +0.010 |
| race | 0.29 | 0.26 | -0.064 |
| gender | 0.81 | 0.83 | +0.051 |
| str2 | 0.58 | 0.59 | +0.023 |
| symptom | 0.17 | 0.18 | +0.044 |
| cd40 | 353.20 | 348.72 | -0.037 |
| cd80 | 987.25 | 1004.32 | +0.035 |

## Limitations

- **Selection after randomization.** The trial randomized 2,467 patients (Hammer et al. 1996); the
  public file has 2,139. Neither the UCI page nor the documentation of the R package
  `speff2trial` explains the difference, so randomization may not be intact in the analysed sample.
  The estimated effect is by intention to treat; 37% of patients were off treatment
  before 96 weeks.
- **Small subgroups.** Intervals are wide; subgroup conclusions are illustrative.
- **Plug-in bounds.** The min and max are not smooth, and the percentile bootstrap can undercover
  near their corners; where τ is far from zero, the bootstrap interval of the lower bound on harm
  degenerates to zero. More rigorous estimators exist (Kallus 2022).
- **Outcome at week 20.** A snapshot, not the time-to-event endpoint of the trial; the primary
  definition (CD4 rose) was chosen for its event rate and fixed in `PLAN.md` beforehand.
- **Copula family.** For the binary outcome the Gaussian copula spans the whole identification
  interval. For the continuous outcome it is one family among many; ρc and ρ* measure robustness
  within that family, not against every form of dependence. The threshold 0.5 is a pre-specified
  choice, and results change with it.
- **The plausible range of ρ is a heuristic.** It comes from an additive error model and a
  literature value of the measurement variability; the lower end 0 is an assumption, and it is the
  end that decides which per-patient verdicts hold on the whole range (F6); r bounds a
  Pearson correlation, which is not exactly the copula parameter; and r ranges from
  0.25 to 0.97 depending on the variability assumed.
- **Individual information comes from the copula.** Without it, the bounds on P(benefit | y) for a
  patient are trivial; at ρ = 0 the verdict depends only on the position of y relative to the other
  arm's median, and wherever the arms do not cross the whole-range class is that same statement.
- **"Individual" means within subgroup, given the own outcome.** No other covariate of the patient
  enters the distributions used.
- **Rank preservation is not testable** with these data; the Level 2 point effects hold only under
  it.
- **Regression to the mean in the subgroups.** The change in CD4 and the subgroups both use the
  baseline count, so differences in p0, p1 and variance across CD4 strata are partly mechanical.
- **SUTVA** is assumed, which is reasonable for an individually randomized HIV trial.
- **Two of four arms.** ZDV + zalcitabine and ddI alone are left out.
- **External validity.** A 1990s trial with superseded therapies.
- **Literature check.** The closest papers were read in part; no claim of priority is made.

## Next steps

- Narrower bounds by combining experimental and observational data (Li and Pearl 2022).
- Conformal intervals for the continuous individual effect (Lei and Candès 2021).
- Non-binary outcomes and treatments (Li and Pearl 2024).
- Time-varying treatments and longitudinal data.
- Other copula families, and a plausible range of ρ, above all its lower end, taken from
  cross-over or repeated-measurement data, as in Bodik, Huang and Yu (2025).
- Per-patient bounds that use the patient's own covariates rather than the subgroup only
  (Kallus 2022).
- Application to Brazilian public health data (SUS) with a suitable design.

## Related work

Bounds and probabilities of causation
- Pearl (1999), *Probabilities of causation: three counterfactual interpretations and their identification*, Synthese 121: definitions of PN, PS and PNS.
- Tian and Pearl (2000), *Probabilities of causation: bounds and identification*, Annals of Mathematics and Artificial Intelligence 28: the bounds of Level 1.
- Li and Pearl (2019), *Unit selection based on counterfactual logic*, IJCAI: response types and who to treat.
- Kallus (2022), *What's the harm? Sharp bounds on the fraction negatively affected by treatment*, NeurIPS: bounds with covariates and rigorous inference.
- Dawid and Musio (2022), *Effects of causes and causes of effects*, Annual Review of Statistics and Its Application 9: the "causes of effects" view of individual attribution.
- Bareinboim, Correa, Ibeling and Icard (2022), *On Pearl's hierarchy and the foundations of causal inference*: why layer-3 quantities are not identified by experiments.

Dependence between potential outcomes as a sensitivity parameter (closest to Levels 2 and 3)
- Masten and Poirier (2020), *Inference on breakdown frontiers*, Quantitative Economics 11: breakdown analysis for population conclusions, relaxing rank invariance.
- Wu, Ding, Geng and Liu (2024), *Quantifying individual risk for binary outcomes*, arXiv:2402.10537: bounds and sensitivity analysis for the fraction negatively affected, with the correlation between potential outcomes.
- Chaoge, Han, Liu and Wu (2026), *Probabilities of causation for continuous outcomes: bounds and identification*, arXiv:2605.01883: copula framework with a restricted range of the dependence parameter.
- Bodik, Huang and Yu (2025), *Cross-world assumption and refining prediction intervals for individual treatment effects*, arXiv:2507.12581; Bodik (2026), *Retrospective counterfactual prediction by conditioning on the factual outcome*, arXiv:2603.27320: cross-world correlation bounded by domain knowledge; conditioning on the factual outcome.
- Cai, van Buuren and Vink (2022), *How to relate potential outcomes*, arXiv:2208.12931: individual effects under a specified partial correlation.
- Wu, Li, Zheng, Zeng, Chen, Liu, Guo and Zhang (2025), *Learning counterfactual outcomes under rank preservation*, NeurIPS: the rank preservation assumption of Level 2.
- Heckman, Smith and Clements (1997), Review of Economic Studies 64; Fan and Park (2010), Econometric Theory 26; Ding, Feller and Miratrix (2019), JASA 114: the distribution of treatment effects and its dependence on the joint distribution.

Uncertainty, inference and estimation
- Rahman, Jiang, Hasson and Kocaoglu (2026), *Uncertainty-aware causal decision making via effect bound decomposition*, arXiv:2601.22736: the terms sample uncertainty and nonID uncertainty.
- Imbens and Manski (2004), *Confidence intervals for partially identified parameters*, Econometrica 72.
- Wager and Athey (2018), JASA 113; Athey, Tibshirani and Wager (2019), Annals of Statistics 47: causal and generalized random forests; EconML (PyWhy) for the implementation.
- Lei and Candès (2021), *Conformal inference of counterfactuals and individual treatment effects*, JRSS-B 83.
- VanderWeele and Ding (2017), *Sensitivity analysis in observational research: introducing the E-value*, Annals of Internal Medicine 167: the analogy for a single robustness number.

Data and measurement variability
- Hammer et al. (1996), *A trial comparing nucleoside monotherapy with combination therapy in HIV-infected adults with CD4 cell counts from 200 to 500 per cubic millimeter*, New England Journal of Medicine 335(15), 1081–1090.
- Raboud et al. (1995), Journal of Acquired Immune Deficiency Syndromes and Human Retrovirology 10 Suppl 2, S67–73; Hughes et al. (1994), Journal of Infectious Diseases 169(1), 28–36: within-subject variability of CD4 counts.

## Data citation and license

Data: AIDS Clinical Trials Group Study 175, UCI Machine Learning Repository,
<https://doi.org/10.24432/C5ZG8F>, from Hammer et al. (1996); the UCI page refers licensing to the
original study record (ClinicalTrials.gov NCT00000625). Code: MIT license, see [`LICENSE`](LICENSE). This file is generated from
`report/README.template.md` by `scripts/06_report.py`; edit the template, not this file.
