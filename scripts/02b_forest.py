"""Level 1: tables T1-T3, heterogeneity test and causal forest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from ite_bounds import data, forest, level1, tables

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


# The forest is fitted in parallel, so sums differ by about 1e-14 between runs;
# writing 10 significant digits keeps the result files identical across runs.


def main() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    sample, _ = data.load_analysis_sample(ROOT, config)
    level = config["bootstrap"]["ci_level"]
    cfg = config["forest"]

    # Tables T1, T2 and T3 as Markdown, built from the CSVs of the earlier steps.
    balance = pd.read_csv(RESULTS / "t1_balance.csv", index_col="covariate")
    (RESULTS / "t1_balance.md").write_text(
        tables.markdown_table(tables.balance_display_table(balance))
    )
    for name, source in (("t2_primary", "level1_y_up"), ("t3_sensitivity", "level1_y_no_drop")):
        display = tables.level1_display_table(pd.read_csv(RESULTS / f"{source}.csv"))
        display.to_csv(RESULTS / f"{name}.csv", index=False)
        (RESULTS / f"{name}.md").write_text(tables.markdown_table(display))

    # Pre-specified heterogeneity criterion: Cochran's Q across the subgroups.
    heterogeneity = {}
    for outcome in ("y_up", "delta"):
        effects = level1.subgroup_effect_se(sample, outcome)
        test = level1.cochran_q(effects["estimate"], effects["se"])
        test["detected"] = bool(test["p_value"] < cfg["heterogeneity_alpha"])
        heterogeneity[outcome] = test
    (RESULTS / "heterogeneity.json").write_text(json.dumps(heterogeneity, indent=2) + "\n")

    covariates = data.baseline_covariates(sample)
    x = sample[covariates]
    patients = sample[["pidnum", "subgroup", "T"]].copy()
    summaries = []
    for outcome, simple_csv, simple_col in (
        ("y_up", "level1_y_up.csv", "tau"),
        ("delta", "level1_delta.csv", "difference"),
    ):
        fitted = forest.fit_causal_forest(
            x,
            sample["T"],
            sample[outcome],
            n_estimators=cfg["n_estimators"],
            min_samples_leaf=cfg["min_samples_leaf"],
            seed=config["seed"],
        )
        effects = forest.patient_effects(fitted, x, level)
        for column in effects:
            patients[f"{outcome}_{column}"] = effects[column].to_numpy()
        summary = forest.subgroup_averages(fitted, x, sample["subgroup"], level)
        simple = pd.read_csv(RESULTS / simple_csv).rename(
            columns={
                simple_col: "simple",
                f"{simple_col}_lo": "simple_lo",
                f"{simple_col}_hi": "simple_hi",
            }
        )
        summary = summary.merge(simple[["subgroup", "simple", "simple_lo", "simple_hi"]])
        # Sanity check: each estimate lies inside the other's interval.
        summary["agree"] = summary["forest_mean"].between(
            summary["simple_lo"], summary["simple_hi"]
        ) & summary["simple"].between(summary["forest_lo"], summary["forest_hi"])
        summary.insert(0, "outcome", outcome)
        summary["patient_effect_sd"] = effects["tau_hat"].std(ddof=1)
        summary["patient_effect_min"] = effects["tau_hat"].min()
        summary["patient_effect_max"] = effects["tau_hat"].max()
        summary["share_ci_excludes_zero"] = (
            (effects["tau_lo"] > 0) | (effects["tau_hi"] < 0)
        ).mean()
        summaries.append(summary)

    patients.to_csv(RESULTS / "forest_patient_effects.csv", index=False, float_format="%.10g")
    forest_summary = pd.concat(summaries, ignore_index=True)
    forest_summary.to_csv(RESULTS / "forest_subgroups.csv", index=False, float_format="%.10g")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(heterogeneity, indent=2))
    print(forest_summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
