"""Level 2 on the real data: rank-preserved ITEs and per-patient breakdown points.

Writes CSV/JSON to results/; figures are drawn from those files by 05_figures.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ite_bounds import breakdown, data, level1, level2

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    sample, _ = data.load_analysis_sample(ROOT, config)
    sample = sample.reset_index(drop=True)
    level = config["bootstrap"]["ci_level"]
    candidates = config["measurement_error"]["candidates"]
    roles = [c["role"] for c in candidates]
    primary = roles[0]

    # Same seed and call order as 02_level1.py, hence the same resamples.
    rng = np.random.default_rng(config["seed"])
    strata = sample["subgroup"].astype(str) + "/" + sample["T"].astype(str)
    indices = level1.stratified_bootstrap_indices(strata, config["bootstrap"]["n_resamples"], rng)
    ranges, range_boot = breakdown.plausible_range_table(sample, indices, candidates, level)

    patients = level2.patient_table(sample, ranges, roles)
    patients.insert(1, "pidnum", sample["pidnum"].to_numpy()[patients["row"]])
    shares, rank_summary = level2.level2_tables(sample, indices, ranges, range_boot, roles, level)
    differences = pd.read_csv(RESULTS / "level1_delta.csv")[["subgroup", "difference"]]
    rank_summary = rank_summary.merge(differences, on="subgroup", how="left")

    checks = level2.consistency_checks(patients, primary)
    link = level2.rank_preservation_and_binary_bound(sample)
    scale = level2.copula_scale_ranges(
        sample,
        ranges,
        roles,
        np.random.default_rng([config["seed"], 4]),
        config["level2"]["copula_scale_draws"],
    )
    # Sensitivity: classes when the upper end is moved to the copula scale.
    moved = ranges.copy()
    for role in roles:
        moved[f"r_{role}"] = scale.loc[scale["role"] == role, "rho_copula"].to_numpy()
    moved_patients = level2.patient_table(sample, moved, roles)
    checks["class_shares_all_patients"] = {
        role: {
            "pearson_scale": patients[f"class_{role}"]
            .value_counts(normalize=True)
            .round(4)
            .to_dict(),
            "copula_scale": moved_patients[f"class_{role}"]
            .value_counts(normalize=True)
            .round(4)
            .to_dict(),
        }
        for role in roles
    }
    checks["copula_scale_max_abs_difference"] = float(scale["difference"].abs().max())
    checks["rank_ite_mean_minus_difference_in_means_max_abs"] = float(
        (
            rank_summary.loc[rank_summary["arm"] == "both", "mean_ite_rank"]
            - rank_summary.loc[rank_summary["arm"] == "both", "difference"]
        )
        .abs()
        .max()
    )
    examples = level2.example_patients(patients, primary)

    # Sensitivity to the lower end of the plausible range, and the per-patient range of
    # P(benefit) over [0, r] (both added after M7; see the PLAN.md change log).
    grid_cfg = config["level2"]["lower_end_grid"]
    n_steps = round((grid_cfg["stop"] - grid_cfg["start"]) / grid_cfg["step"])
    lower_grid = np.round(np.linspace(grid_cfg["start"], grid_cfg["stop"], n_steps + 1), 4)
    lower_grid = np.union1d(lower_grid, config["level2"]["lower_end_table"])
    lower_end = level2.lower_end_sensitivity(
        sample, indices, ranges, range_boot, roles, lower_grid, level
    )
    intervals = level2.patient_interval_summary(patients, roles)
    at_zero = lower_end[
        (lower_end["subgroup"] == level1.ALL_PATIENTS)
        & (lower_end["role"] == primary)
        & (lower_end["lower"] == 0.0)
    ].iloc[0]
    pooled_primary = shares[
        (shares["subgroup"] == level1.ALL_PATIENTS)
        & (shares["arm"] == "both")
        & (shares["role"] == primary)
    ].iloc[0]
    if abs(at_zero["share_whole_range"] - pooled_primary["share_whole_range"]) > 1e-12:
        raise RuntimeError("lower-end sensitivity at 0 disagrees with the main classes")

    patients.to_csv(RESULTS / "level2_patients.csv", index=False)
    shares.to_csv(RESULTS / "level2_class_shares.csv", index=False)
    rank_summary.to_csv(RESULTS / "level2_rank_summary.csv", index=False)
    link.to_csv(RESULTS / "level2_binary_link.csv", index=False)
    scale.to_csv(RESULTS / "level2_copula_scale.csv", index=False)
    examples.to_csv(RESULTS / "level2_examples.csv", index=False)
    lower_end.to_csv(RESULTS / "level2_lower_end.csv", index=False)
    intervals.to_csv(RESULTS / "level2_benefit_intervals.csv", index=False)
    (RESULTS / "level2_checks.json").write_text(json.dumps(checks, indent=2) + "\n")

    pd.set_option("display.width", 220)
    print(json.dumps(checks, indent=2))
    show = shares[(shares["role"] == primary)]
    columns = [
        "subgroup",
        "arm",
        "n",
        "share_every_rho",
        "share_whole_range",
        "share_whole_range_lo",
        "share_whole_range_hi",
        "share_part",
        "share_nowhere",
    ]
    print(show[columns].round(3).to_string(index=False))
    print(rank_summary[rank_summary["arm"] == "both"].round(3).to_string(index=False))
    print(link.round(4).to_string(index=False))
    print(scale.round(4).to_string(index=False))
    table_rows = lower_end[
        (lower_end["subgroup"] == level1.ALL_PATIENTS)
        & lower_end["lower"].isin(config["level2"]["lower_end_table"])
    ]
    print(table_rows.round(3).to_string(index=False))
    print(intervals[intervals["subgroup"] == level1.ALL_PATIENTS].round(3).to_string(index=False))
    keep = [
        "example",
        "pidnum",
        "subgroup",
        "delta",
        "own_quantile",
        "other_quantile",
        "counterfactual_rank",
        "ite_rank",
        "rho_star",
        "holds_below_rho_star",
        f"share_{primary}",
        f"class_{primary}",
    ]
    print(examples[keep].to_string(index=False))


if __name__ == "__main__":
    main()
