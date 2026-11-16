"""Level 3, Part A: binary simulation calibrated on the Level 1 margins."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

from ite_bounds import data, level1, simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def checks_from(runs: pd.DataFrame, summary: pd.DataFrame, grid: pd.DataFrame) -> dict:
    """The verifications listed in the plan, as numbers."""
    z = (summary["tau_bias"] / summary["tau_bias_mc_se"]).abs()
    rhos = sorted(runs["rho"].unique())
    ks_p = []
    for (_, _), block in runs.groupby(["n", "subgroup"]):
        first = block[block["rho"] == rhos[0]]
        last = block[block["rho"] == rhos[-1]]
        for column in ("tau_hat", "pns_lower_hat", "pns_upper_hat"):
            ks_p.append(ks_2samp(first[column], last[column]).pvalue)
    pooled = summary.groupby(["subgroup", "n"])[
        ["ci_width_lower", "ci_width_upper", "width_mean", "true_width"]
    ].mean()
    sizes = sorted(runs["n"].unique())
    slopes = {}
    for column in ("ci_width_lower", "ci_width_upper", "width_mean"):
        wide = pooled[column].unstack("n")
        slopes[column] = (
            (np.log(wide[sizes[-1]] / wide[sizes[0]]) / np.log(sizes[-1] / sizes[0]))
            .round(3)
            .to_dict()
        )
    inside = (grid["pns"] >= grid["pns_lower"] - 1e-12) & (grid["pns"] <= grid["pns_upper"] + 1e-12)
    ends = grid[grid["rho"].abs() == 1.0]
    at_bound = np.where(ends["rho"] == 1.0, ends["pns_lower"], ends["pns_upper"])
    return {
        "tau_bias_max_abs": float(summary["tau_bias"].abs().max()),
        "tau_bias_max_abs_z": float(z.max()),
        "tau_bias_share_within_2_mc_se": float((z < 2).mean()),
        "ks_tests_first_vs_last_rho": {
            "n_tests": len(ks_p),
            "min_p_value": float(np.min(ks_p)),
            "share_below_0.05": float(np.mean(np.array(ks_p) < 0.05)),
        },
        "true_pns_inside_bounds_on_grid": bool(inside.all()),
        "true_pns_equals_bound_at_rho_pm1_max_abs_diff": float(
            np.abs(ends["pns"] - at_bound).max()
        ),
        "loglog_slope_in_n": slopes,
        "width_estimate_minus_truth_max_abs": float(
            (summary["width_mean"] - summary["true_width"]).abs().max()
        ),
    }


def main() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    sample, _ = data.load_analysis_sample(ROOT, config)
    sim = config["simulation"]

    p1, p0, labels = level1.binary_rates(sample, "y_up")
    labels = labels[:-1]
    p1, p0 = p1[0, :-1], p0[0, :-1]
    group_probs = sample["subgroup"].value_counts(normalize=True, sort=False).to_numpy()

    runs = simulate.run_binary_simulation(
        p1,
        p0,
        group_probs,
        labels,
        n_real=len(sample),
        multipliers=sim["sample_size_multipliers"],
        rho_values=sim["rho_values_binary"],
        n_repetitions=sim["n_repetitions"],
        n_resamples=config["bootstrap"]["n_resamples"],
        level=config["bootstrap"]["ci_level"],
        seed=config["seed"],
    )
    summary = simulate.summarize_binary_simulation(runs)
    grid_cfg = config["rho_grid"]
    rho_grid = np.round(np.linspace(grid_cfg["start"], grid_cfg["stop"], grid_cfg["n_points"]), 10)
    grid = simulate.pns_truth_grid(p1, p0, labels, rho_grid)
    checks = checks_from(runs, summary, grid)
    # Extended unbiasedness check: the main run's streams at the real n, continued.
    bias = simulate.tau_bias_check(
        p1,
        p0,
        group_probs,
        n=len(sample),
        rho_values=sim["rho_values_binary"],
        n_repetitions=sim["n_repetitions_bias_check"],
        seed=config["seed"],
    )
    checks["tau_bias_extended_check"] = bias.round(5).to_dict(orient="records")

    runs.to_csv(RESULTS / "sim_binary_runs.csv", index=False)
    summary.to_csv(RESULTS / "sim_binary_summary.csv", index=False)
    grid.to_csv(RESULTS / "pns_truth_grid.csv", index=False)
    (RESULTS / "sim_binary_checks.json").write_text(json.dumps(checks, indent=2) + "\n")

    pd.set_option("display.width", 200)
    print(json.dumps(checks, indent=2))
    show = summary[summary["subgroup"] == simulate.ALL_PATIENTS]
    columns = [
        "n",
        "rho",
        "tau_mean",
        "true_tau",
        "lower_mean",
        "upper_mean",
        "lower_sd",
        "upper_sd",
        "ci_width_lower",
        "ci_width_upper",
        "width_mean",
        "true_pns",
    ]
    print(show[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
