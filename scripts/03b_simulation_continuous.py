"""Level 3, Part B: continuous simulation calibrated on the empirical margins."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ite_bounds import data, simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    sample, _ = data.load_analysis_sample(ROOT, config)
    labels = [str(c) for c in sample["subgroup"].cat.categories]
    margins = []
    for label in labels:
        cell = sample[sample["subgroup"] == label]
        margins.append(
            (
                cell.loc[cell["T"] == 1, "delta"].to_numpy(dtype=float),
                cell.loc[cell["T"] == 0, "delta"].to_numpy(dtype=float),
            )
        )
    group_probs = sample["subgroup"].value_counts(normalize=True, sort=False).to_numpy()
    grid = config["rho_grid"]
    rho_values = np.round(np.linspace(grid["start"], grid["stop"], grid["n_points"]), 10)

    runs = simulate.run_continuous_simulation(
        margins,
        group_probs,
        labels,
        n=len(sample),
        rho_values=rho_values,
        n_repetitions=config["simulation"]["n_repetitions"],
        seed=config["seed"],
    )
    summary = simulate.summarize_continuous_simulation(runs)

    # Reference: what Gaussian margins with the same standard deviations would give.
    reference = []
    for label, (y_t, y_c) in zip(labels, margins, strict=True):
        mse = simulate.gaussian_mse(rho_values, y_t.std(ddof=1), y_c.std(ddof=1))
        for method, values in mse.items():
            reference.append(
                pd.DataFrame(
                    {
                        "subgroup": label,
                        "method": method,
                        "rho": rho_values,
                        "gaussian_rmse": np.sqrt(values),
                    }
                )
            )
    summary = summary.merge(pd.concat(reference), on=["subgroup", "method", "rho"], how="left")

    pooled = summary[summary["subgroup"] == simulate.ALL_PATIENTS].pivot(
        index="rho", columns="method", values=["rmse", "sign_correct"]
    )
    rank_m, cate_m = simulate.METHODS
    gap = pooled["rmse"][cate_m] - pooled["rmse"][rank_m]
    checks = {
        "n": int(len(sample)),
        "n_repetitions": int(config["simulation"]["n_repetitions"]),
        "rmse_at_rho_1": {m: float(pooled["rmse"][m].loc[1.0]) for m in simulate.METHODS},
        "rmse_at_rho_0": {m: float(pooled["rmse"][m].loc[0.0]) for m in simulate.METHODS},
        "rmse_at_rho_minus_1": {m: float(pooled["rmse"][m].loc[-1.0]) for m in simulate.METHODS},
        "sign_correct_at_rho_1": {
            m: float(pooled["sign_correct"][m].loc[1.0]) for m in simulate.METHODS
        },
        "sign_correct_at_rho_0": {
            m: float(pooled["sign_correct"][m].loc[0.0]) for m in simulate.METHODS
        },
        "largest_rho_where_cate_guess_has_lower_rmse": float(gap[gap < 0].index.max())
        if (gap < 0).any()
        else None,
        "smallest_rho_where_rank_has_lower_rmse": float(gap[gap > 0].index.min())
        if (gap > 0).any()
        else None,
        "rank_rmse_is_decreasing_in_rho": bool(np.all(np.diff(pooled["rmse"][rank_m]) < 0)),
        "cate_rmse_min_over_rho": float(pooled["rmse"][cate_m].min()),
    }

    runs.to_csv(RESULTS / "sim_continuous_runs.csv", index=False)
    summary.to_csv(RESULTS / "sim_continuous_summary.csv", index=False)
    (RESULTS / "sim_continuous_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    pd.set_option("display.width", 200)
    print(json.dumps(checks, indent=2))
    print(pooled.round(3).to_string())


if __name__ == "__main__":
    main()
