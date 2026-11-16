"""Level 1 estimates with bootstrap, binary breakdown points and curve data.

Writes CSVs to results/; figures are drawn from those files by 05_figures.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ite_bounds import breakdown, data, level1

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    sample, _ = data.load_analysis_sample(ROOT, config)
    level = config["bootstrap"]["ci_level"]
    candidates = config["measurement_error"]["candidates"]

    rng = np.random.default_rng(config["seed"])
    strata = sample["subgroup"].astype(str) + "/" + sample["T"].astype(str)
    indices = level1.stratified_bootstrap_indices(strata, config["bootstrap"]["n_resamples"], rng)

    table_up = level1.level1_table(sample, "y_up", indices, level)
    table_no_drop = level1.level1_table(sample, "y_no_drop", indices, level)
    table_delta = level1.mean_difference_table(sample, "delta", indices, level)

    p1, p0, labels = level1.binary_rates(sample, "y_up")
    p1_b, p0_b, _ = level1.binary_rates(sample, "y_up", indices)
    ranges, range_boot = breakdown.plausible_range_table(sample, indices, candidates, level)

    # The bootstrap-ready r must reproduce the M1 table exactly.
    m1_table = pd.read_csv(RESULTS / "plausible_rho.csv")
    for candidate in candidates:
        reference = m1_table.loc[m1_table["role"] == candidate["role"], "r_upper"].to_numpy()
        np.testing.assert_allclose(ranges[f"r_{candidate['role']}"], reference, rtol=1e-10)

    table_breakdown = breakdown.binary_breakdown_table(
        p1[0], p0[0], p1_b, p0_b, labels, ranges, range_boot, config["verdict_threshold"], level
    )
    grid = config["rho_grid"]
    rho = np.linspace(grid["start"], grid["stop"], grid["n_points_curves"])
    curves = breakdown.binary_curves(p1[0], p0[0], p1_b, p0_b, labels, rho, level)

    table_up.to_csv(RESULTS / "level1_y_up.csv", index=False)
    table_no_drop.to_csv(RESULTS / "level1_y_no_drop.csv", index=False)
    table_delta.to_csv(RESULTS / "level1_delta.csv", index=False)
    table_breakdown.to_csv(RESULTS / "breakdown_binary.csv", index=False)
    curves.to_csv(RESULTS / "curves_binary.csv", index=False)
    print("wrote results/level1_*.csv, breakdown_binary.csv, curves_binary.csv")


if __name__ == "__main__":
    main()
