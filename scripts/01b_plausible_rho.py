"""M1: plausible range of rho per subgroup, for each candidate measurement-error CV.

Uses second moments of the outcome by subgroup and arm (variances of delta and
mean squares of cd420). It does not compute or compare effects.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from ite_bounds import breakdown, data

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg = config["data"]
    recorded = (ROOT / cfg["raw_sha256_file"]).read_text().split()[0]
    raw = data.load_actg175(ROOT / cfg["raw_csv"], expected_sha256=recorded)
    sample = data.two_arm_sample(raw, cfg["control_arm"], cfg["treated_arm"])
    sample = data.add_outcomes(sample, config["outcomes"]["sensitivity_drop_fraction"])
    sample, _ = data.add_subgroups(
        sample,
        min_cell_per_arm=config["subgroups"]["min_cell_per_arm"],
        n_bins=config["subgroups"]["n_cd4_bins"],
    )

    rows = []
    for candidate in config["measurement_error"]["candidates"]:
        cv = candidate["cv"]
        for subgroup, cell in sample.groupby("subgroup", observed=True):
            rel = {}
            sd_e = {}
            for arm in (0, 1):
                arm_cell = cell.loc[cell["T"] == arm]
                s2e = breakdown.proportional_error_variance(arm_cell["cd420"], cv)
                sd_e[arm] = s2e**0.5
                rel[arm] = float(breakdown.reliability(s2e, arm_cell["delta"].var(ddof=1)))
            rows.append(
                {
                    "role": candidate["role"],
                    "cv": cv,
                    "subgroup": subgroup,
                    "sigma_e_control": sd_e[0],
                    "sigma_e_treated": sd_e[1],
                    "sd_delta_control": cell.loc[cell["T"] == 0, "delta"].std(ddof=1),
                    "sd_delta_treated": cell.loc[cell["T"] == 1, "delta"].std(ddof=1),
                    "reliability_control": rel[0],
                    "reliability_treated": rel[1],
                    "r_upper": breakdown.plausible_rho_upper(rel[1], rel[0]),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "plausible_rho.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
