"""M1: download ACTG 175, run the design checks and write T1.

Only baseline quantities and POOLED outcome summaries are produced here.
Nothing in this script compares outcomes between arms.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from ite_bounds import data

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg = config["data"]
    csv_path = ROOT / cfg["raw_csv"]
    sha_path = ROOT / cfg["raw_sha256_file"]
    RESULTS.mkdir(exist_ok=True)

    recorded = sha_path.read_text().split()[0] if sha_path.exists() else None
    if not csv_path.exists():
        data.download_actg175(csv_path, uci_id=cfg["uci_id"])
    digest = data.sha256_of_file(csv_path)
    if recorded is None:
        sha_path.write_text(f"{digest}  {csv_path.name}\n")
    raw = data.load_actg175(csv_path, expected_sha256=recorded or digest)

    sample = data.two_arm_sample(raw, cfg["control_arm"], cfg["treated_arm"])
    sample = data.add_outcomes(sample, config["outcomes"]["sensitivity_drop_fraction"])
    sample, subgroup_info = data.add_subgroups(
        sample,
        min_cell_per_arm=config["subgroups"]["min_cell_per_arm"],
        n_bins=config["subgroups"]["n_cd4_bins"],
    )
    covariates = data.baseline_covariates(sample)

    missing = data.missing_by_arm(sample)
    balance = data.balance_table(sample, covariates)
    sizes = data.subgroup_sizes(sample)

    # Pooled over both arms on purpose: outcome definitions are fixed in PLAN.md
    # before any between-arm comparison is made.
    pooled = pd.DataFrame(
        {
            "outcome": ["y_up (delta > 0)", "y_no_drop (cd420 >= 0.5 * cd40)"],
            "pooled_event_rate": [sample["y_up"].mean(), sample["y_no_drop"].mean()],
            "n": [len(sample), len(sample)],
        }
    )
    checks = {
        "sha256": digest,
        "n_rows_raw": int(len(raw)),
        "n_per_arm_raw": {
            str(k): int(v) for k, v in raw["trt"].value_counts().sort_index().items()
        },
        "n_two_arm_sample": int(len(sample)),
        "n_treated": int(sample["T"].sum()),
        "n_control": int((sample["T"] == 0).sum()),
        "treated_share": float(sample["T"].mean()),
        "total_missing_values": int(missing.to_numpy().sum()),
        "constant_columns_two_arm": [c for c in raw.columns if sample[c].nunique() == 1],
        "covariates_used": covariates,
        "max_abs_smd": float(balance["smd"].abs().max()),
        "off_treatment_share_pooled": float(sample["offtrt"].mean()),
        "delta_equal_zero_pooled": int((sample["delta"] == 0).sum()),
        "delta_pooled_mean": float(sample["delta"].mean()),
        "delta_pooled_sd": float(sample["delta"].std(ddof=1)),
        "cd40_pooled_mean": float(sample["cd40"].mean()),
        "cd420_pooled_mean": float(sample["cd420"].mean()),
        "subgroups": subgroup_info,
    }

    balance.to_csv(RESULTS / "t1_balance.csv")
    missing.to_csv(RESULTS / "missing_by_arm.csv")
    sizes.to_csv(RESULTS / "subgroup_sizes.csv")
    pooled.to_csv(RESULTS / "pooled_event_rates.csv", index=False)
    (RESULTS / "data_checks.json").write_text(json.dumps(checks, indent=2) + "\n")

    pd.set_option("display.width", 160)
    print(json.dumps(checks, indent=2))
    print("\nT1. Balance (means by arm and SMD)\n", balance.round(3))
    print("\nSubgroup sizes\n", sizes)
    print("\nPooled event rates (both arms together)\n", pooled.round(4))


if __name__ == "__main__":
    main()
