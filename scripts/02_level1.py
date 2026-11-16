"""M2: Level 1 estimates with bootstrap, binary breakdown points and curve data.

Writes CSVs to results/; figures are drawn from those files by 05_figures.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ite_bounds import breakdown, copula, data, level1

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _sample_variance(mean: np.ndarray, mean_sq: np.ndarray, n: np.ndarray) -> np.ndarray:
    return (mean_sq - mean**2) * n / (n - 1.0)


def plausible_range(sample: pd.DataFrame, indices: np.ndarray, config: dict) -> pd.DataFrame:
    """r per subgroup for each measurement-error CV, with bootstrap intervals."""
    codes = sample["subgroup"].cat.codes.to_numpy()
    labels = [str(c) for c in sample["subgroup"].cat.categories]
    t = sample["T"].to_numpy()
    n1 = np.array([np.sum((codes == g) & (t == 1)) for g in range(len(labels))])
    n0 = np.array([np.sum((codes == g) & (t == 0)) for g in range(len(labels))])
    delta = sample["delta"].to_numpy(dtype=float)
    count = sample["cd420"].to_numpy(dtype=float)
    level = config["bootstrap"]["ci_level"]

    def r_for(idx: np.ndarray | None, cv: float) -> np.ndarray:
        m1, m0 = level1.arm_means(delta, t, codes, len(labels), idx)
        s1, s0 = level1.arm_means(delta**2, t, codes, len(labels), idx)
        c1, c0 = level1.arm_means(count**2, t, codes, len(labels), idx)
        return breakdown.plausible_rho_upper_from_moments(
            _sample_variance(m1, s1, n1), _sample_variance(m0, s0, n0), c1, c0, cv
        )

    out = pd.DataFrame({"subgroup": labels})
    for candidate in config["measurement_error"]["candidates"]:
        role, cv = candidate["role"], candidate["cv"]
        point = r_for(None, cv)[0]
        if np.any(np.isnan(point)):
            raise RuntimeError(f"negative reliability for CV {cv}: stop and report")
        boot = r_for(indices, cv)
        out[f"r_{role}"] = point
        out[f"r_{role}_lo"] = np.nanquantile(boot, (1 - level) / 2, axis=0)
        out[f"r_{role}_hi"] = np.nanquantile(boot, 1 - (1 - level) / 2, axis=0)
        out[f"r_{role}_boot_invalid_share"] = np.isnan(boot).mean(axis=0)
        out.attrs[role] = boot
    return out


def binary_breakdown(
    p1: np.ndarray,
    p0: np.ndarray,
    p1_b: np.ndarray,
    p0_b: np.ndarray,
    labels: list[str],
    ranges: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """rho_c for PN and PS per subgroup, classified against the plausible range."""
    level = config["bootstrap"]["ci_level"]
    threshold = config["verdict_threshold"]
    out = pd.DataFrame({"subgroup": labels, "p1": p1, "p0": p0})
    n_sub = len(ranges)
    for kind, curve in (("pn", breakdown.pn_rho), ("ps", breakdown.ps_rho)):
        point = breakdown.rho_threshold(p1, p0, kind, threshold)
        boot = breakdown.rho_threshold(p1_b, p0_b, kind, threshold)
        out[f"{kind}_at_rho_minus1"] = curve(p1, p0, -1.0)
        out[f"{kind}_at_rho_0"] = curve(p1, p0, 0.0)
        out[f"{kind}_at_rho_1"] = curve(p1, p0, 1.0)
        out[f"{kind}_rho_c"] = point
        out[f"{kind}_rho_c_lo"] = np.nanquantile(boot, (1 - level) / 2, axis=0)
        out[f"{kind}_rho_c_hi"] = np.nanquantile(boot, 1 - (1 - level) / 2, axis=0)
        out[f"{kind}_boot_share_every_rho"] = (boot == 1.0).mean(axis=0)
        out[f"{kind}_boot_share_no_rho"] = np.isnan(boot).mean(axis=0)
        for candidate in config["measurement_error"]["candidates"]:
            role = candidate["role"]
            r_point = ranges[f"r_{role}"].to_numpy()
            classes = np.full(len(labels), "", dtype=object)
            classes[:n_sub] = breakdown.classify_against_range(point[:n_sub], r_point)
            out[f"{kind}_class_{role}"] = classes
            # Sampling uncertainty of the classification: rho_c and r both resampled.
            boot_classes = breakdown.classify_against_range(boot[:, :n_sub], ranges.attrs[role])
            for name in ("whole range", "part", "nowhere"):
                share = np.full(len(labels), np.nan)
                share[:n_sub] = (boot_classes == name).mean(axis=0)
                out[f"{kind}_boot_share_{name.replace(' ', '_')}_{role}"] = share
    for candidate in config["measurement_error"]["candidates"]:
        role = candidate["role"]
        for suffix in ("", "_lo", "_hi"):
            column = np.full(len(labels), np.nan)
            column[:n_sub] = ranges[f"r_{role}{suffix}"].to_numpy()
            out[f"r_{role}{suffix}"] = column
    return out


def curve_data(
    p1: np.ndarray,
    p0: np.ndarray,
    p1_b: np.ndarray,
    p0_b: np.ndarray,
    labels: list[str],
    config: dict,
) -> pd.DataFrame:
    """Analytic PNS, PN and PS curves in rho with pointwise bootstrap bands."""
    grid = config["rho_grid"]
    rho = np.linspace(grid["start"], grid["stop"], grid["n_points_curves"])
    level = config["bootstrap"]["ci_level"]
    curves = {"pns": copula.pns_rho, "pn": breakdown.pn_rho, "ps": breakdown.ps_rho}
    frames = []
    for g, label in enumerate(labels):
        block = pd.DataFrame({"subgroup": label, "rho": rho})
        for name, curve in curves.items():
            block[name] = curve(p1[g], p0[g], rho)
            boot = curve(p1_b[:, g][:, None], p0_b[:, g][:, None], rho[None, :])
            block[f"{name}_lo"], block[f"{name}_hi"] = level1.percentile_interval(boot, level)
        frames.append(block)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    sample, _ = data.load_analysis_sample(ROOT, config)
    level = config["bootstrap"]["ci_level"]

    rng = np.random.default_rng(config["seed"])
    strata = sample["subgroup"].astype(str) + "/" + sample["T"].astype(str)
    indices = level1.stratified_bootstrap_indices(strata, config["bootstrap"]["n_resamples"], rng)

    table_up = level1.level1_table(sample, "y_up", indices, level)
    table_no_drop = level1.level1_table(sample, "y_no_drop", indices, level)
    table_delta = level1.mean_difference_table(sample, "delta", indices, level)

    p1, p0, labels = level1.binary_rates(sample, "y_up")
    p1_b, p0_b, _ = level1.binary_rates(sample, "y_up", indices)
    ranges = plausible_range(sample, indices, config)

    # The bootstrap-ready r must reproduce the M1 table exactly.
    m1_table = pd.read_csv(RESULTS / "plausible_rho.csv")
    for candidate in config["measurement_error"]["candidates"]:
        reference = m1_table.loc[m1_table["role"] == candidate["role"], "r_upper"].to_numpy()
        np.testing.assert_allclose(ranges[f"r_{candidate['role']}"], reference, rtol=1e-10)

    table_breakdown = binary_breakdown(p1[0], p0[0], p1_b, p0_b, labels, ranges, config)
    curves = curve_data(p1[0], p0[0], p1_b, p0_b, labels, config)

    table_up.to_csv(RESULTS / "level1_y_up.csv", index=False)
    table_no_drop.to_csv(RESULTS / "level1_y_no_drop.csv", index=False)
    table_delta.to_csv(RESULTS / "level1_delta.csv", index=False)
    table_breakdown.to_csv(RESULTS / "breakdown_binary.csv", index=False)
    curves.to_csv(RESULTS / "curves_binary.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    show = ["subgroup", "n_control", "n_treated", "p1", "p0", "tau", "tau_lo", "tau_hi"]
    bounds_cols = ["pns_lower", "pns_upper", "pns_conservative_lo", "pns_conservative_hi"]
    print(
        "Primary outcome y_up\n", table_up[show + ["near_corner"]].round(3).to_string(index=False)
    )
    print(
        table_up[["subgroup", *bounds_cols, "harm_lower", "harm_upper", "width"]]
        .round(3)
        .to_string(index=False)
    )
    print(
        "\nSensitivity outcome y_no_drop\n",
        table_no_drop[show + ["pns_lower", "pns_upper", "width"]].round(3).to_string(index=False),
    )
    print("\nContinuous outcome delta (cells/mm^3)\n", table_delta.round(1).to_string(index=False))
    keep = [
        "subgroup",
        "pn_at_rho_0",
        "pn_at_rho_1",
        "pn_rho_c",
        "pn_rho_c_lo",
        "pn_rho_c_hi",
        "ps_at_rho_0",
        "ps_at_rho_1",
        "ps_rho_c",
        "ps_rho_c_lo",
        "ps_rho_c_hi",
        "r_primary",
        "pn_class_primary",
        "ps_class_primary",
    ]
    print("\nBinary breakdown points\n", table_breakdown[keep].round(3).to_string(index=False))
    other = [
        "subgroup",
        "r_sensitivity_low",
        "pn_class_sensitivity_low",
        "ps_class_sensitivity_low",
        "r_sensitivity_high",
        "pn_class_sensitivity_high",
        "ps_class_sensitivity_high",
        "pn_boot_share_whole_range_primary",
        "pn_boot_share_part_primary",
        "ps_boot_share_whole_range_primary",
        "ps_boot_share_part_primary",
    ]
    print(table_breakdown[other].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
