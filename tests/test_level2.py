"""Level 2 tables on a small synthetic trial, and Part B of the simulation."""

import numpy as np
import pandas as pd
import pytest

from ite_bounds import breakdown, level1, level2, simulate

ROLES = ["primary", "sensitivity_high"]


def toy_trial(seed: int = 0, n_per_cell: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for label, shift in (("a", 60.0), ("b", 20.0)):
        for t in (0, 1):
            delta = np.round(rng.normal(shift * t, 100 + 40 * t, n_per_cell))
            rows.append(pd.DataFrame({"subgroup": label, "T": t, "delta": delta}))
    frame = pd.concat(rows, ignore_index=True)
    frame["subgroup"] = pd.Categorical(frame["subgroup"], categories=["a", "b"], ordered=True)
    return frame.sample(frac=1.0, random_state=1).reset_index(drop=True)


def toy_ranges() -> pd.DataFrame:
    return pd.DataFrame(
        {"subgroup": ["a", "b"], "r_primary": [0.8, 0.75], "r_sensitivity_high": [0.4, 0.3]}
    )


def test_patient_table_rows_and_classes():
    frame, ranges = toy_trial(), toy_ranges()
    patients = level2.patient_table(frame, ranges, ROLES)
    assert len(patients) == len(frame)
    np.testing.assert_array_equal(patients["row"], np.arange(len(frame)))
    np.testing.assert_array_equal(patients["delta"], frame["delta"])
    np.testing.assert_array_equal(patients["treated"], frame["T"].astype(bool))
    # Classes follow from the share; "every rho" implies the whole range.
    for role in ROLES:
        share = patients[f"share_{role}"]
        assert share.between(0, 1).all()
        assert (patients.loc[share == 1, f"class_{role}"] == "whole range").all()
        assert (patients.loc[patients["every_rho"], f"class_{role}"] == "whole range").all()
        assert (patients.loc[patients["no_rho"], f"class_{role}"] == "nowhere").all()
    # A smaller plausible range can only make "whole range" more common.
    assert (patients["class_sensitivity_high"] == "whole range").sum() >= (
        patients["class_primary"] == "whole range"
    ).sum()


def test_patient_shares_match_a_direct_evaluation_of_the_probability():
    frame, ranges = toy_trial(), toy_ranges()
    patients = level2.patient_table(frame, ranges, ROLES)
    r = patients["subgroup"].map({"a": 0.8, "b": 0.75}).to_numpy()
    grid = np.linspace(0.0, 1.0, 2001)
    rho = grid[None, :] * r[:, None]
    prob = breakdown.benefit_probability(
        patients["own"].to_numpy()[:, None],
        patients["other"].to_numpy()[:, None],
        rho,
        patients["treated"].to_numpy()[:, None],
    )
    np.testing.assert_allclose(patients["share_primary"], (prob >= 0.5).mean(axis=1), atol=2e-3)


def test_level2_tables_are_consistent_with_the_patient_table():
    frame, ranges = toy_trial(), toy_ranges()
    rng = np.random.default_rng(3)
    strata = frame["subgroup"].astype(str) + "/" + frame["T"].astype(str)
    indices = level1.stratified_bootstrap_indices(strata, 40, rng)
    range_boot = {
        "primary": np.tile([0.8, 0.75], (40, 1)),
        "sensitivity_high": np.tile([0.4, 0.3], (40, 1)),
    }
    shares, summary = level2.level2_tables(frame, indices, ranges, range_boot, ROLES)
    patients = level2.patient_table(frame, ranges, ROLES)

    row = shares[(shares.subgroup == "a") & (shares.arm == "treated") & (shares.role == "primary")]
    block = patients[(patients.subgroup == "a") & patients.treated]
    assert row["share_whole_range"].item() == pytest.approx(
        (block["class_primary"] == "whole range").mean()
    )
    assert row["share_every_rho"].item() == pytest.approx(block["every_rho"].mean())

    pooled = shares[
        (shares.subgroup == level1.ALL_PATIENTS)
        & (shares.arm == "both")
        & (shares.role == "primary")
    ]
    for name, label in (("whole_range", "whole range"), ("part", "part"), ("nowhere", "nowhere")):
        assert pooled[f"share_{name}"].item() == pytest.approx(
            (patients["class_primary"] == label).mean()
        )
    total = shares["share_whole_range"] + shares["share_part"] + shares["share_nowhere"]
    np.testing.assert_allclose(total, 1.0)
    assert (shares["share_whole_range_lo"] <= shares["share_whole_range_hi"]).all()

    both = summary[(summary.subgroup == "a") & (summary.arm == "both")]
    assert both["mean_ite_rank"].item() == pytest.approx(
        patients.loc[patients.subgroup == "a", "ite_rank"].mean()
    )
    # Under rank preservation the mean ITE is close to the difference in means.
    cell = frame[frame.subgroup == "a"]
    difference = cell.loc[cell["T"] == 1, "delta"].mean() - cell.loc[cell["T"] == 0, "delta"].mean()
    assert both["mean_ite_rank"].item() == pytest.approx(difference, abs=5.0)


def test_consistency_checks_and_binary_link():
    frame, ranges = toy_trial(), toy_ranges()
    patients = level2.patient_table(frame, ranges, ROLES)
    checks = level2.consistency_checks(patients, "primary")
    assert checks["n_patients"] == len(frame)
    # A whole-range verdict needs the verdict at rho = 0, i.e. the favourable side.
    assert checks["whole_range_but_not_favourable_side"] == 0
    link = level2.rank_preservation_and_binary_bound(frame)
    np.testing.assert_allclose(link["benefit_share_rank_both"], link["pns_lower_bound"], atol=0.02)


def test_example_patients_follow_the_rule():
    frame, ranges = toy_trial(), toy_ranges()
    patients = level2.patient_table(frame, ranges, ROLES)
    examples = level2.example_patients(patients, "primary").set_index("example")
    assert examples["treated"].all()
    assert bool(examples.loc["robust", "every_rho"])
    assert abs(examples.loc["intermediate", "share_primary"] - 0.5) < 0.1
    assert abs(examples.loc["fragile", "share_primary"] - 0.1) < 0.1


def test_copula_scale_ranges_close_to_pearson_for_near_gaussian_margins():
    frame, ranges = toy_trial(n_per_cell=400), toy_ranges()
    table = level2.copula_scale_ranges(frame, ranges, ROLES, np.random.default_rng(0), 100_000)
    assert len(table) == 4
    assert table["difference"].abs().max() < 0.03
    assert (table["max_pearson_at_rho_1"] > 0.97).all()


# --- Part B ---------------------------------------------------------------


def gaussian_margins(sd1: float, sd0: float, size: int = 4001):
    # Exact normal quantiles, so the margins are Gaussian without sampling noise.
    from scipy.stats import norm

    q = (np.arange(size) + 0.5) / size
    return [(20 + sd1 * norm.ppf(q), sd0 * norm.ppf(q))]


def test_simulated_margins_do_not_depend_on_rho():
    margins = gaussian_margins(130.0, 90.0)
    means = []
    for rho in (-1.0, 0.0, 1.0):
        trial = simulate.simulate_continuous_trial(
            200_000, [1.0], margins, rho, np.random.default_rng(1)
        )
        means.append([trial["y1"].mean(), trial["y0"].mean(), trial["y1"].std(), trial["y0"].std()])
        assert np.corrcoef(trial["y1"], trial["y0"])[0, 1] == pytest.approx(rho, abs=0.01)
    np.testing.assert_allclose(means[0], means[1], atol=1.0)
    np.testing.assert_allclose(means[2], means[1], atol=1.0)


@pytest.mark.parametrize("rho", [-0.5, 0.0, 0.6, 1.0])
def test_part_b_matches_the_gaussian_formulas(rho):
    sd1, sd0 = 130.0, 90.0
    runs = simulate.run_continuous_simulation(
        gaussian_margins(sd1, sd0),
        [1.0],
        ["g"],
        n=20_000,
        rho_values=[rho],
        n_repetitions=4,
        seed=7,
    )
    summary = simulate.summarize_continuous_simulation(runs)
    summary = summary[summary["subgroup"] == "g"].set_index("method")
    expected = simulate.gaussian_mse(rho, sd1, sd0)
    for method in simulate.METHODS:
        assert summary.loc[method, "mse"] == pytest.approx(expected[method], rel=0.05, abs=150.0)
    gap = summary.loc[simulate.METHODS[1], "mse"] - summary.loc[simulate.METHODS[0], "mse"]
    assert gap == pytest.approx(rho * (sd1 - sd0) ** 2, abs=400.0)


def test_rank_preservation_has_only_sampling_error_at_rho_one():
    runs = simulate.run_continuous_simulation(
        gaussian_margins(130.0, 90.0),
        [1.0],
        ["g"],
        n=20_000,
        rho_values=[1.0],
        n_repetitions=2,
        seed=7,
    )
    by_method = runs[runs["subgroup"] == "g"].groupby("method")["mse"].mean()
    assert np.sqrt(by_method[simulate.METHODS[0]]) < 8.0
    assert np.sqrt(by_method[simulate.METHODS[1]]) == pytest.approx(40.0, rel=0.1)


def test_part_b_is_reproducible():
    kwargs = dict(n=500, rho_values=[0.3], n_repetitions=2, seed=5)
    margins = gaussian_margins(100.0, 80.0, 201)
    a = simulate.run_continuous_simulation(margins, [1.0], ["g"], **kwargs)
    b = simulate.run_continuous_simulation(margins, [1.0], ["g"], **kwargs)
    pd.testing.assert_frame_equal(a, b)
