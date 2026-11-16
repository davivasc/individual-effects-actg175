"""Level 1 estimation and the stratified bootstrap."""

import numpy as np
import pandas as pd
import pytest

from ite_bounds import level1


def _toy(n_per_cell: int = 200, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for subgroup, (p1, p0) in {"a": (0.7, 0.4), "b": (0.5, 0.5)}.items():
        for t, p in ((1, p1), (0, p0)):
            y = rng.random(n_per_cell) < p
            rows.append(pd.DataFrame({"subgroup": subgroup, "T": t, "y": y.astype(int)}))
    frame = pd.concat(rows, ignore_index=True)
    frame["subgroup"] = pd.Categorical(frame["subgroup"], categories=["a", "b"], ordered=True)
    frame["x"] = rng.normal(size=len(frame)) + frame["T"]
    return frame.sample(frac=1.0, random_state=0).reset_index(drop=True)


def test_bootstrap_indices_stay_within_strata():
    frame = _toy()
    strata = frame["subgroup"].astype(str) + "/" + frame["T"].astype(str)
    idx = level1.stratified_bootstrap_indices(strata, 50, np.random.default_rng(0))
    assert idx.shape == (50, len(frame))
    original = strata.to_numpy()
    assert np.all(original[idx] == original[None, :])


def test_point_estimates_match_groupby():
    frame = _toy()
    p1, p0, labels = level1.binary_rates(frame, "y")
    expected = frame.groupby(["subgroup", "T"], observed=True)["y"].mean().unstack()
    np.testing.assert_allclose(p1[0, :2], expected[1].to_numpy())
    np.testing.assert_allclose(p0[0, :2], expected[0].to_numpy())
    assert labels[-1] == level1.ALL_PATIENTS
    assert p1[0, -1] == pytest.approx(frame.loc[frame["T"] == 1, "y"].mean())


def test_table_intervals_contain_estimates_and_flag_the_corner():
    frame = _toy()
    strata = frame["subgroup"].astype(str) + "/" + frame["T"].astype(str)
    idx = level1.stratified_bootstrap_indices(strata, 400, np.random.default_rng(0))
    table = level1.level1_table(frame, "y", idx).set_index("subgroup")
    for name in ("p1", "p0", "tau", "pns_lower", "pns_upper"):
        assert (table[f"{name}_lo"] <= table[name] + 1e-12).all()
        assert (table[name] <= table[f"{name}_hi"] + 1e-12).all()
    # Subgroup "b" has no true effect: tau's interval covers zero, a corner.
    assert bool(table.loc["b", "near_corner"])
    np.testing.assert_allclose(table["pns_lower"] - table["harm_lower"], table["tau"], atol=1e-12)
    np.testing.assert_allclose(table["pns_upper"] - table["pns_lower"], table["width"], atol=1e-12)


def test_bootstrap_standard_error_matches_the_binomial_formula():
    frame = _toy(n_per_cell=400)
    strata = frame["subgroup"].astype(str) + "/" + frame["T"].astype(str)
    idx = level1.stratified_bootstrap_indices(strata, 2000, np.random.default_rng(5))
    p1_b, _, _ = level1.binary_rates(frame, "y", idx)
    p1, _, _ = level1.binary_rates(frame, "y")
    analytic = np.sqrt(p1[0, 0] * (1 - p1[0, 0]) / 400)
    assert p1_b[:, 0].std() == pytest.approx(analytic, rel=0.08)


def test_mean_difference_table():
    frame = _toy()
    strata = frame["subgroup"].astype(str) + "/" + frame["T"].astype(str)
    idx = level1.stratified_bootstrap_indices(strata, 200, np.random.default_rng(0))
    table = level1.mean_difference_table(frame, "x", idx).set_index("subgroup")
    expected = frame.loc[frame["T"] == 1, "x"].mean() - frame.loc[frame["T"] == 0, "x"].mean()
    assert table.loc[level1.ALL_PATIENTS, "difference"] == pytest.approx(expected)
    assert table.loc[level1.ALL_PATIENTS, "difference_lo"] < expected
