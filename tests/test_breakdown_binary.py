"""PN, PS and the binary breakdown point rho_c."""

import numpy as np
import pandas as pd
import pytest

from ite_bounds import bounds, breakdown, level1

MARGINS = [(0.6, 0.5), (0.7, 0.4), (0.55, 0.3), (0.3, 0.7), (0.9, 0.2), (0.5, 0.5)]


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_endpoints_match_the_tian_pearl_bounds(p1, p0):
    assert breakdown.pn_rho(p1, p0, 1.0) == pytest.approx(max(0, p1 - p0) / p1)
    assert breakdown.pn_rho(p1, p0, -1.0) == pytest.approx(min(1, (1 - p0) / p1))
    assert breakdown.ps_rho(p1, p0, 1.0) == pytest.approx(max(0, p1 - p0) / (1 - p0))
    assert breakdown.ps_rho(p1, p0, -1.0) == pytest.approx(min(1, p1 / (1 - p0)))
    pn_lower, pn_upper = bounds.pn_bounds(p1, p0)
    assert breakdown.pn_rho(p1, p0, 1.0) == pytest.approx(pn_lower)
    assert breakdown.pn_rho(p1, p0, -1.0) == pytest.approx(pn_upper)


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_independence_values(p1, p0):
    assert breakdown.pn_rho(p1, p0, 0.0) == pytest.approx(1 - p0)
    assert breakdown.ps_rho(p1, p0, 0.0) == pytest.approx(p1)


@pytest.mark.parametrize("p1,p0", MARGINS)
def test_pn_and_ps_decrease_in_rho(p1, p0):
    rho = np.linspace(-1, 1, 201)
    assert np.all(np.diff(breakdown.pn_rho(p1, p0, rho)) <= 1e-15)
    assert np.all(np.diff(breakdown.ps_rho(p1, p0, rho)) <= 1e-15)
    assert breakdown.pn_rho(p1, p0, -0.5) > breakdown.pn_rho(p1, p0, 0.5)


def test_rho_c_solves_the_threshold_equation():
    # Interior case: PN(-1) >= 0.5 > PN(1).
    p1, p0 = 0.6, 0.45
    rho_c = breakdown.rho_threshold(p1, p0, "pn")
    assert -1 < rho_c < 1
    assert breakdown.pn_rho(p1, p0, rho_c) == pytest.approx(0.5, abs=1e-9)
    rho_c_ps = breakdown.rho_threshold(p1, p0, "ps")
    assert breakdown.ps_rho(p1, p0, rho_c_ps) == pytest.approx(0.5, abs=1e-9)


def test_rho_c_matches_a_fine_grid_search():
    p1, p0 = 0.62, 0.41
    rho = np.linspace(-1, 1, 20001)
    holds = breakdown.pn_rho(p1, p0, rho) >= 0.5
    grid_value = rho[holds].max()
    assert breakdown.rho_threshold(p1, p0, "pn") == pytest.approx(grid_value, abs=2e-4)


def test_rho_c_boundary_conventions():
    # PN(1) = (0.9 - 0.2) / 0.9 > 0.5: the conclusion holds for every rho.
    assert breakdown.rho_threshold(0.9, 0.2, "pn") == 1.0
    # PN(-1) = (1 - 0.7) / 0.9 < 0.5: the conclusion never holds.
    assert np.isnan(breakdown.rho_threshold(0.9, 0.7, "pn"))


def test_rho_c_is_vectorized():
    out = breakdown.rho_threshold(np.array([0.6, 0.9, 0.9]), np.array([0.45, 0.2, 0.7]), "pn")
    assert out.shape == (3,)
    assert out[1] == 1.0 and np.isnan(out[2])


def test_classification_against_the_plausible_range():
    labels = breakdown.classify_against_range([0.9, 0.5, -0.2, np.nan, 1.0], 0.8)
    assert labels.tolist() == ["whole range", "part", "nowhere", "nowhere", "whole range"]


def test_range_share():
    shares = breakdown.range_share([0.9, 0.4, -0.2, np.nan, 1.0, 0.0], 0.8)
    np.testing.assert_allclose(shares, [1.0, 0.5, 0.0, 0.0, 1.0, 0.0])


def test_threshold_interval_keeps_the_boundary_cases():
    # 60% of resamples say "holds for no rho": the lower limit must say so too,
    # instead of being computed from the remaining 40%.
    boot = np.array([np.nan] * 60 + list(np.linspace(-0.9, 0.1, 40)))[:, None]
    lower, upper = breakdown.threshold_interval(boot, 0.95)
    assert np.isnan(lower[0])
    assert -0.9 <= upper[0] <= 0.1
    # All resamples say "holds for every rho".
    lower, upper = breakdown.threshold_interval(np.ones((50, 1)), 0.95)
    assert lower[0] == 1.0 and upper[0] == 1.0
    # No boundary mass: agrees with ordinary percentiles up to one order statistic.
    values = np.linspace(-0.5, 0.5, 1001)[:, None]
    lower, upper = breakdown.threshold_interval(values, 0.95)
    assert lower[0] == pytest.approx(-0.475, abs=2e-3)
    assert upper[0] == pytest.approx(0.475, abs=2e-3)


def _toy_trial(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for subgroup, shift in (("a", 60.0), ("b", 20.0)):
        for t in (0, 1):
            n = 300
            delta = rng.normal(shift * t, 100.0, n)
            rows.append(
                pd.DataFrame({"subgroup": subgroup, "T": t, "delta": delta, "cd420": 350.0 + delta})
            )
    frame = pd.concat(rows, ignore_index=True)
    frame["subgroup"] = pd.Categorical(frame["subgroup"], categories=["a", "b"], ordered=True)
    frame["y"] = (frame["delta"] > 0).astype(int)
    return frame


def test_plausible_range_table_matches_the_scalar_functions():
    frame = _toy_trial()
    strata = frame["subgroup"].astype(str) + "/" + frame["T"].astype(str)
    idx = level1.stratified_bootstrap_indices(strata, 200, np.random.default_rng(1))
    candidates = [{"role": "primary", "cv": 0.137}, {"role": "none", "cv": 0.0}]
    table, boot = breakdown.plausible_range_table(frame, idx, candidates, 0.95)
    cell = frame[frame["subgroup"] == "a"]
    rel = []
    for t in (1, 0):
        arm = cell[cell["T"] == t]
        s2e = breakdown.proportional_error_variance(arm["cd420"], 0.137)
        rel.append(float(breakdown.reliability(s2e, arm["delta"].var(ddof=1))))
    assert table.loc[0, "r_primary"] == pytest.approx(breakdown.plausible_rho_upper(*rel))
    assert (table["r_none"] == 1.0).all()
    assert boot["primary"].shape == (200, 2)
    assert (table["r_primary_lo"] <= table["r_primary"]).all()
    assert (table["r_primary"] <= table["r_primary_hi"]).all()


def test_plausible_range_table_stops_on_negative_reliability():
    frame = _toy_trial()
    strata = frame["subgroup"].astype(str) + "/" + frame["T"].astype(str)
    idx = level1.stratified_bootstrap_indices(strata, 20, np.random.default_rng(1))
    with pytest.raises(RuntimeError, match="negative reliability"):
        breakdown.plausible_range_table(frame, idx, [{"role": "huge", "cv": 0.9}], 0.95)


def test_binary_breakdown_table_and_curves():
    frame = _toy_trial()
    strata = frame["subgroup"].astype(str) + "/" + frame["T"].astype(str)
    idx = level1.stratified_bootstrap_indices(strata, 200, np.random.default_rng(1))
    p1, p0, labels = level1.binary_rates(frame, "y")
    p1_b, p0_b, _ = level1.binary_rates(frame, "y", idx)
    ranges, boot = breakdown.plausible_range_table(
        frame, idx, [{"role": "primary", "cv": 0.137}], 0.95
    )
    table = breakdown.binary_breakdown_table(
        p1[0], p0[0], p1_b, p0_b, labels, ranges, boot, 0.5, 0.95
    ).set_index("subgroup")
    assert list(table.index) == ["a", "b", level1.ALL_PATIENTS]
    for kind in ("pn", "ps"):
        expected = breakdown.rho_threshold(p1[0], p0[0], kind)
        np.testing.assert_allclose(table[f"{kind}_rho_c"], expected, equal_nan=True)
        shares = table[f"{kind}_range_share_primary"].iloc[:2].astype(float)
        assert ((shares >= 0) & (shares <= 1)).all()
        classes = [f"{kind}_boot_share_{c}_primary" for c in ("whole_range", "part", "nowhere")]
        np.testing.assert_allclose(table[classes].iloc[:2].astype(float).sum(axis=1), 1.0)
    # The pooled row has no plausible range.
    assert np.isnan(table.loc[level1.ALL_PATIENTS, "r_primary"])

    rho = np.linspace(-1, 1, 11)
    curves = breakdown.binary_curves(p1[0], p0[0], p1_b, p0_b, labels, rho, 0.95)
    assert len(curves) == 3 * 11
    first = curves[curves["subgroup"] == "a"]
    np.testing.assert_allclose(first["pn"], breakdown.pn_rho(p1[0, 0], p0[0, 0], rho))
    assert (first["pn_lo"] <= first["pn"] + 1e-9).all()
    assert (first["pn"] <= first["pn_hi"] + 1e-9).all()
