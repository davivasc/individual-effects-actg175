"""Cochran's Q, table formatting and a smoke test of the causal forest."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from ite_bounds import forest, level1, tables


def test_cochran_q_by_hand():
    # Two estimates 0.1 and 0.3 with se 0.1 each: pooled 0.2, Q = 2 * (0.1 / 0.1)^2 = 2.
    out = level1.cochran_q([0.1, 0.3], [0.1, 0.1])
    assert out["pooled"] == pytest.approx(0.2)
    assert out["q"] == pytest.approx(2.0)
    assert out["df"] == 1
    assert out["p_value"] == pytest.approx(chi2.sf(2.0, 1))


def test_cochran_q_is_zero_for_equal_estimates():
    out = level1.cochran_q([0.2, 0.2, 0.2], [0.05, 0.1, 0.2])
    assert out["q"] == pytest.approx(0.0)
    assert out["p_value"] == pytest.approx(1.0)


def test_subgroup_effect_se_matches_the_binomial_formula():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "subgroup": pd.Categorical(["a"] * 400),
            "T": np.repeat([0, 1], 200),
            "y": (rng.random(400) < 0.5).astype(int),
        }
    )
    out = level1.subgroup_effect_se(frame, "y").iloc[0]
    p1 = frame.loc[frame["T"] == 1, "y"].mean()
    p0 = frame.loc[frame["T"] == 0, "y"].mean()
    assert out["estimate"] == pytest.approx(p1 - p0)
    assert out["se"] == pytest.approx(np.sqrt(p1 * (1 - p1) / 199 + p0 * (1 - p0) / 199))


def test_format_and_markdown():
    assert tables.format_estimate(0.2171, 0.1659, 0.2784) == "0.22 (0.17 to 0.28)"
    text = tables.markdown_table(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))
    assert text.splitlines() == ["| a | b |", "| --- | --- |", "| 1 | x |", "| 2 | y |"]


def test_uniform_dummy_classifier_gives_the_design_propensity():
    from sklearn.dummy import DummyClassifier

    model = DummyClassifier(strategy="uniform").fit(np.zeros((10, 1)), np.repeat([0, 1], 5))
    np.testing.assert_allclose(model.predict_proba(np.zeros((3, 1))), 0.5)


def test_causal_forest_recovers_a_constant_effect():
    rng = np.random.default_rng(1)
    n = 600
    x = rng.normal(size=(n, 3))
    t = rng.integers(0, 2, n)
    y = 1.0 * t + x[:, 0] + rng.normal(scale=0.5, size=n)
    fitted = forest.fit_causal_forest(
        x, t, y, n_estimators=100, min_samples_leaf=20, seed=0, nuisance_trees=50, cv=2
    )
    effects = forest.patient_effects(fitted, x)
    assert effects["tau_hat"].mean() == pytest.approx(1.0, abs=0.15)
    assert (effects["tau_lo"] <= effects["tau_hat"]).all()
    subgroup = pd.Series(pd.Categorical(np.where(x[:, 1] > 0, "hi", "lo")))
    summary = forest.subgroup_averages(fitted, x, subgroup)
    assert list(summary["subgroup"]) == ["hi", "lo", "all patients"]
    assert summary["forest_mean"].between(0.7, 1.3).all()
