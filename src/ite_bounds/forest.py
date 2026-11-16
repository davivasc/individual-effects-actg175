"""Causal forest for effect heterogeneity (Level 1, randomization only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def fit_causal_forest(
    x: ArrayLike,
    treated: ArrayLike,
    y: ArrayLike,
    *,
    n_estimators: int,
    min_samples_leaf: int,
    seed: int,
    nuisance_trees: int = 500,
    cv: int = 5,
):
    """Fit ``econml``'s CausalForestDML with the design propensity.

    The treatment model is a constant 0.5 (``DummyClassifier(strategy="uniform")``),
    the known randomization probability. The outcome model is a random forest;
    in a randomized trial it affects precision only, not validity.
    """
    from econml.dml import CausalForestDML
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestRegressor

    forest = CausalForestDML(
        model_y=RandomForestRegressor(
            n_estimators=nuisance_trees, min_samples_leaf=min_samples_leaf, random_state=seed
        ),
        model_t=DummyClassifier(strategy="uniform"),
        discrete_treatment=True,
        cv=cv,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        honest=True,
        random_state=seed,
    )
    forest.fit(np.asarray(y, dtype=float), np.asarray(treated), X=np.asarray(x, dtype=float))
    return forest


def patient_effects(forest, x: ArrayLike, level: float = 0.95) -> pd.DataFrame:
    """Estimated conditional effect for every row of ``x`` with pointwise intervals."""
    x = np.asarray(x, dtype=float)
    lower, upper = forest.effect_interval(x, alpha=1.0 - level)
    return pd.DataFrame(
        {"tau_hat": forest.effect(x).ravel(), "tau_lo": lower.ravel(), "tau_hi": upper.ravel()}
    )


def subgroup_averages(
    forest, x: ArrayLike, subgroup: pd.Series, level: float = 0.95
) -> pd.DataFrame:
    """Average of the forest's conditional effects within each subgroup.

    The interval is ``econml``'s population summary for the mean effect over the
    rows of the subgroup.
    """
    x = np.asarray(x, dtype=float)
    rows = []
    groups = [(str(c), (subgroup == c).to_numpy()) for c in subgroup.cat.categories]
    groups.append(("all patients", np.ones(len(subgroup), dtype=bool)))
    for label, mask in groups:
        summary = forest.effect_inference(x[mask]).population_summary(alpha=1.0 - level)
        lower, upper = summary.conf_int_mean()
        rows.append(
            {
                "subgroup": label,
                "forest_mean": float(np.ravel(summary.mean_point)[0]),
                "forest_lo": float(np.ravel(lower)[0]),
                "forest_hi": float(np.ravel(upper)[0]),
            }
        )
    return pd.DataFrame(rows)
