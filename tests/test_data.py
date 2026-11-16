"""Checks on the data module that do not need the real file or network access."""

import numpy as np
import pandas as pd
import pytest

from ite_bounds import data


def _toy_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "trt": rng.integers(0, 4, n),
            "str2": rng.integers(0, 2, n),
            "cd40": rng.integers(200, 500, n),
            "cd420": rng.integers(100, 700, n),
            "age": rng.integers(18, 60, n),
            "zprior": 1,
            "gender": rng.integers(0, 2, n),
        }
    )
    return frame


def test_no_post_randomization_variable_among_covariates():
    forbidden = set(data.POST_RANDOMIZATION) | set(data.TREATMENT_COLUMNS)
    assert forbidden.isdisjoint(data.BASELINE_COVARIATES)


def test_baseline_covariates_drop_constants_and_post_randomization():
    frame = _toy_frame()
    frame["karnof"] = 100  # constant in this toy sample
    covariates = data.baseline_covariates(frame)
    assert "karnof" not in covariates
    assert "cd420" not in covariates
    assert {"age", "gender", "str2", "cd40"} <= set(covariates)


def test_two_arm_sample_keeps_only_the_two_arms():
    sample = data.two_arm_sample(_toy_frame())
    assert set(sample["trt"].unique()) == {0, 1}
    assert (sample["T"] == sample["trt"]).all()


def test_outcome_definitions_including_ties():
    frame = pd.DataFrame({"cd40": [300, 300, 300, 400, 400], "cd420": [350, 300, 250, 200, 199]})
    out = data.add_outcomes(frame, drop_fraction=0.5)
    assert out["delta"].tolist() == [50, 0, -50, -200, -201]
    # delta = 0 counts as "did not increase".
    assert out["y_up"].tolist() == [1, 0, 0, 0, 0]
    # Exactly half of baseline is not a drop of more than half.
    assert out["y_no_drop"].tolist() == [1, 1, 1, 1, 0]


def test_subgroups_use_six_cells_when_large_enough():
    sample = data.two_arm_sample(_toy_frame(n=6000))
    out, info = data.add_subgroups(sample, min_cell_per_arm=60, n_bins=3)
    assert info["used_bins"] == 3
    assert out["subgroup"].nunique() == 6
    assert data.subgroup_sizes(out).to_numpy().min() >= 60


def test_subgroups_fall_back_to_median_split_when_cells_are_small():
    sample = data.two_arm_sample(_toy_frame(n=600))
    out, info = data.add_subgroups(sample, min_cell_per_arm=60, n_bins=3)
    assert info["used_bins"] == 2
    assert out["subgroup"].nunique() == 4


def test_balance_table_smd_by_hand():
    frame = pd.DataFrame({"T": [0, 0, 0, 1, 1, 1], "x": [1.0, 2.0, 3.0, 2.0, 3.0, 4.0]})
    table = data.balance_table(frame, ["x"])
    assert table.loc["x", "smd"] == pytest.approx(1.0)


def test_hash_mismatch_is_detected(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        data.load_actg175(path, expected_sha256="0" * 64)
