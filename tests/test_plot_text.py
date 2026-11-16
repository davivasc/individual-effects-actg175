"""Titles and subtitles that carry numbers are computed from the result tables."""

import pandas as pd

from ite_bounds import plots


def shares_table() -> pd.DataFrame:
    rows = []
    for role, whole in (
        ("primary", 0.721),
        ("sensitivity_low", 0.714),
        ("sensitivity_high", 0.721),
    ):
        rows.append(
            {
                "subgroup": plots.ALL_PATIENTS,
                "arm": "both",
                "role": role,
                "share_whole_range": whole,
            }
        )
    return pd.DataFrame(rows)


def test_f4b_title_and_subtitle_use_the_table():
    shares = shares_table()
    assert plots.f4b_title(shares).startswith("For 72% of patients")
    same = {"whole_range_but_not_favourable_side": 0, "favourable_side_but_not_whole_range": 0}
    text = plots.f4b_subtitle(shares, same).replace("\n", " ")
    assert "71% to 72%" in text
    assert "exactly the patients" in text
    different = {"whole_range_but_not_favourable_side": 0, "favourable_side_but_not_whole_range": 3}
    assert "exactly the patients" not in plots.f4b_subtitle(shares, different)


def summary_table(rank_at_half: float, rank_at_one: float) -> pd.DataFrame:
    rows = []
    for rho, rank_rmse in ((0.5, rank_at_half), (1.0, rank_at_one)):
        rows.append(
            {
                "subgroup": plots.ALL_PATIENTS,
                "method": "rank preservation",
                "rho": rho,
                "rmse": rank_rmse,
            }
        )
        rows.append(
            {"subgroup": plots.ALL_PATIENTS, "method": "subgroup CATE", "rho": rho, "rmse": 100.0}
        )
    return pd.DataFrame(rows)


def test_f3_title_states_the_contrast_only_when_the_numbers_show_it():
    assert "only when ρ is close to 1" in plots.f3_title(summary_table(98.0, 60.0))
    assert "only when" not in plots.f3_title(summary_table(70.0, 60.0))
    assert "only when" not in plots.f3_title(summary_table(98.0, 95.0))
