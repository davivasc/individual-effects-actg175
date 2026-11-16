"""Formatting of result tables for the README and the report."""

from __future__ import annotations

import pandas as pd


def format_estimate(value: float, lower: float, upper: float, digits: int = 2) -> str:
    """'0.22 (0.10 to 0.35)'."""
    return f"{value:.{digits}f} ({lower:.{digits}f} to {upper:.{digits}f})"


def level1_display_table(table: pd.DataFrame, digits: int = 2) -> pd.DataFrame:
    """T2 / T3: one row per subgroup, every estimate with its 95% bootstrap interval."""

    def cell(name: str) -> pd.Series:
        return table.apply(
            lambda r: format_estimate(r[name], r[f"{name}_lo"], r[f"{name}_hi"], digits), axis=1
        )

    def interval(lower: str, upper: str) -> pd.Series:
        return table.apply(lambda r: f"{r[lower]:.{digits}f} to {r[upper]:.{digits}f}", axis=1)

    return pd.DataFrame(
        {
            "Subgroup": table["subgroup"],
            "n control": table["n_control"],
            "n treated": table["n_treated"],
            "p1": cell("p1"),
            "p0": cell("p0"),
            "tau": cell("tau"),
            "PNS lower bound L": cell("pns_lower"),
            "PNS upper bound U": cell("pns_upper"),
            "PNS, both uncertainties": interval("pns_conservative_lo", "pns_conservative_hi"),
            "Harm lower bound": cell("harm_lower"),
            "Harm upper bound": cell("harm_upper"),
            "Harm, both uncertainties": interval("harm_conservative_lo", "harm_conservative_hi"),
            "Width U - L": table["width"].map(lambda v: f"{v:.{digits}f}"),
            "Near a corner": table["near_corner"].map({True: "yes", False: "no"}),
        }
    )


def balance_display_table(balance: pd.DataFrame) -> pd.DataFrame:
    """T1: arm means and standardized mean difference."""
    out = balance.reset_index()
    return pd.DataFrame(
        {
            "Covariate": out["covariate"],
            "Mean, ZDV": out["mean_control"].map(lambda v: f"{v:.2f}"),
            "Mean, ZDV + ddI": out["mean_treated"].map(lambda v: f"{v:.2f}"),
            "SMD": out["smd"].map(lambda v: f"{v:+.3f}"),
        }
    )


def markdown_table(table: pd.DataFrame) -> str:
    """Render a data frame of strings and numbers as a GitHub-flavoured Markdown table."""
    header = "| " + " | ".join(str(c) for c in table.columns) + " |"
    rule = "| " + " | ".join("---" for _ in table.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in table.to_numpy()]
    return "\n".join([header, rule, *rows]) + "\n"
