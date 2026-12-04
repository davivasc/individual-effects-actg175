"""Numbers and tables for the README and the PDF report, read from results/.

Both documents are rendered from templates with ``<<key>>`` placeholders, so no
number in them is typed by hand.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ite_bounds import plots, tables

ALL = "all patients"
PLACEHOLDER = re.compile(r"<<([a-z0-9_]+)>>")


def render(template: str, values: dict[str, str], escape: Callable[[str], str] = str) -> str:
    """Fill ``<<key>>`` placeholders; unknown keys raise. ``_raw`` keys skip ``escape``."""

    def fill(match: re.Match) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"no value for placeholder <<{key}>>")
        return values[key] if key.endswith("_raw") else escape(values[key])

    return PLACEHOLDER.sub(fill, template)


def latex_escape(text: str) -> str:
    """Escape the few special characters that occur in the rendered values."""
    for old, new in (
        ("%", r"\%"),
        ("&", r"\&"),
        ("_", r"\_"),
        ("−", "$-$"),
        ("≤", r"$\le$"),
        ("≥", r"$\ge$"),
    ):
        text = text.replace(old, new)
    return text.replace("ρ", r"$\rho$")


def _f(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def _pct(value: float, digits: int = 0) -> str:
    return f"{100 * value:.{digits}f}%"


def _span(low: str, high: str) -> str:
    return low if low == high else f"{low} to {high}"


def _subgroup_name(label: str, cut: float) -> str:
    return "All patients" if label == ALL else plots.subgroup_title(label, cut, compact=True)


def markdown_table(frame: pd.DataFrame) -> str:
    return tables.markdown_table(frame)


def latex_table(frame: pd.DataFrame, align: str | None = None) -> str:
    """A booktabs tabular from a frame of ready-made strings."""
    align = align or ("l" + "r" * (len(frame.columns) - 1))
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    lines.append(" & ".join(latex_escape(str(c)) for c in frame.columns) + r" \\")
    lines.append(r"\midrule")
    for row in frame.itertuples(index=False):
        lines.append(" & ".join(latex_escape(str(v)) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def level1_compact(level1: pd.DataFrame, cut: float) -> pd.DataFrame:
    """T2 in a width that fits a page: one row per subgroup."""
    est = tables.format_estimate
    return pd.DataFrame(
        {
            "Subgroup": [_subgroup_name(s, cut) for s in level1["subgroup"]],
            "n (ZDV / ZDV + ddI)": [
                f"{a} / {b}" for a, b in zip(level1["n_control"], level1["n_treated"], strict=True)
            ],
            "p1": level1["p1"].map(_f),
            "p0": level1["p0"].map(_f),
            "tau (95% CI)": [est(r.tau, r.tau_lo, r.tau_hi) for r in level1.itertuples()],
            "PNS in [L, U]": [
                f"{r.pns_lower:.2f} to {r.pns_upper:.2f}" for r in level1.itertuples()
            ],
            "Harm at most": level1["harm_upper"].map(_f),
            "Width U - L": level1["width"].map(_f),
        }
    )


def breakdown_compact(breakdown: pd.DataFrame, cut: float) -> pd.DataFrame:
    """Binary breakdown points per subgroup with intervals and the share of the range."""

    def point(value: float, settled: bool, at_one: float) -> str:
        if settled:
            return "none: holds for every ρ" if at_one >= 0.5 else "none: holds for no ρ"
        return _f(value)

    def interval(low: float, high: float, settled: bool) -> str:
        if settled:
            return "–"
        low_text = "below −1" if np.isnan(low) else _f(low).replace("-", "−")
        return f"{low_text} to {_f(high).replace('-', '−')}"

    rows = []
    for r in breakdown[breakdown["subgroup"] != ALL].itertuples():
        row = {"Subgroup": _subgroup_name(r.subgroup, cut), "r": _f(r.r_primary)}
        for kind, name in (("pn", "PN"), ("ps", "PS")):
            settled = bool(getattr(r, f"{kind}_settled_by_bounds"))
            rho_c = getattr(r, f"{kind}_rho_c")
            row[f"{name}: ρc"] = point(rho_c, settled, getattr(r, f"{kind}_at_rho_1")).replace(
                "-", "−"
            )
            row[f"{name}: 95% CI"] = interval(
                getattr(r, f"{kind}_rho_c_lo"), getattr(r, f"{kind}_rho_c_hi"), settled
            )
            row[f"{name}: share of [0, r]"] = _pct(getattr(r, f"{kind}_range_share_primary"))
        rows.append(row)
    return pd.DataFrame(rows)


def classes_compact(shares: pd.DataFrame, cut: float, role: str = "primary") -> pd.DataFrame:
    table = shares[(shares["arm"] == "both") & (shares["role"] == role)]
    return pd.DataFrame(
        {
            "Subgroup": [_subgroup_name(s, cut) for s in table["subgroup"]],
            "n": table["n"].to_numpy(),
            "Every ρ": table["share_every_rho"].map(_pct).to_numpy(),
            "Whole range (95% CI)": [
                f"{_pct(r.share_whole_range)} ({_pct(r.share_whole_range_lo)} to "
                f"{_pct(r.share_whole_range_hi)})"
                for r in table.itertuples()
            ],
            "Part": table["share_part"].map(_pct).to_numpy(),
            "Nowhere": table["share_nowhere"].map(_pct).to_numpy(),
        }
    )


def lower_end_compact(lower_end: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Robustness classes (all patients) for a few lower ends of the plausible range."""
    pooled = lower_end[lower_end["subgroup"] == ALL]
    rows = []
    for value in config["level2"]["lower_end_table"]:
        at = pooled[np.isclose(pooled["lower"], value)].set_index("role")
        main = at.loc["primary"]
        high = at.loc["sensitivity_high", "share_whole_range"]
        rows.append(
            {
                "Lower end": f"{value:.2f}".replace("-", "−"),
                "Whole range (95% CI)": f"{_pct(main['share_whole_range'])} "
                f"({_pct(main['share_whole_range_lo'])} to {_pct(main['share_whole_range_hi'])})",
                "Part": _pct(main["share_part"]),
                "Nowhere": _pct(main["share_nowhere"]),
                "Whole range, CV 25%": "– (some r below it)" if np.isnan(high) else _pct(high),
            }
        )
    return pd.DataFrame(rows)


def examples_compact(examples: pd.DataFrame, cut: float, role: str = "primary") -> pd.DataFrame:
    rows = []
    for r in examples.itertuples():
        if r.every_rho:
            verdict = "for every ρ"
        else:
            side = "ρ ≤" if r.holds_below_rho_star else "ρ ≥"
            verdict = (
                f"only for {side} {r.rho_star:.2f} ({_pct(getattr(r, f'share_{role}'))} of [0, r])"
            )
        rows.append(
            {
                "Example": r.example,
                "Subgroup": _subgroup_name(r.subgroup, cut),
                "Change in CD4": f"{r.delta:+.0f}".replace("-", "−"),
                "Percentile, own arm / ZDV arm": f"{100 * r.own_quantile:.0f} / "
                f"{100 * r.other_quantile:.0f}",
                "Rank-preserved effect": f"{r.ite_rank:+.0f}".replace("-", "−"),
                "'Benefit more likely than not' holds": verdict,
            }
        )
    return pd.DataFrame(rows)


def key_numbers(root: Path) -> dict[str, str]:
    """Every number quoted in the README and the report, as ready-to-print strings."""
    results = Path(root) / "results"
    config = yaml.safe_load((Path(root) / "config.yaml").read_text())
    checks = json.loads((results / "data_checks.json").read_text())
    cut = float(checks["subgroups"]["cd40_cut_points"][0])
    out: dict[str, str] = {}

    # Data.
    out["n_raw"] = f"{checks['n_rows_raw']:,}"
    out["n_sample"] = f"{checks['n_two_arm_sample']:,}"
    out["n_control"] = str(checks["n_control"])
    out["n_treated"] = str(checks["n_treated"])
    out["sha256"] = checks["sha256"]
    out["max_smd"] = _f(checks["max_abs_smd"], 3)
    out["off_treatment"] = _pct(checks["off_treatment_share_pooled"])
    out["cut"] = f"{cut:.0f}"
    out["smallest_tertile_cell"] = str(checks["subgroups"]["smallest_cell_with_requested_bins"])
    out["min_cell"] = str(checks["subgroups"]["min_cell_per_arm"])
    rates = pd.read_csv(results / "pooled_event_rates.csv")["pooled_event_rate"]
    out["event_rate_up"], out["event_rate_no_drop"] = _pct(rates[0]), _pct(rates[1])

    # Level 1.
    level1 = pd.read_csv(results / "level1_y_up.csv")
    overall = level1.set_index("subgroup").loc[ALL]
    groups = level1[level1["subgroup"] != ALL]
    out["tau_all"] = _f(overall["tau"])
    out["tau_all_ci"] = f"{overall['tau_lo']:.2f} to {overall['tau_hi']:.2f}"
    out["p1_all"], out["p0_all"] = _f(overall["p1"]), _f(overall["p0"])
    out["pns_lower_all"], out["pns_upper_all"] = _f(overall["pns_lower"]), _f(overall["pns_upper"])
    out["pns_conservative_all"] = (
        f"{overall['pns_conservative_lo']:.2f} to {overall['pns_conservative_hi']:.2f}"
    )
    out["width_all"] = _f(overall["width"])
    out["harm_upper_all"] = _f(overall["harm_upper"])
    out["harm_upper_all_pct"] = _pct(overall["harm_upper"])
    out["width_subgroups"] = _span(_f(groups["width"].min()), _f(groups["width"].max()))
    out["tau_subgroups"] = _span(_f(groups["tau"].min()), _f(groups["tau"].max()))
    out["harm_upper_subgroups"] = _span(
        _f(groups["harm_upper"].min()), _f(groups["harm_upper"].max())
    )
    out["n_near_corner"] = str(int(level1["near_corner"].sum()))
    no_drop = pd.read_csv(results / "level1_y_no_drop.csv")
    out["width_no_drop"] = _span(_f(no_drop["width"].min()), _f(no_drop["width"].max()))
    delta = pd.read_csv(results / "level1_delta.csv").set_index("subgroup")
    out["delta_diff_all"] = _f(delta.loc[ALL, "difference"], 1)
    out["delta_diff_all_ci"] = (
        f"{delta.loc[ALL, 'difference_lo']:.1f} to {delta.loc[ALL, 'difference_hi']:.1f}"
    )
    sub_delta = delta.drop(index=ALL)["difference"]
    out["delta_diff_subgroups"] = _span(_f(sub_delta.min(), 0), _f(sub_delta.max(), 0))
    out["t2_md_raw"] = markdown_table(level1_compact(level1, cut))
    out["t2_tex_raw"] = latex_table(level1_compact(level1, cut), "lrrrrrrr")
    balance = (results / "t1_balance.md").read_text().strip()
    out["t1_md_raw"] = balance

    # Heterogeneity and forest.
    het = json.loads((results / "heterogeneity.json").read_text())
    out["het_p_up"], out["het_p_delta"] = _f(het["y_up"]["p_value"]), _f(het["delta"]["p_value"])
    forest = pd.read_csv(results / "forest_subgroups.csv")
    up = forest[(forest["outcome"] == "y_up") & (forest["subgroup"] != ALL)]
    out["forest_up_subgroups"] = _span(_f(up["forest_mean"].min()), _f(up["forest_mean"].max()))
    out["forest_up_patient_range"] = _span(
        _f(up["patient_effect_min"].min()), _f(up["patient_effect_max"].max())
    )
    out["forest_agree"] = f"{int(forest['agree'].sum())} of {len(forest)}"

    # Plausible range and binary breakdown points.
    breakdown = pd.read_csv(results / "breakdown_binary.csv")
    sub = breakdown[breakdown["subgroup"] != ALL]
    for role in ("primary", "sensitivity_low", "sensitivity_high"):
        column = sub[f"r_{role}"]
        out[f"r_{role}"] = _span(_f(column.min()), _f(column.max()))
    for candidate in config["measurement_error"]["candidates"]:
        out[f"cv_{candidate['role']}"] = f"{100 * candidate['cv']:g}%"
    every_r = sub[["r_primary", "r_sensitivity_low", "r_sensitivity_high"]].to_numpy()
    out["r_min_all"], out["r_max_all"] = _f(every_r.min()), _f(every_r.max())
    settled, total = plots.settled_counts(breakdown)
    low, high = plots.whole_range_span(breakdown)
    out["verdicts_total"], out["verdicts_settled"] = str(total), str(settled)
    out["verdicts_flip"] = str(total - settled)
    out["verdicts_whole_low"], out["verdicts_whole_high"] = str(low), str(high)
    out["verdicts_whole_primary"] = str(plots.verdict_counts(breakdown)["whole range"])
    out["breakdown_md_raw"] = markdown_table(breakdown_compact(breakdown, cut))
    out["breakdown_tex_raw"] = latex_table(breakdown_compact(breakdown, cut), "lrrrrrrr")
    out["one_pager_caption"] = plots.one_pager_caption(level1, breakdown)

    # Level 2.
    shares = pd.read_csv(results / "level2_class_shares.csv")
    both = shares[shares["arm"] == "both"]
    pooled = both[(both["subgroup"] == ALL) & (both["role"] == "primary")].iloc[0]
    out["share_whole"] = _pct(pooled["share_whole_range"])
    out["share_whole_ci"] = (
        f"{_pct(pooled['share_whole_range_lo'])} to {_pct(pooled['share_whole_range_hi'])}"
    )
    out["share_not_whole"] = _pct(pooled["share_part"] + pooled["share_nowhere"])
    out["share_every"] = _pct(pooled["share_every_rho"])
    out["share_part"], out["share_nowhere"] = (
        _pct(pooled["share_part"]),
        _pct(pooled["share_nowhere"]),
    )
    by_group = both[(both["subgroup"] != ALL) & (both["role"] == "primary")]["share_whole_range"]
    out["share_whole_subgroups"] = _span(_pct(by_group.min()), _pct(by_group.max()))
    across = both[both["subgroup"] == ALL]["share_whole_range"]
    out["share_whole_across_cv"] = _span(_pct(across.min()), _pct(across.max()))
    high_cv = both[(both["subgroup"] == ALL) & (both["role"] == "sensitivity_high")].iloc[0]
    out["share_nowhere_high_cv"] = _pct(high_cv["share_nowhere"])
    l2 = json.loads((results / "level2_checks.json").read_text())
    out["n_whole"] = str(l2["whole_range"])
    out["n_favourable"] = str(l2["favourable_side_of_other_median"])
    out["n_exceptions"] = str(
        l2["whole_range_but_not_favourable_side"] + l2["favourable_side_but_not_whole_range"]
    )
    out["sign_disagreements"] = str(l2["sign_vs_verdict_at_rho_1_disagreements"])
    out["ties_at_one"] = str(l2["ties_at_rho_1"])
    out["copula_scale_diff"] = _f(l2["copula_scale_max_abs_difference"], 3)
    moved = [
        abs(
            l2["class_shares_all_patients"][role]["pearson_scale"][name]
            - l2["class_shares_all_patients"][role]["copula_scale"][name]
        )
        for role in l2["class_shares_all_patients"]
        for name in ("whole range", "part", "nowhere")
    ]
    out["copula_scale_class_change"] = _f(max(moved), 3)
    rank_summary = pd.read_csv(results / "level2_rank_summary.csv")
    rank_both = rank_summary[rank_summary["arm"] == "both"].set_index("subgroup")
    gap = (rank_both["mean_ite_rank"] - rank_both["difference"]).drop(index=ALL).abs().max()
    out["rank_mean_gap"] = _f(gap, 1)
    out["rank_positive"] = _pct(rank_both.loc[ALL, "share_ite_positive_rank"])
    out["rank_positive_ci"] = (
        f"{_pct(rank_both.loc[ALL, 'share_ite_positive_rank_lo'])} to "
        f"{_pct(rank_both.loc[ALL, 'share_ite_positive_rank_hi'], 1)}"
    )
    link = pd.read_csv(results / "level2_binary_link.csv")
    out["binary_link_gap"] = _f(
        (link["benefit_share_rank_both"] - link["pns_lower_bound"]).abs().max(), 3
    )
    out["classes_md_raw"] = markdown_table(classes_compact(shares, cut))
    out["classes_tex_raw"] = latex_table(classes_compact(shares, cut), "lrrrrr")
    out["n_crossing"] = str(l2["quantiles_cross_for_patient"])
    out["n_mismatch_without_crossing"] = str(l2["whole_range_mismatch_without_crossing"])

    # Lower end of the plausible range, and per-patient ranges of P(benefit) (after M7).
    lower_end = pd.read_csv(results / "level2_lower_end.csv")
    out["lower_end_md_raw"] = markdown_table(lower_end_compact(lower_end, config))
    out["lower_end_tex_raw"] = latex_table(lower_end_compact(lower_end, config), "lrrrr")
    pooled_lower = lower_end[
        (lower_end["subgroup"] == ALL) & (lower_end["role"] == "primary")
    ].set_index("lower")
    for value, tag in ((-0.5, "m05"), (0.0, "0"), (0.5, "05")):
        out[f"whole_lower_{tag}"] = _pct(pooled_lower.loc[value, "share_whole_range"])
        out[f"whole_lower_{tag}_ci"] = (
            f"{_pct(pooled_lower.loc[value, 'share_whole_range_lo'])} to "
            f"{_pct(pooled_lower.loc[value, 'share_whole_range_hi'])}"
        )
    out["nowhere_lower_constant"] = _pct(pooled_lower["share_nowhere"].dropna().iloc[0])
    intervals = pd.read_csv(results / "level2_benefit_intervals.csv")
    iv = intervals[(intervals["subgroup"] == ALL) & (intervals["role"] == "primary")].iloc[0]
    out["p_width_median"] = _f(iv["width_median"])
    out["p_width_q10"], out["p_width_q90"] = _f(iv["width_q10"]), _f(iv["width_q90"])
    out["p_straddle"] = _pct(iv["share_straddles_0.5"])
    out["p_min_07"] = _pct(iv["share_min_at_least_0.7"])
    iv_low = intervals[(intervals["subgroup"] == ALL) & (intervals["role"] == "sensitivity_low")]
    out["p_width_median_low_cv"] = _f(iv_low.iloc[0]["width_median"])

    examples = pd.read_csv(results / "level2_examples.csv")
    out["examples_md_raw"] = markdown_table(examples_compact(examples, cut))
    out["examples_tex_raw"] = latex_table(examples_compact(examples, cut), "llrrrl")

    # Simulation, Part A.
    sim = json.loads((results / "sim_binary_checks.json").read_text())
    out["ks_n"] = str(sim["ks_tests_first_vs_last_rho"]["n_tests"])
    out["ks_min_p"] = _f(sim["ks_tests_first_vs_last_rho"]["min_p_value"])
    ci_slopes = [
        v
        for name in ("ci_width_lower", "ci_width_upper")
        for v in sim["loglog_slope_in_n"][name].values()
    ]
    out["slope_ci"] = f"{min(ci_slopes):.2f} to {max(ci_slopes):.2f}".replace("-", "−")
    width_slopes = list(sim["loglog_slope_in_n"]["width_mean"].values())
    out["slope_width"] = f"{min(width_slopes):.3f} to {max(width_slopes):.3f}".replace("-", "−")
    out["tau_bias_first_z"] = _f(sim["tau_bias_max_abs_z"], 1)
    out["tau_bias_extended_z"] = _f(max(abs(row["z"]) for row in sim["tau_bias_extended_check"]), 1)
    out["sim_repetitions"] = str(config["simulation"]["n_repetitions"])
    out["sim_repetitions_bias"] = f"{config['simulation']['n_repetitions_bias_check']:,}"
    summary = pd.read_csv(results / "sim_binary_summary.csv")
    real_n = summary["n"].min()
    first = (
        summary[(summary["n"] == real_n)]
        .groupby("subgroup")[["ci_width_lower", "width_mean"]]
        .mean()
    )
    wider = first[(first["ci_width_lower"] > first["width_mean"]) & (first.index != ALL)]
    out["n_sampling_dominates"] = str(len(wider))

    # Simulation, Part B.
    cont = pd.read_csv(results / "sim_continuous_summary.csv")
    pooled_sim = cont[cont["subgroup"] == ALL].pivot(
        index="rho", columns="method", values=["rmse", "sign_correct"]
    )
    rank_m, cate_m = "rank preservation", "subgroup CATE"
    for rho, tag in ((1.0, "1"), (0.8, "08"), (0.5, "05"), (0.0, "0")):
        out[f"rmse_rank_{tag}"] = _f(pooled_sim["rmse"][rank_m].loc[rho], 0)
        out[f"rmse_cate_{tag}"] = _f(pooled_sim["rmse"][cate_m].loc[rho], 0)
    out["sign_0"] = _pct(pooled_sim["sign_correct"][rank_m].loc[0.0])
    out["sign_1"] = _pct(pooled_sim["sign_correct"][rank_m].loc[1.0])
    ratio = 1.0 - pooled_sim["rmse"][rank_m] / pooled_sim["rmse"][cate_m]
    r_mean = float(sub["r_primary"].mean())
    inside = ratio[(ratio.index >= 0) & (ratio.index <= r_mean + 1e-9)]
    out["rank_gain_in_range"] = _pct(inside.max())
    out["rank_gain_at_one"] = _pct(ratio.loc[1.0])
    worse = ratio[ratio < 0]
    out["rank_worse_up_to"] = _f(worse.index.max(), 1).replace("-", "−") if len(worse) else "n/a"

    # Environment.
    project = tomllib.loads((Path(root) / "pyproject.toml").read_text())
    out["packages"] = ", ".join(d.replace("==", " ") for d in project["project"]["dependencies"])
    out["seed"] = str(config["seed"])
    out["n_bootstrap"] = f"{config['bootstrap']['n_resamples']:,}"
    return out
