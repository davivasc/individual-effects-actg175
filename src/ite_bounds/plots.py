"""Common figure style and the project figures.

Every figure is drawn from the CSV files in results/, so figures can be
regenerated without rerunning any analysis. Colours follow the Okabe-Ito
palette and each quantity keeps the same colour in every figure.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Okabe-Ito palette; one fixed colour per quantity.
COLORS = {
    "tau": "#000000",
    "pns": "#0072B2",
    "harm": "#D55E00",
    "pn": "#009E73",
    "ps": "#CC79A7",
    "range": "#E69F00",
    "muted": "#6B6B6B",
}
INK = "#1A1A1A"
ALL_PATIENTS = "all patients"


def set_style() -> None:
    """Apply the shared matplotlib style."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8A8A8A",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": "#4A4A4A",
            "ytick.color": "#4A4A4A",
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def subgroup_title(label: str, cut_point: float, compact: bool = False) -> str:
    """Readable panel title for a subgroup label such as 'naive / CD4 low'."""
    history, level = label.split(" / CD4 ")
    history_text = {"naive": "Treatment-naive", "experienced": "Treatment-experienced"}
    sign = "≤" if level == "low" else ">"
    cd4 = "CD4" if compact else "baseline CD4"
    return f"{history_text[history]}, {cd4} {sign} {cut_point:.0f}"


def _panel_title(label: str, cut_point: float) -> str:
    """Short panel title; 'CD4' always means the baseline count (stated in captions)."""
    return subgroup_title(label, cut_point, compact=True)


def save_figure(fig: Figure, directory: str | Path, name: str) -> None:
    """Write a figure as PNG (300 dpi) and PDF."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")


def _subgroups(table: pd.DataFrame) -> list[str]:
    return [s for s in table["subgroup"] if s != ALL_PATIENTS]


RHO_TICKS = [-1.0, -0.5, 0.0, 0.5, 1.0]


def draw_f1(
    axes: np.ndarray, level1: pd.DataFrame, curves: pd.DataFrame, cut: float, compact: bool = False
) -> list:
    """F1 panels: tau is fixed by the data, PNS(rho) sweeps the whole interval."""
    table = level1.set_index("subgroup")
    top = float(table.loc[_subgroups(level1), "pns_upper_hi"].max())
    for ax, label in zip(axes.ravel(), _subgroups(level1), strict=True):
        row = table.loc[label]
        curve = curves.loc[curves["subgroup"] == label]
        ax.axhspan(row["pns_lower"], row["pns_upper"], color=COLORS["pns"], alpha=0.12, lw=0)
        ax.plot(curve["rho"], curve["pns"], color=COLORS["pns"], lw=2, solid_capstyle="round")
        ax.axhline(row["tau"], color=COLORS["tau"], lw=1.5, ls=(0, (5, 3)))
        # Bootstrap whiskers on the two ends of the interval, where the curve lands.
        for x, name in ((1.0, "pns_lower"), (-1.0, "pns_upper")):
            ax.errorbar(
                x,
                row[name],
                yerr=[[row[name] - row[f"{name}_lo"]], [row[f"{name}_hi"] - row[name]]],
                color=COLORS["pns"],
                capsize=3.5,
                lw=1.2,
                marker="o",
                ms=5,
                mfc="white" if x < 0 else COLORS["pns"],
                mec=COLORS["pns"],
                zorder=4,
                clip_on=False,
            )
        n = int(row["n_control"] + row["n_treated"])
        title = _panel_title(label, cut)
        ax.set_title(title if compact else f"{title} (n = {n})", loc="left", fontweight="bold")
        ax.annotate(
            "rank preservation (ρ = 1)",
            xy=(0.9, row["tau"]),
            xytext=(0, -5),
            textcoords="offset points",
            ha="right",
            va="top",
            color="#4A4A4A",
        )
        ax.text(
            0.97,
            0.96,
            f"τ = {row['tau']:.2f} (95% CI {row['tau_lo']:.2f} to {row['tau_hi']:.2f})\n"
            f"benefit between {row['pns_lower']:.2f} and {row['pns_upper']:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            linespacing=1.4,
        )
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(0, np.ceil(top * 10 + 1.5) / 10)
        ax.set_xticks(RHO_TICKS)
        ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    return [
        Line2D([], [], color=COLORS["tau"], lw=1.5, ls=(0, (5, 3)), label="Average effect τ"),
        Line2D([], [], color=COLORS["pns"], lw=2, label="Probability of benefit, PNS(ρ)"),
        Patch(color=COLORS["pns"], alpha=0.12, lw=0, label="Identification interval [L, U]"),
        Line2D(
            [],
            [],
            color=COLORS["pns"],
            lw=1.2,
            marker="o",
            ms=5,
            mfc="white",
            label="95% bootstrap interval of L and of U",
        ),
    ]


def _verdict_text(rho_c: float, share: float) -> str:
    """Panel label for one verdict: its breakdown point and how much of the range it covers."""
    if np.isnan(rho_c):
        return "below 0.5 for every ρ (bounds)"
    if rho_c >= 1.0:
        return "above 0.5 for every ρ (bounds)"
    return f"ρ$_c$ = {rho_c:.2f} ({share:.0%} of range)".replace("-", "−")


def draw_f4a(
    axes: np.ndarray,
    breakdown: pd.DataFrame,
    curves: pd.DataFrame,
    cut: float,
    compact: bool = False,
) -> list:
    """F4(a) panels: PN and PS against rho with the breakdown point rho_c."""
    table = breakdown.set_index("subgroup")
    for ax, label in zip(axes.ravel(), _subgroups(breakdown), strict=True):
        row = table.loc[label]
        curve = curves.loc[curves["subgroup"] == label]
        ax.axvspan(0, row["r_primary"], color=COLORS["range"], alpha=0.16, lw=0)
        ax.axhline(0.5, color=COLORS["muted"], lw=1, ls=(0, (1, 2)))
        lines = []
        for kind in ("pn", "ps"):
            ax.fill_between(
                curve["rho"],
                curve[f"{kind}_lo"],
                curve[f"{kind}_hi"],
                color=COLORS[kind],
                alpha=0.14,
                lw=0,
            )
            ax.plot(curve["rho"], curve[kind], color=COLORS[kind], lw=2, solid_capstyle="round")
            rho_c = row[f"{kind}_rho_c"]
            if not np.isnan(rho_c) and rho_c < 1.0:
                ax.plot(
                    rho_c, 0.5, marker="o", ms=8, mfc=COLORS[kind], mec="white", mew=2, zorder=5
                )
            share = row[f"{kind}_range_share_primary"]
            lines.append(f"{kind.upper()}: {_verdict_text(rho_c, share)}")
        for role in ("sensitivity_low", "sensitivity_high"):
            ax.plot(
                row[f"r_{role}"],
                1.0,
                marker="v",
                ms=6,
                color=COLORS["muted"],
                clip_on=False,
                zorder=6,
            )
        ax.text(
            0.03,
            0.05,
            "\n".join(lines),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            linespacing=1.4,
        )
        ax.set_title(_panel_title(label, cut), loc="left", fontweight="bold")
        ax.set_xlim(-1.03, 1.03)
        ax.set_ylim(0, 1)
        ax.set_xticks(RHO_TICKS)
        ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    return [
        Line2D([], [], color=COLORS["pn"], lw=2, label="PN: treatment was necessary"),
        Line2D([], [], color=COLORS["ps"], lw=2, label="PS: treatment would have sufficed"),
        Line2D(
            [],
            [],
            color=COLORS["muted"],
            lw=0,
            marker="o",
            ms=8,
            mec="white",
            mew=2,
            label="Breakdown point ρ$_c$ (curve crosses 0.5)",
        ),
        Patch(color=COLORS["range"], alpha=0.16, lw=0, label="Plausible range of ρ, [0, r]"),
        Line2D(
            [],
            [],
            color=COLORS["muted"],
            lw=0,
            marker="v",
            ms=6,
            label="Upper end r under lower / higher measurement error",
        ),
    ]


def verdict_counts(breakdown: pd.DataFrame, role: str = "primary") -> dict[str, int]:
    """How many of the PN and PS subgroup verdicts fall in each robustness class."""
    rows = breakdown.loc[breakdown["subgroup"] != ALL_PATIENTS]
    classes = pd.concat([rows[f"pn_class_{role}"], rows[f"ps_class_{role}"]])
    return {name: int((classes == name).sum()) for name in ("whole range", "part", "nowhere")}


def settled_counts(breakdown: pd.DataFrame) -> tuple[int, int]:
    """(verdicts settled by the Tian-Pearl bounds alone, total subgroup verdicts)."""
    rows = breakdown.loc[breakdown["subgroup"] != ALL_PATIENTS]
    settled = int(rows["pn_settled_by_bounds"].sum() + rows["ps_settled_by_bounds"].sum())
    return settled, 2 * len(rows)


def whole_range_span(breakdown: pd.DataFrame) -> tuple[int, int]:
    """Smallest and largest number of whole-range verdicts across the error assumptions."""
    roles = [c.removeprefix("pn_class_") for c in breakdown.columns if c.startswith("pn_class_")]
    counts = [verdict_counts(breakdown, role)["whole range"] for role in roles]
    return min(counts), max(counts)


F1_TITLE = "The data fix τ but not the probability of benefit"
F1_SUBTITLE = (
    "ACTG 175, ZDV + ddI versus ZDV alone, by prior treatment and baseline CD4 count. "
    "Benefit: CD4 rises by week 20 with\nthe combination but would not have risen with ZDV "
    "alone. Every value of ρ fits the trial data equally well."
)
RHO_LABEL = "Dependence between the two potential outcomes, ρ (Gaussian copula)"
F4A_SHORT_TITLE = "Verdicts not settled by the bounds flip at a breakdown point ρ$_c$"


def f4a_title(breakdown: pd.DataFrame) -> str:
    settled, total = settled_counts(breakdown)
    return (
        f"{settled} of {total} individual-level verdicts are settled by the bounds; "
        f"the other {total - settled} flip at a breakdown point ρ$_c$"
    )


def f4a_subtitle(breakdown: pd.DataFrame) -> str:
    low, high = whole_range_span(breakdown)
    text = (
        "PN: for a treated patient whose CD4 rose, was the combination necessary? "
        "PS: for a control patient whose CD4 did not rise, would it have sufficed? "
        "A verdict (probability ≥ 0.5) holds for ρ ≤ ρc; labels give the share of the "
        "plausible range [0, r] on which it holds. Depending on the assumed CD4 measurement "
        f"error, {low} to {high} verdicts hold on the whole range. "
        "Bands: pointwise 95% bootstrap intervals."
    )
    return textwrap.fill(text, width=118).replace("ρc", "ρ$_c$")


def figure_f1(level1: pd.DataFrame, curves: pd.DataFrame, cut: float) -> Figure:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), sharex=True, sharey=True)
    handles = draw_f1(axes, level1, curves, cut)
    fig.suptitle(F1_TITLE, x=0.012, y=0.995, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.012, 0.945, F1_SUBTITLE, ha="left", va="top", color="#4A4A4A", linespacing=1.4)
    fig.supxlabel(RHO_LABEL, fontsize=10, y=0.1)
    fig.supylabel("Probability", fontsize=10, x=0.012)
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.84, bottom=0.19, hspace=0.24, wspace=0.06)
    return fig


def figure_f4a(breakdown: pd.DataFrame, curves: pd.DataFrame, cut: float) -> Figure:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8), sharex=True, sharey=True)
    handles = draw_f4a(axes, breakdown, curves, cut)
    fig.suptitle(
        f4a_title(breakdown), x=0.012, y=0.995, ha="left", fontsize=12.5, fontweight="bold"
    )
    fig.text(
        0.012,
        0.945,
        f4a_subtitle(breakdown),
        ha="left",
        va="top",
        color="#4A4A4A",
        linespacing=1.4,
    )
    fig.supxlabel(RHO_LABEL, fontsize=10, y=0.135)
    fig.supylabel("Probability of causation", fontsize=10, x=0.012)
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.79, bottom=0.225, hspace=0.24, wspace=0.06)
    return fig


def one_pager_caption(level1: pd.DataFrame, breakdown: pd.DataFrame) -> str:
    """Three sentences with the real numbers, for the e-mail one-pager."""
    row = level1.set_index("subgroup").loc[ALL_PATIENTS]
    settled, total = settled_counts(breakdown)
    low, high = whole_range_span(breakdown)
    return (
        f"In ACTG 175, adding ddI to ZDV raised the probability that a patient's CD4 count "
        f"increased by week 20 by {row['tau']:.2f} (95% CI {row['tau_lo']:.2f} to "
        f"{row['tau_hi']:.2f}), and this average effect is the same for every value of ρ. "
        f"The share of patients who individually benefited is only bounded, between "
        f"{row['pns_lower']:.2f} and {row['pns_upper']:.2f} overall: a width of "
        f"{row['width']:.2f} that more patients would not shrink, with rank preservation "
        f"(ρ = 1) sitting at the lower end. "
        f"Whether the treatment was more likely than not necessary (PN) or sufficient (PS) for "
        f"a patient is settled by the bounds in {settled} of {total} subgroup verdicts; the "
        f"other {total - settled} flip at a breakdown point ρc, and {low} to {high} of the "
        f"{total} hold across the whole plausible range of ρ, depending on the assumed CD4 "
        f"measurement error."
    )


def figure_one_pager(
    level1: pd.DataFrame, breakdown: pd.DataFrame, curves: pd.DataFrame, cut: float
) -> Figure:
    """A4 page with F1, F4(a) and a three-sentence caption."""
    fig = plt.figure(figsize=(8.27, 11.69))
    top, bottom, caption = fig.subfigures(3, 1, height_ratios=[1.0, 1.06, 0.3])

    axes = top.subplots(2, 2, sharex=True, sharey=True)
    handles = draw_f1(axes, level1, curves, cut, compact=True)
    top.suptitle(f"A. {F1_TITLE}", x=0.02, y=0.985, ha="left", fontsize=12, fontweight="bold")
    top.supylabel("Probability", fontsize=10, x=0.015)
    top.supxlabel(RHO_LABEL, fontsize=10, y=0.115)
    top.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    top.subplots_adjust(left=0.1, right=0.97, top=0.89, bottom=0.215, hspace=0.28, wspace=0.08)

    axes = bottom.subplots(2, 2, sharex=True, sharey=True)
    handles = draw_f4a(axes, breakdown, curves, cut, compact=True)
    bottom.suptitle(
        f"B. {F4A_SHORT_TITLE}",
        x=0.02,
        y=0.985,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    bottom.supylabel("Probability of causation", fontsize=10, x=0.015)
    bottom.supxlabel(RHO_LABEL, fontsize=10, y=0.15)
    bottom.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    bottom.subplots_adjust(left=0.1, right=0.97, top=0.89, bottom=0.25, hspace=0.28, wspace=0.08)

    body = textwrap.fill(one_pager_caption(level1, breakdown), width=112)
    note = textwrap.fill(
        "Panels are subgroups by prior antiretroviral treatment and baseline CD4 count "
        "(cells/mm³). Shaded bands around PN and PS are pointwise 95% bootstrap intervals. "
        "Methodological illustration on a 1990s trial; not clinical guidance.",
        width=112,
    )
    caption.text(
        0.04,
        0.97,
        body.replace("ρc", "ρ$_c$") + "\n\n" + note,
        ha="left",
        va="top",
        fontsize=10,
        linespacing=1.45,
    )
    return fig


def figure_f2(summary: pd.DataFrame, cut: float) -> Figure:
    """F2: sample uncertainty shrinks with n, nonID uncertainty does not."""
    pooled = (
        summary.groupby(["subgroup", "n"], sort=False)[
            ["ci_width_lower", "ci_width_upper", "width_mean"]
        ]
        .mean()
        .reset_index()
    )
    labels = [s for s in pooled["subgroup"].unique() if s != ALL_PATIENTS]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), sharex=True, sharey=True)
    for ax, label in zip(axes.ravel(), labels, strict=True):
        block = pooled[pooled["subgroup"] == label].sort_values("n")
        n = block["n"].to_numpy(dtype=float)
        reference = block["ci_width_lower"].iloc[0] * np.sqrt(n[0] / n)
        ax.plot(n, reference, color="#B0B0B0", lw=1, ls=(0, (1, 2)))
        ax.plot(n, block["ci_width_lower"], color=COLORS["muted"], lw=2, marker="o", ms=7)
        ax.plot(
            n,
            block["ci_width_upper"],
            color=COLORS["muted"],
            lw=2,
            ls=(0, (5, 3)),
            marker="s",
            ms=6,
            mfc="white",
        )
        ax.plot(n, block["width_mean"], color=COLORS["pns"], lw=2.5, marker="D", ms=6)
        ax.annotate(
            f"U − L = {block['width_mean'].iloc[-1]:.2f}",
            xy=(n[-1], block["width_mean"].iloc[-1]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="right",
            va="bottom",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(_panel_title(label, cut), loc="left", fontweight="bold")
        ax.set_xticks(n)
        ax.set_xticklabels([f"{int(v):,}" for v in n])
        ax.minorticks_off()
        ax.set_yticks([0.01, 0.03, 0.1, 0.3])
        ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3"])
        ax.set_ylim(0.006, 0.6)
    handles = [
        Line2D(
            [],
            [],
            color=COLORS["pns"],
            lw=2.5,
            marker="D",
            ms=6,
            label="NonID uncertainty: width of the identification interval, U − L",
        ),
        Line2D(
            [],
            [],
            color=COLORS["muted"],
            lw=2,
            marker="o",
            ms=7,
            label="Sample uncertainty: width of the 95% CI of L",
        ),
        Line2D(
            [],
            [],
            color=COLORS["muted"],
            lw=2,
            ls=(0, (5, 3)),
            marker="s",
            ms=6,
            mfc="white",
            label="Sample uncertainty: width of the 95% CI of U",
        ),
        Line2D([], [], color="#B0B0B0", lw=1, ls=(0, (1, 2)), label="Reference slope, 1/√n"),
    ]
    fig.suptitle(
        "More patients shrink the sample uncertainty, never the nonID uncertainty",
        x=0.012,
        y=0.995,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.012,
        0.945,
        "Simulated trials calibrated on the ACTG 175 event rates, at 1, 10 and 100 times the "
        "real sample size (300 repetitions each).\nResults for ρ = 0, 0.5 and 1 are "
        "statistically indistinguishable and are averaged. Both axes are logarithmic.",
        ha="left",
        va="top",
        color="#4A4A4A",
        linespacing=1.4,
    )
    fig.supxlabel("Number of patients in the trial, n", fontsize=10, y=0.135)
    fig.supylabel("Width (probability scale)", fontsize=10, x=0.012)
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.84, bottom=0.215, hspace=0.24, wspace=0.06)
    return fig


def figure_f5(level1: pd.DataFrame, cut: float) -> Figure:
    """F5: average effect, PNS interval and Harm interval side by side, by subgroup."""
    rows = level1.iloc[::-1].reset_index(drop=True)
    names = [
        "All patients" if s == ALL_PATIENTS else _panel_title(s, cut) for s in rows["subgroup"]
    ]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.9), sharey=True, sharex=True)
    ax = axes[0]
    ax.errorbar(
        rows["tau"],
        y,
        xerr=[rows["tau"] - rows["tau_lo"], rows["tau_hi"] - rows["tau"]],
        fmt="o",
        color=COLORS["tau"],
        ms=6,
        lw=1.5,
        capsize=3,
    )
    ax.set_title("Average effect τ", loc="left", fontweight="bold")
    for ax, key, title in (
        (axes[1], "pns", "Probability of benefit (PNS)"),
        (axes[2], "harm", "Probability of harm"),
    ):
        ax.hlines(
            y,
            rows[f"{key}_conservative_lo"],
            rows[f"{key}_conservative_hi"],
            color=COLORS[key],
            lw=1.5,
        )
        ax.barh(
            y,
            rows[f"{key}_upper"] - rows[f"{key}_lower"],
            left=rows[f"{key}_lower"],
            height=0.42,
            color=COLORS[key],
            alpha=0.55,
            lw=0,
        )
        ax.set_title(title, loc="left", fontweight="bold")
    for ax in axes:
        ax.axvline(0, color="#8A8A8A", lw=0.8)
        ax.grid(axis="x", color="#E6E6E6", lw=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-0.03, 0.68)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names)
    axes[0].tick_params(axis="y", length=0)
    harm_top = float(level1.set_index("subgroup").loc[ALL_PATIENTS, "harm_upper"])
    fig.suptitle(
        "A clearly positive average effect cannot exclude harm to as many as "
        f"{harm_top:.0%} of patients",
        x=0.012,
        y=0.995,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.012,
        0.93,
        "ACTG 175, ZDV + ddI versus ZDV alone; outcome: CD4 count rose by week 20.\n"
        "Harm: CD4 would have risen with ZDV alone but not with the combination.",
        ha="left",
        va="top",
        color="#4A4A4A",
    )
    handles = [
        Line2D(
            [],
            [],
            color=COLORS["tau"],
            lw=1.5,
            marker="o",
            ms=6,
            label="Estimate with 95% bootstrap interval",
        ),
        Patch(color=COLORS["muted"], alpha=0.55, lw=0, label="Identification interval [L, U]"),
        Line2D(
            [],
            [],
            color=COLORS["muted"],
            lw=1.5,
            label="Both uncertainties: lower CI limit of L to upper CI limit of U",
        ),
    ]
    fig.supxlabel("Probability", fontsize=10, y=0.115)
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.27, right=0.985, top=0.76, bottom=0.25, wspace=0.08)
    return fig
