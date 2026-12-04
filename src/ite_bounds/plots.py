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
    # No creation date, so that rerunning the pipeline leaves the file unchanged.
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})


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
        # The label points at the curve's end (PNS = L at rho = 1), not at the tau line.
        ax.annotate(
            "rank preservation (ρ = 1)",
            xy=(1.0, row["pns_lower"]),
            xytext=(-62, -22),
            textcoords="offset points",
            ha="right",
            va="center",
            color="#4A4A4A",
            arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.8, shrinkB=5),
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


# ---------------------------------------------------------------------------
# M5: per-patient robustness classes (F4b), simulation of the ITE guesses (F3)
# and the distribution of rank-preserved effects (appendix).
# ---------------------------------------------------------------------------

CLASS_COLORS = {
    "every_rho": "#0072B2",
    "whole_not_every": "#56B4E9",
    "part": "#C8C8C8",
    "nowhere": "#6B6B6B",
}
CLASS_LABELS = {
    "every_rho": "Holds for every ρ in [−1, 1]",
    "whole_not_every": "Holds on the whole plausible range [0, r], not for every ρ",
    "part": "Holds on part of the plausible range",
    "nowhere": "Holds nowhere on the plausible range",
}
METHOD_COLORS = {"rank preservation": "#56B4E9", "subgroup CATE": COLORS["tau"]}


def _pct(value: float) -> str:
    return f"{100 * value:.0f}%"


def f4b_title(shares: pd.DataFrame, role: str = "primary") -> str:
    row = shares[
        (shares["subgroup"] == ALL_PATIENTS) & (shares["arm"] == "both") & (shares["role"] == role)
    ].iloc[0]
    return (
        f"For {_pct(row['share_whole_range'])} of patients, 'benefit more likely than not' "
        "holds across the whole plausible range of ρ"
    )


def f4b_subtitle(shares: pd.DataFrame, checks: dict, role: str = "primary") -> str:
    pooled = shares[(shares["subgroup"] == ALL_PATIENTS) & (shares["arm"] == "both")]
    span = pooled["share_whole_range"]
    low, high = _pct(span.min()), _pct(span.max())
    across = f"{low}" if low == high else f"{low} to {high}"
    same_set = (
        checks["whole_range_but_not_favourable_side"] == 0
        and checks["favourable_side_but_not_whole_range"] == 0
    )
    reading = (
        "These are exactly the patients whose own change lies on the favourable side of the "
        "other arm's median, which is the verdict at ρ = 0."
        if same_set
        else "Most of these patients have a change on the favourable side of the other arm's "
        "median."
    )
    text = (
        "ACTG 175, change in CD4 count from baseline to week 20; verdict per patient, given the "
        f"patient's own change, within subgroup. {reading} The share is {across} under the three "
        "assumptions about CD4 measurement error."
    )
    return textwrap.fill(text, 118)


def figure_f4b(shares: pd.DataFrame, checks: dict, cut: float, role: str = "primary") -> Figure:
    """F4, panel (b): robustness classes of the per-patient verdict, stacked bars."""
    table = shares[(shares["arm"] == "both") & (shares["role"] == role)].reset_index(drop=True)
    labels = [
        "All patients" if s == ALL_PATIENTS else _panel_title(s, cut) for s in table["subgroup"]
    ]
    segments = {
        "every_rho": table["share_every_rho"].to_numpy(),
        "whole_not_every": (table["share_whole_range"] - table["share_every_rho"]).to_numpy(),
        "part": table["share_part"].to_numpy(),
        "nowhere": table["share_nowhere"].to_numpy(),
    }
    fig, ax = plt.subplots(figsize=(10, 4.9))
    y = np.arange(len(table))[::-1]
    left = np.zeros(len(table))
    for name, values in segments.items():
        ax.barh(
            y, values, left=left, height=0.62, color=CLASS_COLORS[name], edgecolor="white", lw=2
        )
        dark = name in ("every_rho", "nowhere")
        for yi, start, value in zip(y, left, values, strict=True):
            if value >= 0.045:
                ax.text(
                    start + value / 2,
                    yi,
                    _pct(value),
                    ha="center",
                    va="center",
                    color="white" if dark else INK,
                    fontsize=10,
                )
        left = left + values
    for yi, (_, row) in zip(y, table.iterrows(), strict=True):
        ax.text(
            1.015,
            yi,
            f"{_pct(row['share_whole_range'])} "
            f"({_pct(row['share_whole_range_lo'])} to {_pct(row['share_whole_range_hi'])})",
            ha="left",
            va="center",
        )
    ax.text(1.015, y[0] + 0.62, "Whole range\n(95% CI)", ha="left", va="bottom", color="#4A4A4A")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of patients in the subgroup")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [
        Patch(facecolor=CLASS_COLORS[name], label=CLASS_LABELS[name]) for name in CLASS_COLORS
    ]
    fig.suptitle(
        f4b_title(shares, role), x=0.012, y=0.985, ha="left", fontsize=12.5, fontweight="bold"
    )
    fig.text(
        0.012,
        0.915,
        f4b_subtitle(shares, checks, role),
        ha="left",
        va="top",
        color="#4A4A4A",
        linespacing=1.4,
    )
    fig.legend(handles=handles, loc="lower left", ncol=2, bbox_to_anchor=(0.012, 0.0))
    fig.subplots_adjust(left=0.245, right=0.83, top=0.70, bottom=0.27)
    return fig


def f3_title(summary: pd.DataFrame) -> str:
    pooled = summary[summary["subgroup"] == ALL_PATIENTS].pivot(
        index="rho", columns="method", values="rmse"
    )
    ratio = pooled["rank preservation"] / pooled["subgroup CATE"]
    if ratio.loc[1.0] < 0.8 and ratio.loc[0.5] > 0.95:
        return "Rank preservation beats the subgroup average only when ρ is close to 1"
    return "Error of two guesses of the individual effect, by the dependence ρ"


def figure_f3(summary: pd.DataFrame, ranges: pd.DataFrame) -> Figure:
    """F3: RMSE of the two ITE guesses and their ratio, against the simulated truth."""
    pooled = summary[summary["subgroup"] == ALL_PATIENTS]
    r_mean = float(ranges["r_primary"].mean())
    n_rep = int(pooled["n_repetitions"].iloc[0])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharex=True)
    names = {"rank preservation": "Rank preservation", "subgroup CATE": "Subgroup average effect"}
    for ax in axes:
        ax.axvspan(0, r_mean, color=COLORS["range"], alpha=0.18, lw=0)
    for method, color in METHOD_COLORS.items():
        block = pooled[pooled["method"] == method].sort_values("rho")
        style = dict(color=color, lw=2.5 if method == "rank preservation" else 2)
        if method == "subgroup CATE":
            style["ls"] = (0, (5, 3))
        axes[0].plot(block["rho"], block["rmse"], **style)
        end = block.iloc[-1]
        axes[0].annotate(
            f"{names[method]}: {end['rmse']:.0f} at ρ = 1",
            xy=(1.0, end["rmse"]),
            xytext=(-0.95, 75 if method == "subgroup CATE" else 35),
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.8, shrinkB=4),
        )
    # Right panel: the ratio of the two errors, which the left panel hides at this scale.
    wide = pooled.pivot(index="rho", columns="method", values="rmse").sort_index()
    ratio = wide["rank preservation"] / wide["subgroup CATE"]
    axes[1].axhline(1.0, color=COLORS["tau"], lw=1.2, ls=(0, (5, 3)))
    axes[1].plot(ratio.index, ratio.to_numpy(), color=METHOD_COLORS["rank preservation"], lw=2.5)
    inside = ratio[(ratio.index >= 0) & (ratio.index <= r_mean + 1e-9)]
    best = float(inside.min())
    axes[1].annotate(
        f"Within the plausible range\nthe gain is at most {100 * (1 - best):.0f}%",
        xy=(float(inside.idxmin()), best),
        xytext=(-0.95, 0.72),
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.8),
    )
    axes[0].set_title("Error of the guessed individual effect", loc="left", fontweight="bold")
    axes[1].set_title(
        "Rank preservation relative to the subgroup average", loc="left", fontweight="bold"
    )
    axes[0].set_ylabel("RMSE (cells/mm³)")
    axes[0].set_ylim(0, None)
    axes[1].set_ylim(0.5, 1.1)
    axes[1].set_ylabel("RMSE ratio, rank / average")
    for ax in axes:
        ax.set_xticks(RHO_TICKS)
        ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
        ax.set_xlim(-1.03, 1.03)
    handles = [
        Line2D(
            [],
            [],
            color=METHOD_COLORS["rank preservation"],
            lw=2.5,
            label="Rank preservation (Level 2 procedure)",
        ),
        Line2D(
            [],
            [],
            color=METHOD_COLORS["subgroup CATE"],
            lw=2,
            ls=(0, (5, 3)),
            label="Subgroup average effect, used for every patient",
        ),
        Patch(
            facecolor=COLORS["range"],
            alpha=0.18,
            label=f"Plausible range of ρ, [0, r] (mean r = {r_mean:.2f})",
        ),
    ]
    fig.suptitle(f3_title(summary), x=0.012, y=0.985, ha="left", fontsize=14, fontweight="bold")
    fig.text(
        0.012,
        0.915,
        "Simulated trials with the ACTG 175 distributions of the change in CD4 count and an "
        f"invented dependence ρ\n(n = {int(pooled['n'].iloc[0]):,}; {n_rep} repetitions per value "
        "of ρ). The true individual effect is known by construction.",
        ha="left",
        va="top",
        color="#4A4A4A",
        linespacing=1.4,
    )
    fig.supxlabel(RHO_LABEL, fontsize=10, y=0.2)
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.74, bottom=0.31, wspace=0.22)
    return fig


def figure_rank_ite(patients: pd.DataFrame, rank_summary: pd.DataFrame, cut: float) -> Figure:
    """Appendix: distribution of the rank-preserved individual effects by subgroup."""
    labels = list(dict.fromkeys(patients["subgroup"]))
    order = [s for s in rank_summary["subgroup"].unique() if s in labels]
    low, high = np.quantile(patients["ite_rank"], [0.005, 0.995])
    bins = np.linspace(np.floor(low / 10) * 10, np.ceil(high / 10) * 10, 41)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey=True)
    for ax, label in zip(axes.ravel(), order, strict=True):
        block = patients[patients["subgroup"] == label]
        row = rank_summary[(rank_summary["subgroup"] == label) & (rank_summary["arm"] == "both")]
        row = row.iloc[0]
        ax.hist(
            np.clip(block["ite_rank"], bins[0], bins[-1]),
            bins=bins,
            color=METHOD_COLORS["rank preservation"],
            edgecolor="white",
            lw=0.5,
        )
        ax.axvline(0, color="#8A8A8A", lw=1)
        ax.axvline(row["mean_ite_rank"], color=COLORS["tau"], lw=1.5, ls=(0, (5, 3)))
        ax.set_title(_panel_title(label, cut), loc="left", fontweight="bold")
        ax.text(
            0.98,
            0.95,
            f"mean {row['mean_ite_rank']:.0f}\n"
            f"difference in means {row['difference']:.0f}\n"
            f"{_pct(row['share_ite_positive_rank'])} above zero",
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
    handles = [
        Patch(
            facecolor=METHOD_COLORS["rank preservation"],
            label="Patients (both arms), effect imputed under rank preservation",
        ),
        Line2D([], [], color=COLORS["tau"], lw=1.5, ls=(0, (5, 3)), label="Mean"),
    ]
    fig.suptitle(
        "Under rank preservation nearly every imputed individual effect is positive",
        x=0.012,
        y=0.99,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.012,
        0.935,
        "Valid only under rank preservation (ρ = 1), which the plausible range excludes: a "
        "reference point, not an estimate.\nValues beyond the axis limits are gathered in the "
        "outermost bars.",
        ha="left",
        va="top",
        color="#4A4A4A",
        linespacing=1.4,
    )
    fig.supxlabel(
        "Imputed individual effect on the change in CD4 count (cells/mm³)", fontsize=10, y=0.1
    )
    fig.supylabel("Number of patients", fontsize=10, x=0.012)
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.18, hspace=0.24, wspace=0.06)
    return fig


# ---------------------------------------------------------------------------
# After M7: sensitivity to the lower end of the plausible range, and the
# per-patient range of P(benefit) over [0, r] (F6).
# ---------------------------------------------------------------------------

ROLE_STYLES = {
    "primary": dict(color="#0072B2", lw=2.4, label="CV 13.7% (primary)"),
    "sensitivity_low": dict(color="#56B4E9", lw=1.6, ls=(0, (5, 3)), label="CV 5.3%"),
    "sensitivity_high": dict(color="#6B6B6B", lw=1.6, ls=(0, (1, 2)), label="CV 25%"),
}
INTERVAL_COLORS = {"whole range": "#0072B2", "part": "#A8A8A8", "nowhere": "#3A3A3A"}


def _pooled_lower_end(lower_end: pd.DataFrame, role: str) -> pd.DataFrame:
    block = lower_end[(lower_end["subgroup"] == ALL_PATIENTS) & (lower_end["role"] == role)]
    return block.sort_values("lower").set_index("lower")


def f6_title(lower_end: pd.DataFrame) -> str:
    """States that the lower end decides only when the numbers show it."""
    primary = _pooled_lower_end(lower_end, "primary")["share_whole_range"]
    by_lower = float(primary.loc[0.5] - primary.loc[-0.5])
    at_zero = [
        float(_pooled_lower_end(lower_end, role)["share_whole_range"].loc[0.0])
        for role in lower_end["role"].unique()
    ]
    by_upper = max(at_zero) - min(at_zero)
    if by_lower > 5 * by_upper:
        return (
            "The lower end of the plausible range, not its upper end, decides which verdicts hold"
        )
    return "Robust verdicts by the lower end of the plausible range of ρ"


def figure_f6(lower_end: pd.DataFrame, patients: pd.DataFrame, role: str = "primary") -> Figure:
    """F6: (a) whole-range share against the lower end; (b) per-patient P(benefit) ranges."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.0), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    for name, style in ROLE_STYLES.items():
        block = _pooled_lower_end(lower_end, name)
        ax.plot(block.index, block["share_whole_range"], **style)
        if name == role:
            ax.fill_between(
                block.index,
                block["share_whole_range_lo"],
                block["share_whole_range_hi"],
                color=style["color"],
                alpha=0.15,
                lw=0,
            )
    primary = _pooled_lower_end(lower_end, role)
    ax.axvline(0.0, color=COLORS["muted"], lw=1)
    ax.annotate(
        f"used: lower end 0\n{_pct(primary.loc[0.0, 'share_whole_range'])} of patients",
        xy=(0.0, primary.loc[0.0, "share_whole_range"]),
        xytext=(-0.97, 0.9),
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.8),
    )
    for x in (-0.5, 0.5):
        ax.plot(x, primary.loc[x, "share_whole_range"], "o", color=ROLE_STYLES[role]["color"], ms=4)
        ax.annotate(
            _pct(primary.loc[x, "share_whole_range"]),
            xy=(x, primary.loc[x, "share_whole_range"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
        )
    ax.set_xlim(-1.02, 0.78)
    ax.set_ylim(0.5, 1.0)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_yticklabels(["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.set_xlabel("Lower end of the plausible range of ρ")
    ax.set_ylabel("Patients for whom 'benefit more likely'\nholds on the whole range")
    ax.set_title("(a) Moving the lower end", loc="left", fontweight="bold")
    ax.legend(loc="lower right", title="Upper end r from CD4 error", title_fontsize=9.5)

    ax = axes[1]
    order = patients.sort_values(["p_benefit_at_0", "row"]).reset_index(drop=True)
    x = np.arange(len(order))
    classes = order[f"class_{role}"].to_numpy()
    for name, color in INTERVAL_COLORS.items():
        mask = classes == name
        ax.vlines(
            x[mask],
            order.loc[mask, f"p_benefit_min_{role}"],
            order.loc[mask, f"p_benefit_max_{role}"],
            color=color,
            lw=0.6,
            label=f"{name[0].upper()}{name[1:]}",
        )
    ax.plot(x, order["p_benefit_at_0"], color=INK, lw=0.9, label="Value at ρ = 0")
    ax.axhline(0.5, color=COLORS["muted"], lw=1, ls=(0, (1, 2)))
    ax.set_xlim(-5, len(order) + 5)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel(f"Patients ({len(order):,}), ordered by P(benefit) at ρ = 0")
    ax.set_ylabel("P(benefit | own change, ρ) for ρ in [0, r]")
    ax.set_title(
        "(b) Range of each patient's probability of benefit", loc="left", fontweight="bold"
    )
    ax.grid(False)
    handles = [
        Line2D([], [], color=color, lw=3, label=f"{name[0].upper()}{name[1:]}")
        for name, color in INTERVAL_COLORS.items()
    ]
    handles.append(Line2D([], [], color=INK, lw=1, label="Value at ρ = 0"))
    ax.legend(handles=handles, loc="lower right", title="Verdict on [0, r]", title_fontsize=9.5)

    width = order[f"p_benefit_max_{role}"] - order[f"p_benefit_min_{role}"]
    fig.suptitle(f6_title(lower_end), x=0.012, y=0.995, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(
        0.012,
        0.925,
        textwrap.fill(
            "ACTG 175, change in CD4 count to week 20, per patient within subgroup, Gaussian "
            "copula. (a) The upper end r barely matters; the lower end, an assumption, moves the "
            "share widely. (b) Over [0, r] the probability of benefit moves by a median of "
            f"{width.median():.2f} (10% of patients: more than {width.quantile(0.9):.2f}).",
            125,
        ),
        ha="left",
        va="top",
        color="#4A4A4A",
        linespacing=1.4,
    )
    fig.subplots_adjust(left=0.09, right=0.985, top=0.77, bottom=0.12, wspace=0.28)
    return fig
