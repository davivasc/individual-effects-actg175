"""Draw the figures from the CSV files in results/ (no analysis is rerun here)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ite_bounds import plots  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def main() -> None:
    plots.set_style()
    checks = json.loads((RESULTS / "data_checks.json").read_text())
    cut = checks["subgroups"]["cd40_cut_points"][0]
    level1 = pd.read_csv(RESULTS / "level1_y_up.csv")
    breakdown = pd.read_csv(RESULTS / "breakdown_binary.csv")
    curves = pd.read_csv(RESULTS / "curves_binary.csv")

    simulation = pd.read_csv(RESULTS / "sim_binary_summary.csv")
    continuous = pd.read_csv(RESULTS / "sim_continuous_summary.csv")
    ranges = pd.read_csv(RESULTS / "breakdown_binary.csv")
    ranges = ranges[ranges["subgroup"] != plots.ALL_PATIENTS]
    shares = pd.read_csv(RESULTS / "level2_class_shares.csv")
    patients = pd.read_csv(RESULTS / "level2_patients.csv")
    rank_summary = pd.read_csv(RESULTS / "level2_rank_summary.csv")
    level2_checks = json.loads((RESULTS / "level2_checks.json").read_text())
    lower_end = pd.read_csv(RESULTS / "level2_lower_end.csv")

    figures = {
        "F2_sample_vs_nonid": plots.figure_f2(simulation, cut),
        "F5_effects_and_bounds": plots.figure_f5(level1, cut),
        "F3_ite_guess_error": plots.figure_f3(continuous, ranges),
        "F4b_breakdown_continuous": plots.figure_f4b(shares, level2_checks, cut),
        "F6_lower_end_and_intervals": plots.figure_f6(lower_end, patients),
        "A1_rank_preserved_ite": plots.figure_rank_ite(patients, rank_summary, cut),
        "F1_tau_fixed_pns_not": plots.figure_f1(level1, curves, cut),
        "F4a_breakdown_binary": plots.figure_f4a(breakdown, curves, cut),
        "one_pager": plots.figure_one_pager(level1, breakdown, curves, cut),
    }
    for name, fig in figures.items():
        plots.save_figure(fig, FIGURES, name)
        plt.close(fig)
        print(f"wrote figures/{name}.png and .pdf")
    (FIGURES / "one_pager_caption.txt").write_text(
        plots.one_pager_caption(level1, breakdown) + "\n"
    )


if __name__ == "__main__":
    main()
