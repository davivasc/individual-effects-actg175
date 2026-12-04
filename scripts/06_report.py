"""Render the README and the LaTeX report from their templates and results/."""

from __future__ import annotations

from pathlib import Path

from ite_bounds import report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    numbers = report.key_numbers(ROOT)
    # Sentences in the templates that are worded for the results as they came out.
    fixed_wording = {
        "n_exceptions": "0",  # "exactly the patients on the favourable side of the median"
        "n_near_corner": "0",  # "no subgroup is flagged as near a corner"
        "ties_at_one": "0",
        "n_mismatch_without_crossing": "0",  # the proposition behind the whole-range reading
    }
    for key, expected in fixed_wording.items():
        if numbers[key] != expected:
            raise SystemExit(f"{key} is {numbers[key]}, not {expected}: revise the templates")
    if numbers["forest_agree"].split(" of ")[0] != numbers["forest_agree"].split(" of ")[1]:
        raise SystemExit("the forest no longer agrees in every row: revise the templates")
    # "Nowhere stays at X% for every lower end" and "the lower end decides".
    import pandas as pd

    lower_end = pd.read_csv(ROOT / "results" / "level2_lower_end.csv")
    pooled = lower_end[(lower_end["subgroup"] == report.ALL) & (lower_end["role"] == "primary")]
    if pooled["share_nowhere"].dropna().nunique() != 1:
        raise SystemExit("the 'nowhere' share now depends on the lower end: revise the templates")
    if not report.plots.f6_title(lower_end).startswith("The lower end"):
        raise SystemExit("the lower end no longer dominates: revise the templates")
    readme = report.render((ROOT / "report" / "README.template.md").read_text(), numbers)
    (ROOT / "README.md").write_text(readme)
    print("wrote README.md")
    template = ROOT / "report" / "report.template.tex"
    if template.exists():
        tex = report.render(template.read_text(), numbers, report.latex_escape)
        (ROOT / "report" / "report.tex").write_text(tex)
        print("wrote report/report.tex")


if __name__ == "__main__":
    main()
