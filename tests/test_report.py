"""README and report are rendered from templates; no number is typed by hand."""

from pathlib import Path

import pandas as pd
import pytest

from ite_bounds import report

ROOT = Path(__file__).resolve().parents[1]


def test_render_fills_placeholders_and_rejects_unknown_keys():
    assert report.render("a <<x>> b <<y_raw>>", {"x": "1%", "y_raw": "2%"}) == "a 1% b 2%"
    with pytest.raises(KeyError):
        report.render("<<missing>>", {})


def test_latex_escape_applies_to_values_but_not_to_raw_blocks():
    text = report.render(
        "<<x>> <<y_raw>>", {"x": "5% of ρ ≤ −0.1", "y_raw": r"\%"}, report.latex_escape
    )
    assert text == r"5\% of $\rho$ $\le$ $-$0.1 \%"


def test_latex_table_has_one_row_per_record():
    frame = pd.DataFrame({"Subgroup": ["a & b", "c"], "Share": ["5%", "10%"]})
    table = report.latex_table(frame)
    assert table.count(r"\\") == 3
    assert r"a \& b & 5\%" in table


@pytest.mark.skipif(not (ROOT / "results" / "level2_checks.json").exists(), reason="no results")
def test_readme_matches_its_template_and_the_results():
    numbers = report.key_numbers(ROOT)
    template = (ROOT / "report" / "README.template.md").read_text()
    rendered = report.render(template, numbers)
    assert "<<" not in rendered
    assert rendered == (ROOT / "README.md").read_text()
    # Spot checks against the result files themselves.
    level1 = pd.read_csv(ROOT / "results" / "level1_y_up.csv").set_index("subgroup")
    assert numbers["tau_all"] == f"{level1.loc['all patients', 'tau']:.2f}"
    assert numbers["width_all"] == f"{level1.loc['all patients', 'width']:.2f}"
    assert int(numbers["verdicts_settled"]) + int(numbers["verdicts_flip"]) == 8
