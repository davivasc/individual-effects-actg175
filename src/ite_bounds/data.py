"""ACTG 175 loading, outcomes, subgroups and design checks.

This module has no dependency on the rest of the package so that it can be
imported on its own. Column names follow the UCI release (dataset id 890).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# Baseline covariates used for heterogeneity analysis.
BASELINE_COVARIATES: tuple[str, ...] = (
    "age",
    "wtkg",
    "hemo",
    "homo",
    "drugs",
    "karnof",
    "oprior",
    "z30",
    "preanti",
    "race",
    "gender",
    "str2",
    "symptom",
    "cd40",
    "cd80",
)

# Measured after randomization: never valid as covariates.
POST_RANDOMIZATION: tuple[str, ...] = ("cd420", "cd820", "offtrt", "cid", "time")

# Deterministic functions of the treatment arm.
TREATMENT_COLUMNS: tuple[str, ...] = ("trt", "treat")

EXPECTED_COLUMNS: tuple[str, ...] = (
    "pidnum",
    "cid",
    "time",
    "trt",
    "age",
    "wtkg",
    "hemo",
    "homo",
    "drugs",
    "karnof",
    "oprior",
    "z30",
    "zprior",
    "preanti",
    "race",
    "gender",
    "str2",
    "strat",
    "symptom",
    "treat",
    "offtrt",
    "cd40",
    "cd420",
    "cd80",
    "cd820",
)

STR2_LABELS = {0: "naive", 1: "experienced"}


def sha256_of_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_actg175(csv_path: str | Path, uci_id: int = 890) -> pd.DataFrame:
    """Fetch ACTG 175 from the UCI repository and store a raw CSV copy."""
    from ucimlrepo import fetch_ucirepo  # imported lazily: needs network access

    original = fetch_ucirepo(id=uci_id).data.original
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    original.to_csv(csv_path, index=False)
    return original


def load_actg175(csv_path: str | Path, expected_sha256: str | None = None) -> pd.DataFrame:
    """Read the stored raw CSV, checking its hash and its columns."""
    if expected_sha256 is not None:
        actual = sha256_of_file(csv_path)
        if actual != expected_sha256:
            raise ValueError(f"raw data hash mismatch: expected {expected_sha256}, got {actual}")
    frame = pd.read_csv(csv_path)
    missing = set(EXPECTED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"raw data is missing expected columns: {sorted(missing)}")
    return frame


def two_arm_sample(frame: pd.DataFrame, control_arm: int = 0, treated_arm: int = 1) -> pd.DataFrame:
    """Keep the two arms of interest and add the treatment indicator ``T``."""
    out = frame.loc[frame["trt"].isin([control_arm, treated_arm])].copy()
    out["T"] = (out["trt"] == treated_arm).astype(int)
    return out.reset_index(drop=True)


def add_outcomes(frame: pd.DataFrame, drop_fraction: float = 0.5) -> pd.DataFrame:
    """Add the continuous outcome and the two binary outcomes (1 = good).

    ``delta``      change in CD4 count from baseline to week 20 (cells/mm^3)
    ``y_up``       primary: CD4 increased, ``delta > 0`` (``delta = 0`` counts as 0)
    ``y_no_drop``  sensitivity: no drop of ``drop_fraction`` or more by week 20
    """
    out = frame.copy()
    out["delta"] = out["cd420"] - out["cd40"]
    out["y_up"] = (out["delta"] > 0).astype(int)
    out["y_no_drop"] = (out["cd420"] >= drop_fraction * out["cd40"]).astype(int)
    return out


def baseline_covariates(frame: pd.DataFrame) -> list[str]:
    """Baseline covariates present in ``frame``, dropping constant columns."""
    forbidden = set(POST_RANDOMIZATION) | set(TREATMENT_COLUMNS)
    if forbidden & set(BASELINE_COVARIATES):
        raise AssertionError("post-randomization variable listed as a covariate")
    return [c for c in BASELINE_COVARIATES if c in frame.columns and frame[c].nunique() > 1]


def cd4_bin_edges(cd40: pd.Series, n_bins: int) -> np.ndarray:
    """Interior cut points splitting baseline CD4 into ``n_bins`` quantile bins."""
    probabilities = np.arange(1, n_bins) / n_bins
    return np.quantile(cd40.to_numpy(dtype=float), probabilities)


def _cd4_bin_labels(n_bins: int) -> list[str]:
    if n_bins == 3:
        return ["low", "mid", "high"]
    if n_bins == 2:
        return ["low", "high"]
    raise ValueError("only 2 or 3 baseline CD4 bins are supported")


def _assign_subgroups(frame: pd.DataFrame, n_bins: int) -> tuple[pd.Series, np.ndarray]:
    edges = cd4_bin_edges(frame["cd40"], n_bins)
    # A value equal to a cut point goes to the lower bin.
    bin_index = np.searchsorted(edges, frame["cd40"].to_numpy(dtype=float), side="left")
    bin_labels = np.array(_cd4_bin_labels(n_bins))[bin_index]
    history = frame["str2"].map(STR2_LABELS)
    labels = history.str.cat(bin_labels, sep=" / CD4 ")
    order = [f"{h} / CD4 {b}" for h in STR2_LABELS.values() for b in _cd4_bin_labels(n_bins)]
    return pd.Categorical(labels, categories=order, ordered=True), edges


def subgroup_sizes(frame: pd.DataFrame) -> pd.DataFrame:
    """Number of patients per subgroup and arm."""
    table = pd.crosstab(frame["subgroup"], frame["T"], dropna=False)
    table = table.reindex(columns=[0, 1], fill_value=0)
    table.columns = ["n_control", "n_treated"]
    return table


def add_subgroups(
    frame: pd.DataFrame, min_cell_per_arm: int = 60, n_bins: int = 3
) -> tuple[pd.DataFrame, dict]:
    """Add the pre-specified subgroups: antiretroviral history x baseline CD4.

    Baseline CD4 is cut at its quantiles in the analysis sample (both arms).
    If any cell has fewer than ``min_cell_per_arm`` patients in either arm, the
    rule falls back to a median split. The rule uses baseline data and arm sizes
    only, never outcomes.
    """
    out = frame.copy()
    out["subgroup"], edges = _assign_subgroups(out, n_bins)
    smallest = int(subgroup_sizes(out).to_numpy().min())
    used_bins = n_bins
    if smallest < min_cell_per_arm and n_bins > 2:
        used_bins = 2
        out["subgroup"], edges = _assign_subgroups(out, used_bins)
    info = {
        "requested_bins": n_bins,
        "used_bins": used_bins,
        "smallest_cell_with_requested_bins": smallest,
        "cd40_cut_points": [float(e) for e in edges],
        "min_cell_per_arm": min_cell_per_arm,
    }
    return out, info


def missing_by_arm(frame: pd.DataFrame) -> pd.DataFrame:
    """Count of missing values per column, split by arm."""
    counts = frame.drop(columns=["T"]).isna().groupby(frame["T"]).sum().T
    counts.columns = [f"missing_T{int(c)}" for c in counts.columns]
    return counts


def balance_table(frame: pd.DataFrame, covariates: list[str]) -> pd.DataFrame:
    """Arm means and standardized mean difference (SMD) for each covariate.

    SMD = (mean_1 - mean_0) / sqrt((var_1 + var_0) / 2), with sample variances.
    """
    treated = frame.loc[frame["T"] == 1, covariates]
    control = frame.loc[frame["T"] == 0, covariates]
    pooled_sd = np.sqrt((treated.var(ddof=1) + control.var(ddof=1)) / 2.0)
    table = pd.DataFrame(
        {
            "mean_control": control.mean(),
            "mean_treated": treated.mean(),
            "sd_control": control.std(ddof=1),
            "sd_treated": treated.std(ddof=1),
        }
    )
    table["smd"] = (table["mean_treated"] - table["mean_control"]) / pooled_sd
    table.index.name = "covariate"
    return table


def build_analysis_sample(raw: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    """Two-arm sample with outcomes and subgroups, built from the project config."""
    cfg = config["data"]
    sample = two_arm_sample(raw, cfg["control_arm"], cfg["treated_arm"])
    sample = add_outcomes(sample, config["outcomes"]["sensitivity_drop_fraction"])
    return add_subgroups(
        sample,
        min_cell_per_arm=config["subgroups"]["min_cell_per_arm"],
        n_bins=config["subgroups"]["n_cd4_bins"],
    )


def load_analysis_sample(root: str | Path, config: dict) -> tuple[pd.DataFrame, dict]:
    """Load the stored raw file (hash-checked) and build the analysis sample."""
    root = Path(root)
    cfg = config["data"]
    recorded = (root / cfg["raw_sha256_file"]).read_text().split()[0]
    raw = load_actg175(root / cfg["raw_csv"], expected_sha256=recorded)
    return build_analysis_sample(raw, config)
