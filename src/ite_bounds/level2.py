"""Level 2: rank-preserved individual effects and per-patient breakdown points.

Everything is computed within subgroup, from the patient's own observed change
in CD4 count. "Individual" therefore means "within the subgroup, given the own
outcome": no other covariate enters the distributions used here.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ite_bounds import breakdown, level1, rank

FloatArray = NDArray[np.float64]

ARMS = ("treated", "control", "both")
CLASSES = ("every_rho", "whole_range", "part", "nowhere")


def _group_positions(frame: pd.DataFrame) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    codes = frame["subgroup"].cat.codes.to_numpy()
    treated = frame["T"].to_numpy().astype(bool)
    labels = [str(c) for c in frame["subgroup"].cat.categories]
    positions = [
        (np.flatnonzero((codes == g) & treated), np.flatnonzero((codes == g) & ~treated))
        for g in range(len(labels))
    ]
    return labels, positions


def patient_table(
    frame: pd.DataFrame, ranges: pd.DataFrame, roles: list[str], outcome: str = "delta"
) -> pd.DataFrame:
    """One row per patient: rank-preserved ITE, breakdown point and robustness class.

    ``ranges`` holds ``r_{role}`` per subgroup (see ``breakdown.plausible_range_table``).
    Columns ``own`` and ``other`` are the normal scores of the patient's value in the
    own arm and in the other arm (z and a for a treated patient; z0 and a1 for a control).
    """
    labels, positions = _group_positions(frame)
    y = frame[outcome].to_numpy(dtype=float)
    blocks = []
    for g, (pos_t, pos_c) in enumerate(positions):
        y_t, y_c = y[pos_t], y[pos_c]
        ite = rank.rank_preserved_ite(y_t, y_c)
        scores = breakdown.continuous_scores(y_t, y_c)
        c, d = breakdown.verdict_terms(scores["own"], scores["other"], scores["treated"])
        block = pd.DataFrame(
            {
                "row": np.concatenate([pos_t, pos_c]),
                "subgroup": labels[g],
                "treated": scores["treated"],
                outcome: np.concatenate([y_t, y_c]),
                "own_quantile": scores["own_quantile"],
                "other_quantile": scores["other_quantile"],
                "own": scores["own"],
                "other": scores["other"],
                "counterfactual_rank": np.concatenate(
                    [ite["counterfactual_treated"], ite["counterfactual_control"]]
                ),
                "ite_rank": np.concatenate([ite["ite_treated"], ite["ite_control"]]),
                "rho_star": breakdown.rho_star(c, d),
                # The verdict holds for rho below rho* when the slope is negative.
                "holds_below_rho_star": d < 0,
                "verdict_at_0": c >= 0,
                "verdict_at_1": c + d >= 0,
                "tie_at_1": scores["own"] == scores["other"],
                "every_rho": breakdown.holds_for_every_rho(c, d),
                "no_rho": (-c > np.abs(d)),
            }
        )
        block["p_benefit_at_0"] = breakdown.benefit_probability(
            scores["own"], scores["other"], 0.0, scores["treated"]
        )
        for role in roles:
            r = float(ranges.loc[ranges["subgroup"] == labels[g], f"r_{role}"].iloc[0])
            share = breakdown.linear_range_share(c, d, r)
            block[f"share_{role}"] = share
            block[f"class_{role}"] = breakdown.share_class(share)
            # P(benefit | own value, rho) is not monotone in rho: its exact range on [0, r].
            p_min, p_max = breakdown.benefit_probability_range(
                scores["own"], scores["other"], scores["treated"], 0.0, r
            )
            block[f"p_benefit_min_{role}"] = p_min
            block[f"p_benefit_max_{role}"] = p_max
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True).sort_values("row", ignore_index=True)


def _summaries(
    y_t: FloatArray, y_c: FloatArray, r_by_role: list[float]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Counts for one subgroup.

    Returns ``classes`` with shape (roles, arms 2, classes 4), ``ite_sum`` and
    ``ite_positive`` with shape (arms 2,), all as sums over patients.
    """
    scores = breakdown.continuous_scores(y_t, y_c)
    c, d = breakdown.verdict_terms(scores["own"], scores["other"], scores["treated"])
    every = breakdown.holds_for_every_rho(c, d)
    arms = (scores["treated"], ~scores["treated"])
    classes = np.full((len(r_by_role), 2, 4), np.nan)
    for i, r in enumerate(r_by_role):
        if np.isnan(r):
            continue
        share = breakdown.linear_range_share(c, d, r)
        whole, nowhere = share >= 1.0, share <= 0.0
        for j, arm in enumerate(arms):
            classes[i, j] = [
                np.sum(every & arm),
                np.sum(whole & arm),
                np.sum(~whole & ~nowhere & arm),
                np.sum(nowhere & arm),
            ]
    ite = rank.rank_preserved_ite(y_t, y_c)
    ite_sum = np.array([ite["ite_treated"].sum(), ite["ite_control"].sum()])
    ite_positive = np.array([np.sum(ite["ite_treated"] > 0), np.sum(ite["ite_control"] > 0)])
    return classes, ite_sum, ite_positive


def _with_totals(counts: FloatArray, group_axis: int, arm_axis: int) -> FloatArray:
    """Append the pooled group and the pooled arm ("both") to an array of sums."""
    counts = np.concatenate([counts, counts.sum(axis=group_axis, keepdims=True)], axis=group_axis)
    return np.concatenate([counts, counts.sum(axis=arm_axis, keepdims=True)], axis=arm_axis)


def level2_tables(
    frame: pd.DataFrame,
    indices: NDArray[np.int64],
    ranges: pd.DataFrame,
    range_boot: dict[str, FloatArray],
    roles: list[str],
    level: float = 0.95,
    outcome: str = "delta",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Robustness-class shares and rank-preservation summaries, with bootstrap intervals.

    The Level 1 resamples are reused: in each one the empirical distributions, the
    scores of the resampled patients and ``r`` are recomputed. Returns
    ``(class_shares, rank_summary)``; both have one row per subgroup (plus all
    patients) and arm (treated, control, both).
    """
    labels, positions = _group_positions(frame)
    y = frame[outcome].to_numpy(dtype=float)
    n_groups, n_roles = len(labels), len(roles)
    sizes = np.array([[len(t), len(c)] for t, c in positions], dtype=float)  # (G, 2)
    n_cells = _with_totals(sizes, 0, 1)  # (G + 1, 3)

    def one(idx: NDArray[np.int64] | None, b: int | None):
        classes = np.empty((n_groups, n_roles, 2, 4))
        ite_sum = np.empty((n_groups, 2))
        ite_pos = np.empty((n_groups, 2))
        for g, (pos_t, pos_c) in enumerate(positions):
            y_t = y[pos_t] if idx is None else y[idx[pos_t]]
            y_c = y[pos_c] if idx is None else y[idx[pos_c]]
            if b is None:
                r = [float(ranges[f"r_{role}"].iloc[g]) for role in roles]
            else:
                r = [float(range_boot[role][b, g]) for role in roles]
            classes[g], ite_sum[g], ite_pos[g] = _summaries(y_t, y_c, r)
        # (G, roles, 2, 4) -> (G + 1, roles, 3, 4) shares.
        classes = _with_totals(classes, 0, 2) / n_cells[:, None, :, None]
        mean_ite = _with_totals(ite_sum, 0, 1) / n_cells
        share_pos = _with_totals(ite_pos, 0, 1) / n_cells
        return classes, mean_ite, share_pos

    point = one(None, None)
    boots = [one(indices[b], b) for b in range(indices.shape[0])]
    boot = [np.stack([b[k] for b in boots]) for k in range(3)]
    alpha = (1.0 - level) / 2.0

    def interval(samples: FloatArray) -> tuple[FloatArray, FloatArray]:
        return np.nanquantile(samples, alpha, axis=0), np.nanquantile(samples, 1 - alpha, axis=0)

    all_labels = [*labels, level1.ALL_PATIENTS]
    class_lo, class_hi = interval(boot[0])
    rows = []
    for g, label in enumerate(all_labels):
        for a, arm in enumerate(ARMS):
            for i, role in enumerate(roles):
                row = {"subgroup": label, "arm": arm, "role": role, "n": int(n_cells[g, a])}
                for k, name in enumerate(CLASSES):
                    row[f"share_{name}"] = point[0][g, i, a, k]
                    row[f"share_{name}_lo"] = class_lo[g, i, a, k]
                    row[f"share_{name}_hi"] = class_hi[g, i, a, k]
                rows.append(row)
    class_shares = pd.DataFrame(rows)

    mean_lo, mean_hi = interval(boot[1])
    pos_lo, pos_hi = interval(boot[2])
    rows = []
    for g, label in enumerate(all_labels):
        for a, arm in enumerate(ARMS):
            rows.append(
                {
                    "subgroup": label,
                    "arm": arm,
                    "n": int(n_cells[g, a]),
                    "mean_ite_rank": point[1][g, a],
                    "mean_ite_rank_lo": mean_lo[g, a],
                    "mean_ite_rank_hi": mean_hi[g, a],
                    "share_ite_positive_rank": point[2][g, a],
                    "share_ite_positive_rank_lo": pos_lo[g, a],
                    "share_ite_positive_rank_hi": pos_hi[g, a],
                }
            )
    return class_shares, pd.DataFrame(rows)


def lower_end_sensitivity(
    frame: pd.DataFrame,
    indices: NDArray[np.int64],
    ranges: pd.DataFrame,
    range_boot: dict[str, FloatArray],
    roles: list[str],
    lower_grid: FloatArray,
    level: float = 0.95,
    outcome: str = "delta",
) -> pd.DataFrame:
    """Robustness classes when the lower end of the plausible range is moved.

    The range becomes ``[lower, r_g]`` for every ``lower`` in ``lower_grid``; the
    upper end keeps its measurement-error value. One row per (role, lower,
    subgroup incl. all patients) with the shares of the three classes over both
    arms and a bootstrap interval for the whole-range share (Level 1 resamples,
    with ``r`` recomputed). Shares are ``nan`` where the range is empty.
    """
    labels, positions = _group_positions(frame)
    y = frame[outcome].to_numpy(dtype=float)
    lower_grid = np.asarray(lower_grid, dtype=float)
    n_groups, n_roles, n_lower = len(labels), len(roles), lower_grid.size
    sizes = np.array([len(t) + len(c) for t, c in positions], dtype=float)
    weights = np.append(sizes, sizes.sum())

    def one(idx: NDArray[np.int64] | None, b: int | None) -> FloatArray:
        """Class counts with shape (groups, roles, lower ends, 3 classes)."""
        counts = np.full((n_groups, n_roles, n_lower, 3), np.nan)
        for g, (pos_t, pos_c) in enumerate(positions):
            y_t = y[pos_t] if idx is None else y[idx[pos_t]]
            y_c = y[pos_c] if idx is None else y[idx[pos_c]]
            scores = breakdown.continuous_scores(y_t, y_c)
            c, d = breakdown.verdict_terms(scores["own"], scores["other"], scores["treated"])
            for i, role in enumerate(roles):
                r = float(ranges[f"r_{role}"].iloc[g]) if b is None else range_boot[role][b, g]
                if np.isnan(r):
                    continue
                share = breakdown.linear_interval_share(
                    c[:, None], d[:, None], lower_grid[None, :], r
                )
                counts[g, i, :, 0] = np.sum(share >= 1.0, axis=0)
                counts[g, i, :, 1] = np.sum((share > 0.0) & (share < 1.0), axis=0)
                counts[g, i, :, 2] = np.sum(share <= 0.0, axis=0)
                empty = np.isnan(share).any(axis=0)
                counts[g, i, empty, :] = np.nan
        pooled = counts.sum(axis=0, keepdims=True)  # nan if any subgroup's range is empty
        return np.concatenate([counts, pooled], axis=0) / weights[:, None, None, None]

    point = one(None, None)
    boot = np.stack([one(indices[b], b) for b in range(indices.shape[0])])
    alpha = (1.0 - level) / 2.0
    with warnings.catch_warnings():
        # Empty ranges (lower end above r) give all-nan slices; they stay nan.
        warnings.simplefilter("ignore", RuntimeWarning)
        whole_lo = np.nanquantile(boot[..., 0], alpha, axis=0)
        whole_hi = np.nanquantile(boot[..., 0], 1.0 - alpha, axis=0)
    # No interval where the point estimate's range is empty.
    whole_lo = np.where(np.isnan(point[..., 0]), np.nan, whole_lo)
    whole_hi = np.where(np.isnan(point[..., 0]), np.nan, whole_hi)
    rows = []
    for g, label in enumerate([*labels, level1.ALL_PATIENTS]):
        for i, role in enumerate(roles):
            for k, lower in enumerate(lower_grid):
                rows.append(
                    {
                        "subgroup": label,
                        "role": role,
                        "lower": float(lower),
                        "share_whole_range": point[g, i, k, 0],
                        "share_whole_range_lo": whole_lo[g, i, k],
                        "share_whole_range_hi": whole_hi[g, i, k],
                        "share_part": point[g, i, k, 1],
                        "share_nowhere": point[g, i, k, 2],
                    }
                )
    return pd.DataFrame(rows)


def patient_interval_summary(patients: pd.DataFrame, roles: list[str]) -> pd.DataFrame:
    """Summary of the per-patient range of P(benefit) over the plausible range of rho."""
    rows = []
    groups = [(s, patients["subgroup"] == s) for s in dict.fromkeys(patients["subgroup"])]
    groups.append((level1.ALL_PATIENTS, np.ones(len(patients), dtype=bool)))
    for label, mask in groups:
        block = patients[mask]
        for role in roles:
            p_min, p_max = block[f"p_benefit_min_{role}"], block[f"p_benefit_max_{role}"]
            width = p_max - p_min
            rows.append(
                {
                    "subgroup": label,
                    "role": role,
                    "n": int(len(block)),
                    "width_median": float(width.median()),
                    "width_q10": float(width.quantile(0.1)),
                    "width_q90": float(width.quantile(0.9)),
                    "share_min_at_least_0.5": float((p_min >= 0.5).mean()),
                    "share_max_below_0.5": float((p_max < 0.5).mean()),
                    "share_straddles_0.5": float(((p_min < 0.5) & (p_max >= 0.5)).mean()),
                    "share_min_at_least_0.7": float((p_min >= 0.7).mean()),
                    "share_width_above_0.3": float((width > 0.3).mean()),
                }
            )
    return pd.DataFrame(rows)


def consistency_checks(patients: pd.DataFrame, primary_role: str) -> dict:
    """Counts behind the statements made about the Level 2 results.

    * sign of the rank-preserved ITE against the verdict at rho = 1 (exact ties,
      where the probability is 0.5, are counted apart);
    * the "simple reading": a verdict holds on the whole plausible range exactly
      when the patient's value is on the favourable side of the other arm's median.
    """
    no_tie = ~patients["tie_at_1"]
    disagree = no_tie & ((patients["ite_rank"] > 0) != patients["verdict_at_1"])
    whole = patients[f"class_{primary_role}"] == "whole range"
    favourable = patients["verdict_at_0"]
    # Favourable side but the two arms' quantiles cross for this patient.
    crossing = np.where(
        patients["treated"],
        patients["other"] < patients["own"],
        patients["other"] > patients["own"],
    )
    # Proposition: where the arms do not cross at the patient's value (treated:
    # F0(y) >= F1(y); control: F1(y) <= F0(y)), "whole range" on [0, r] is equivalent
    # to the verdict at rho = 0. Must be 0; the crossing patients are counted below.
    return {
        "n_patients": int(len(patients)),
        "whole_range_mismatch_without_crossing": int((~crossing & (whole != favourable)).sum()),
        "ties_at_rho_1": int(patients["tie_at_1"].sum()),
        "own_score_exactly_zero": int((patients["own"] == 0).sum()),
        "sign_vs_verdict_at_rho_1_disagreements": int(disagree.sum()),
        "ite_rank_exactly_zero": int((patients["ite_rank"] == 0).sum()),
        "quantiles_cross_for_patient": int(crossing.sum()),
        "whole_range": int(whole.sum()),
        "favourable_side_of_other_median": int(favourable.sum()),
        "whole_range_but_not_favourable_side": int((whole & ~favourable).sum()),
        "favourable_side_but_not_whole_range": int((~whole & favourable).sum()),
    }


def rank_preservation_and_binary_bound(frame: pd.DataFrame, outcome: str = "delta") -> pd.DataFrame:
    """Share of patients who benefit in the binary sense under rank preservation.

    With the rank-preserved counterfactuals, "benefit" is ``Y(1) > 0`` and
    ``Y(0) <= 0``. Its share should reproduce the Tian-Pearl lower bound
    ``max(0, p1 - p0)`` of the binary outcome, up to the discreteness of the data.
    """
    labels, positions = _group_positions(frame)
    y = frame[outcome].to_numpy(dtype=float)
    rows = []
    for label, (pos_t, pos_c) in zip(labels, positions, strict=True):
        y_t, y_c = y[pos_t], y[pos_c]
        ite = rank.rank_preserved_ite(y_t, y_c)
        benefit_t = (y_t > 0) & (ite["counterfactual_treated"] <= 0)
        benefit_c = (ite["counterfactual_control"] > 0) & (y_c <= 0)
        p1, p0 = np.mean(y_t > 0), np.mean(y_c > 0)
        rows.append(
            {
                "subgroup": label,
                "pns_lower_bound": max(0.0, p1 - p0),
                "benefit_share_rank_treated": benefit_t.mean(),
                "benefit_share_rank_control": benefit_c.mean(),
                "benefit_share_rank_both": np.concatenate([benefit_t, benefit_c]).mean(),
            }
        )
    return pd.DataFrame(rows)


def copula_scale_ranges(
    frame: pd.DataFrame,
    ranges: pd.DataFrame,
    roles: list[str],
    rng: np.random.Generator,
    n_draws: int = 200_000,
    outcome: str = "delta",
) -> pd.DataFrame:
    """The upper end ``r`` (a Pearson correlation) translated to the copula scale."""
    labels, positions = _group_positions(frame)
    y = frame[outcome].to_numpy(dtype=float)
    normals = (rng.standard_normal(n_draws), rng.standard_normal(n_draws))
    rows = []
    for g, (label, (pos_t, pos_c)) in enumerate(zip(labels, positions, strict=True)):
        ceiling = breakdown.implied_pearson(y[pos_t], y[pos_c], 1.0, normals)
        for role in roles:
            r = float(ranges[f"r_{role}"].iloc[g])
            rho = breakdown.copula_rho_for_pearson(y[pos_t], y[pos_c], r, normals)
            rows.append(
                {
                    "subgroup": label,
                    "role": role,
                    "r_pearson": r,
                    "rho_copula": rho,
                    "difference": rho - r,
                    "max_pearson_at_rho_1": ceiling,
                }
            )
    return pd.DataFrame(rows)


def example_patients(patients: pd.DataFrame, primary_role: str) -> pd.DataFrame:
    """Three treated patients chosen by a fixed rule, not by eye.

    * robust: the verdict holds for every rho; the patient with the median outcome
      of that class;
    * intermediate: the verdict holds on the share of the plausible range closest to 0.5;
    * fragile: the share closest to 0.1.
    """
    treated = patients[patients["treated"]]
    share = treated[f"share_{primary_role}"]
    picks = {}
    robust = treated[treated["every_rho"]].sort_values(["delta", "row"])
    if len(robust):
        picks["robust"] = robust.iloc[(len(robust) - 1) // 2]
    part = treated[(share > 0) & (share < 1)]
    for name, target in (("intermediate", 0.5), ("fragile", 0.1)):
        if len(part):
            distance = (part[f"share_{primary_role}"] - target).abs()
            order = distance.to_frame("d").assign(row=part["row"]).sort_values(["d", "row"])
            picks[name] = part.loc[order.index[0]]
    out = pd.DataFrame(picks).T
    out.insert(0, "example", out.index)
    return out.reset_index(drop=True)
