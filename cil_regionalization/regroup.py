"""Regrouping a reduced frame to coarser targets before its statistics
are pooled, as country values are made from the states of a country.

A statistic cannot be summed or averaged across targets, so this works
on the reduced frame, one value a target, window and sample member, and
the statistics are taken afterwards with `pooled_statistics`.
"""

from __future__ import annotations

import logging
import math
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from cil_regionalization.apply import SHARE_COLUMN, WeightsArtifact
from cil_regionalization.schema import raw_column, weight_column
from cil_regionalization.statistics_input import refuse_statistics

BASIS_COLUMN = "basis"
WEIGHTS_COLUMN = "weights"

logger = logging.getLogger(__name__)


def target_basis(artifact: WeightsArtifact, weight: str) -> pd.DataFrame:
    """Each target's weight basis, the sum of the raw column of
    ``weight`` over its rows, its population or its crop area, as the id
    fields and a column 'basis', and the sum of its weights in a column
    'weights', which an extensive group none of whose targets has any
    basis is measured by. A row with no basis or no weight counts as
    none. Raises if the weights have no raw column of ``weight``."""
    column = raw_column(weight)
    if column not in artifact.frame.columns:
        raise ValueError(
            f"the weights artifact has no column {column!r}, so it does not "
            f"say the basis of its targets"
        )
    wcol = weight_column(weight)
    if wcol not in artifact.frame.columns:
        raise ValueError(f"the weights have no column {wcol!r}")
    id_fields = list(artifact.schema.id_fields)
    frame = artifact.frame[id_fields + [column, wcol]]
    return (
        frame.assign(
            **{
                BASIS_COLUMN: frame[column].fillna(0.0),
                WEIGHTS_COLUMN: frame[wcol].fillna(0.0),
            }
        )
        .groupby(id_fields, sort=False)[[BASIS_COLUMN, WEIGHTS_COLUMN]]
        .sum()
        .reset_index()
    )


def _with_no_basis(
    basis: pd.DataFrame, by: list[str], reduced: pd.DataFrame
) -> np.ndarray:
    """Which rows of ``basis`` are of a group of ``reduced`` none of whose
    targets has any basis."""
    none = (
        basis.groupby(by, sort=False)[BASIS_COLUMN].transform("sum") == 0.0
    ).to_numpy()
    if none.any():
        present = basis[by].merge(
            reduced[by].drop_duplicates(), on=by, how="left", indicator=True
        )["_merge"]
        none = none & (present == "both").to_numpy()
    return none


def _refuse_no_basis(basis: pd.DataFrame, by: list[str], reduced: pd.DataFrame):
    """Raises if a group of ``reduced`` has no basis, which an intensive
    regroup cannot weight its mean by."""
    none = _with_no_basis(basis, by, reduced)
    if not none.any():
        return
    groups = basis.loc[none, by].drop_duplicates()
    more = f" and {len(groups) - 1} more" if len(groups) > 1 else ""
    raise ValueError(
        f"an intensive regroup cannot measure group "
        f"{groups.iloc[0].to_dict()}{more}, none of whose targets has a "
        f"basis, since a target's share of the fallback basis is in neither "
        f"the raw column nor the per-destination weights. Run the tree "
        f"straight to the level of the groups, as a run to the country level "
        f"does, which can measure it"
    )


def _by_weights_where_none(
    basis: pd.DataFrame, by: list[str], reduced: pd.DataFrame
) -> tuple[pd.DataFrame, list[list]]:
    """``basis`` with each group of ``reduced`` none of whose targets has
    any basis measured by their weights, as `apply_weights` measures a
    target fed by the area fallback alone, and those groups' ids. A
    group with no weight either is left as it is. Raises if such a
    group's weights are not in ``basis``."""
    none = _with_no_basis(basis, by, reduced)
    if not none.any():
        return basis, []
    if WEIGHTS_COLUMN not in basis.columns:
        first = basis.loc[none, by].iloc[0].to_dict()
        raise ValueError(
            f"group {first} has no basis, and the basis frame has no "
            f"{WEIGHTS_COLUMN!r} column to measure it by its weights, as "
            f"`target_basis` gives"
        )
    weights = basis[WEIGHTS_COLUMN].fillna(0.0).to_numpy(dtype="float64")
    groups = sorted(
        set(basis.loc[none, by].itertuples(index=False, name=None)),
        key=lambda ids: tuple(str(v) for v in ids),
    )
    measured = basis.assign(
        **{
            BASIS_COLUMN: np.where(
                none, weights, basis[BASIS_COLUMN].to_numpy(dtype="float64")
            )
        }
    )
    return measured, [list(ids) for ids in groups]


def regroup(
    reduced: pd.DataFrame,
    *,
    id_fields: Sequence[str],
    by: Sequence[str],
    kind: Literal["extensive", "intensive"],
    value_col: str,
    summation: str,
    basis: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """``reduced`` with its targets grouped by the id fields ``by``, one
    value a group and every other column, so that a country is the sum
    or the mean of its states in each window and sample member.

    "extensive" sums the values. A group in which a target has no value
    is NaN in that window and member, since a sum over fewer targets is
    not the group's total. "intensive" takes the mean weighted by each
    target's basis, the frame `target_basis` gives, over the targets with
    a value, and is NaN where none has one or their basis is zero. A
    ratio is grouped from a run's leaves by a ``[regroup]`` config, year
    by year, since its window means do not add.

    'weight_share' says how much of a group's basis its value rests on.
    With a basis it is the sum over the targets with a value of each
    one's basis times its own share, the column ``reduced`` carries or
    else 1, over the group's whole basis. It is exactly 1 where every
    target has a value and rests on all of itself. An extensive group
    none of whose targets has any basis is measured by their weights,
    the column 'weights' of `target_basis`, as `apply_weights` measures
    a target fed by the area fallback alone. The frame's attrs name such
    groups under 'measured_by_weights', and a warning names them where
    there are any. An intensive regroup
    refuses such a group, since a target's share of the fallback basis
    is in neither the raw column nor the per-destination weights, and a
    run of the tree straight to the level of the groups can measure it.
    An extensive regroup without a basis takes the smallest of its
    targets' shares instead, a target with no value counting 0, which is
    conservative, since one small target at a low share then brings down
    a group nearly all of whose basis is whole.
    An extensive regroup writes the column only where ``reduced``
    carries one, since its NaN already says a group is short of a
    target. `pooled_statistics` carries the smallest of a statistic's
    members into it. A regroup is exact only where every impact region
    lies in one group, as each lies in one country.

    ``summation`` is "fast" or "exact", as for the statistics. Raises if
    ``by`` is not among ``id_fields``, if ``basis`` is left out for
    "intensive", if a row's target has no basis, if a group has no basis
    and the regroup is intensive or ``basis`` has no weights for it, or
    if ``reduced`` holds statistics."""
    from cil_regionalization.stats import check_summation

    check_summation(summation)
    id_fields, by = list(id_fields), list(by)
    # a reduced frame holds draws, and statistics cannot be grouped
    refuse_statistics(reduced)
    stray = [f for f in by + id_fields if f not in reduced.columns]
    if stray:
        raise ValueError(f"reduced has no column {stray}")
    if not by or any(f not in id_fields for f in by):
        raise ValueError(f"by {by} has to name some of the id fields {id_fields}")
    if kind not in ("extensive", "intensive"):
        raise ValueError(f"kind has to be 'extensive' or 'intensive'; got {kind!r}")
    if kind == "intensive" and basis is None:
        raise ValueError(
            "an intensive regroup is a mean weighted by each target's basis, "
            "so it takes one"
        )
    shared = SHARE_COLUMN in reduced.columns
    keys = by + [
        c for c in reduced.columns if c not in id_fields + [value_col, SHARE_COLUMN]
    ]
    values = reduced[value_col].astype("float64")
    measured: list[list] | None = None if basis is None else []
    if basis is not None:
        if kind == "intensive":
            _refuse_no_basis(basis, by, reduced)
        elif shared:
            basis, measured = _by_weights_where_none(basis, by, reduced)
        found = reduced[id_fields].merge(
            basis[id_fields + [BASIS_COLUMN]], on=id_fields, how="left"
        )[BASIS_COLUMN]
        if found.isna().any():
            first = reduced.loc[found.isna().to_numpy(), id_fields].iloc[0].to_dict()
            raise ValueError(
                f"{int(found.isna().sum())} rows of the reduced frame have a "
                f"target with no basis (first: {first})"
            )
        of_basis = pd.Series(found.to_numpy(dtype="float64"), index=reduced.index)
    # what the value is taken with, the basis of a mean or one for a sum
    weights = of_basis if kind == "intensive" else pd.Series(1.0, index=reduced.index)
    has = values.notna()
    work = reduced[keys].assign(
        _wx=(weights * values).where(has),
        _w=weights.where(has, 0.0),
        _missing=(~has).astype(np.int64),
    )
    summed = ["_wx", "_w"]
    by_basis = basis is not None and (kind == "intensive" or shared)
    if shared:
        own = reduced[SHARE_COLUMN].astype("float64")
    if by_basis:
        if shared:
            # each target's basis behind its value, and the rows that
            # are short of the whole of their target
            work["_behind"] = (of_basis * own.fillna(0.0)).where(has, 0.0)
            work["_short"] = (~has | (own != 1.0)).astype(np.int64)
            summed.append("_behind")
        # the basis of every target, with a value or not, which the share
        # is taken of
        work["_basis"] = of_basis
        summed.append("_basis")
    elif shared:
        work["_smallest"] = own.where(has, 0.0).fillna(0.0)
    grouped = work.groupby(keys, sort=False, observed=True, dropna=False)
    if summation == "exact":
        sums = grouped[summed].agg(
            lambda part: math.fsum(part.dropna()) if part.notna().any() else np.nan
        )
    else:
        sums = grouped[summed].sum(min_count=1)
    sums["_missing"] = grouped["_missing"].sum()
    if by_basis and shared:
        sums["_short"] = grouped["_short"].sum()
    elif shared:
        sums["_smallest"] = grouped["_smallest"].min()
    sums = sums.reset_index()
    if kind == "extensive":
        # a total of the targets with a value would be the total of
        # another group
        sums[value_col] = sums["_wx"].where(sums["_missing"] == 0)
    else:
        sums[value_col] = sums["_wx"] / sums["_w"].where(sums["_w"] != 0.0)
    if kind == "extensive" and not shared:
        return _naming(sums[keys + [value_col]], measured)
    if by_basis:
        total = sums["_basis"]
        behind = sums["_behind"] if shared else sums["_w"]
        whole = sums["_short"] == 0 if shared else sums["_missing"] == 0
        share = (behind / total.where(total != 0.0)).where(~whole, 1.0)
        sums[SHARE_COLUMN] = share.where(total != 0.0)
    else:
        sums[SHARE_COLUMN] = sums["_smallest"]
    return _naming(sums[keys + [value_col, SHARE_COLUMN]], measured)


def _naming(frame: pd.DataFrame, measured: list[list] | None) -> pd.DataFrame:
    """``frame`` with the groups measured by their weights in its attrs,
    under 'measured_by_weights', and a warning that names them where
    there are any. A regroup without a basis measures none and sets
    nothing."""
    if measured is None:
        return frame
    frame.attrs["measured_by_weights"] = {"count": len(measured), "ids": measured}
    if measured:
        one = len(measured) == 1
        logger.warning(
            "%d %s no basis and %s measured by %s weights (first: %s)",
            len(measured),
            "group has" if one else "groups have",
            "is" if one else "are",
            "its" if one else "their",
            ", ".join(str(ids) for ids in measured[:3]),
        )
    return frame
