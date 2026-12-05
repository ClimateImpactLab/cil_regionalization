"""Combining several runs per draw before their statistics, as a crop
total is the sum of each crop's run and a change is one tree less
another.

A statistic cannot be added to another, so this works on draws, one
value a member, target and time, and the statistics are taken
afterwards. The combination is a sum in which each run is added or
taken away, so it is the same whether it is taken of yearly values or
of their window means when both have the same years.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

from cil_regionalization.statistics_input import refuse_statistics


def combine(
    frames: Sequence[pd.DataFrame],
    *,
    signs: Sequence[int],
    value_col: str,
    summation: str,
    names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Each row's ``value_col`` added over ``frames``, each frame's taken
    with its sign of 1 or -1, keyed on every other column but
    'weight_share'. The rows come back in key order with the first
    frame's columns.

    A NaN in any frame makes the row NaN, never the other frames' value.
    A 'weight_share' column is the share of a target's basis behind a
    row, and the combined row takes the smallest, since it rests on each
    frame's. A frame's NaN share is no share and is passed over.
    Under "exact" the sum is exactly rounded, so the order of the frames
    does not matter, and under "fast" they are added in the order given.
    Raises if a row is in one frame and not another, naming the frame
    from ``names``, if the frames have other columns, if a key repeats,
    if a value is infinite, or if a frame holds statistics."""
    from cil_regionalization.stats import check_summation

    check_summation(summation)
    frames = list(frames)
    names = (
        list(names)
        if names is not None
        else [f"frame {i + 1}" for i in range(len(frames))]
    )
    if not frames or len(signs) != len(frames) or len(names) != len(frames):
        raise ValueError(
            f"every frame takes one sign and one name: {len(frames)} frames, "
            f"{len(signs)} signs and {len(names)} names"
        )
    if any(sign not in (1, -1) for sign in signs):
        raise ValueError(f"a sign is 1 or -1, and the signs are {list(signs)}")
    for frame in frames:
        # draws can be combined, and the statistics taken of them can not
        refuse_statistics(frame)
    columns = list(frames[0].columns)
    if value_col not in columns:
        raise ValueError(f"{names[0]} has no column {value_col!r}")
    for name, frame in zip(names[1:], frames[1:]):
        if sorted(frame.columns) != sorted(columns):
            raise ValueError(
                f"{name} has columns {sorted(map(str, frame.columns))} and "
                f"{names[0]} has {sorted(map(str, columns))}"
            )
    from cil_regionalization.apply import SHARE_COLUMN

    shared = SHARE_COLUMN in columns
    keys = [c for c in columns if c not in (value_col, SHARE_COLUMN)]
    for name, frame in zip(names, frames):
        repeated = frame.duplicated(subset=keys)
        if repeated.any():
            first = frame.loc[repeated.to_numpy(), keys].iloc[0].to_dict()
            raise ValueError(
                f"{name} has {int(repeated.sum())} rows whose keys repeat "
                f"(first: {first})"
            )
        values = frame[value_col].to_numpy(dtype=np.float64, na_value=np.nan)
        if np.isinf(values).any():
            first = frame.loc[np.isinf(values), keys].iloc[0].to_dict()
            raise ValueError(
                f"{name} holds an infinite value (first at {first}), and a sum "
                f"with it is not a number to take statistics of"
            )

    def carried(i: int, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[keys].copy()
        out[f"_v{i}"] = frame[value_col].to_numpy(dtype=np.float64, na_value=np.nan)
        if shared:
            out[f"_s{i}"] = frame[SHARE_COLUMN].to_numpy(dtype=np.float64)
        return out

    merged = carried(0, frames[0])
    for i, frame in enumerate(frames[1:], start=1):
        right = carried(i, frame)
        merged = merged.merge(right, on=keys, how="outer", indicator=True)
        for side, name in (("left_only", names[i]), ("right_only", names[0])):
            alone = merged["_merge"] == side
            if alone.any():
                first = merged.loc[alone.to_numpy(), keys].iloc[0].to_dict()
                raise ValueError(f"{name} has no row for {first}")
        merged = merged.drop(columns="_merge")
    merged = merged.sort_values(keys, kind="stable").reset_index(drop=True)

    table = np.column_stack(
        [merged[f"_v{i}"].to_numpy() * signs[i] for i in range(len(frames))]
    )
    if summation == "exact" and table.shape[1] > 2:
        # one rounding for the whole row, whatever the order
        total = np.array([math.fsum(row) for row in table.tolist()])
    else:
        # one or two terms take one rounding, the exact sum
        total = table[:, 0].copy()
        for i in range(1, table.shape[1]):
            total = total + table[:, i]
    out = merged[keys].copy()
    out[value_col] = total
    if shared:
        out[SHARE_COLUMN] = np.fmin.reduce(
            np.column_stack([merged[f"_s{i}"].to_numpy() for i in range(len(frames))]),
            axis=1,
        )
    return out[columns]
