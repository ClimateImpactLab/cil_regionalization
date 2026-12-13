"""Steps that transform each cell's value in the leaf pass, at a point the
pass reaches.

At "file" a step acts on each file of a leaf on its own, the leaf and its
histclim sibling, before the difference, so a level is transformed before
it is differenced. At "source" it acts on the difference, before the
weights. A step reads a joined column by the join's name and adds no
column of its own.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from cil_regionalization.config import _Strict

# The points the pass reaches, in the order it reaches them. A later point
# goes on the end with the ops it allows in `ALLOWED`.
POINTS = ("file", "source")

# The points each op may run at. Dividing each file by the same column and
# then differencing is dividing the difference, so divide stays at source.
ALLOWED = {
    "exp": ("file", "source"),
    "add": ("file", "source"),
    "multiply": ("file", "source"),
    "min": ("file", "source"),
    "divide": ("source",),
    "recentre": ("file", "source"),
}

# The ops that compute with a joined column, which has to hold numbers.
COMPUTING = ("add", "multiply", "min", "divide")


class StepConfig(_Strict):
    """One step of the per-cell transform, on the value column. ``op`` and
    ``at`` have no default, and steps run in the order listed. At "file"
    a step acts on a leaf and on its histclim sibling apart, before the
    difference. At "source" it acts on the difference, before the
    weights. "exp" takes no operand. "add", "multiply", "min" and "divide"
    take a joined column ``by`` or a ``constant``. "divide" runs only at
    "source". Dividing by a column is refused in a run with weights, which
    divides totals with ``kind = "ratio"``, and dividing by a constant is
    not, since it scales every cell alike. "recentre" subtracts the mean
    over its ``window`` of years, which every group of a leaf has to hold
    in full. A step that names an operand its op does not take is
    refused, and a step reads only a join made at its own point. The
    manifest records the steps and the cells each "min" bounded."""

    op: Literal["exp", "add", "multiply", "min", "divide", "recentre"]
    at: Literal["file", "source"]
    by: Optional[str] = Field(default=None, min_length=1)
    constant: Optional[float] = None
    window: Optional[tuple[int, int]] = None

    @model_validator(mode="after")
    def _takes_its_operand(self) -> "StepConfig":
        given = [
            name
            for name, value in (
                ("by", self.by),
                ("constant", self.constant),
                ("window", self.window),
            )
            if value is not None
        ]
        wanted = {
            "exp": [],
            "add": ["by", "constant"],
            "multiply": ["by", "constant"],
            "min": ["by", "constant"],
            "divide": ["by", "constant"],
            "recentre": ["window"],
        }[self.op]
        if not wanted and given:
            raise ValueError(f"op {self.op!r} takes no operand, and {given} is given")
        if wanted and (len(given) != 1 or given[0] not in wanted):
            raise ValueError(
                f"op {self.op!r} takes exactly one of {wanted}, and {given or 'none'} "
                f"is given"
            )
        if self.constant is not None:
            if not math.isfinite(self.constant):
                raise ValueError(f"constant {self.constant} is not a finite number")
            if self.op == "multiply" and self.constant == 0:
                raise ValueError("multiply by a constant of 0 makes every value 0")
            if self.op == "divide" and self.constant == 0:
                raise ValueError("divide by a constant of 0 leaves no value finite")
        if self.window is not None and self.window[0] > self.window[1]:
            raise ValueError(f"window {list(self.window)} starts after it ends")
        return self

    def identity(self) -> dict:
        """What the step decides of a leaf's content."""
        return self.model_dump()


def apply_steps(
    frame: pd.DataFrame,
    steps: list[tuple[int, StepConfig]],
    value_col: str,
    time_col: str,
    joined: frozenset[str],
    where: str,
) -> tuple[pd.DataFrame, dict[int, int]]:
    """``frame`` with ``steps`` applied to its value in order, and for each
    "min" step the cells whose value its bound took, by the step's place.
    A NaN operand or bound makes the cell NaN. "recentre" groups by every
    column but the time, the value and the joined ones, and raises if a
    group lacks a value in any year of the window, since a mean over fewer
    years is another baseline."""
    value = frame[value_col].astype("float64")
    bounded: dict[int, int] = {}
    for place, step in steps:
        operand = frame[step.by] if step.by is not None else step.constant
        if step.op == "exp":
            with np.errstate(over="ignore"):
                value = np.exp(value)
        elif step.op == "add":
            value = value + operand
        elif step.op == "multiply":
            value = value * operand
        elif step.op == "divide":
            with np.errstate(divide="ignore", invalid="ignore"):
                value = value / operand
        elif step.op == "min":
            bound = (
                operand
                if isinstance(operand, pd.Series)
                else pd.Series(operand, index=value.index)
            )
            bounded[place] = int((value > bound).sum())
            value = np.minimum(value, bound)
        else:
            value = value - _window_mean(
                frame.assign(**{value_col: value}),
                step,
                place,
                value_col,
                time_col,
                joined,
                where,
            )
    # the frame is the leaf's own, read for this pass
    frame[value_col] = value.to_numpy()
    return frame, bounded


def _window_mean(
    frame: pd.DataFrame,
    step: StepConfig,
    place: int,
    value_col: str,
    time_col: str,
    joined: frozenset[str],
    where: str,
) -> np.ndarray:
    """Each row's group mean of the value over the step's window, in the
    frame's row order."""
    lo, hi = step.window
    years = hi - lo + 1
    keys = [
        c for c in frame.columns if c not in (value_col, time_col) and c not in joined
    ]
    inside = frame[(frame[time_col] >= lo) & (frame[time_col] <= hi)]
    valued = inside[inside[value_col].notna()]
    if not keys:
        count = int(valued[time_col].nunique())
        if count != years:
            raise ValueError(
                f"step {place} (recentre at {step.at}): {where} has a value in "
                f"{count} of the {years} years {lo}-{hi}. A mean over fewer years "
                f"is another baseline, so the window has to be complete."
            )
        return np.full(len(frame), valued[value_col].mean())
    grouped = valued.groupby(keys, sort=False, dropna=False, observed=True)
    summary = pd.DataFrame(
        {"_mean": grouped[value_col].mean(), "_years": grouped[time_col].nunique()}
    )
    rows = frame[keys].merge(summary.reset_index(), on=keys, how="left")
    short = rows["_years"].fillna(0).to_numpy() != years
    if short.any():
        first = rows.loc[short, keys].iloc[0].to_dict()
        raise ValueError(
            f"step {place} (recentre at {step.at}): {where} has {int(short.sum())} "
            f"rows whose group lacks a value in some year of {lo}-{hi} (first: "
            f"{first}). A mean over fewer years is another baseline, so the "
            f"window has to be complete."
        )
    return rows["_mean"].to_numpy()
