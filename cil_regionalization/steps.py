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
    in full. A recentre's ``skip_zero`` names the ratio's denominator, and
    a group whose denominator is zero in every row of the leaf, which
    weighs nothing in its unit's ratio, then takes the value zero in
    every row, which adds nothing to either sum of the ratio in any year,
    and is not refused for lacking a year of the window. A unit no other
    group weighs is left out as one whose denominator sums to zero. A
    group that weighs something is recentred as before. A step that
    names an operand its op does not take is refused, and a step reads
    only a join made at its own point. The manifest records the steps,
    the cells each "min" bounded and the groups each recentre spared
    that lacked a year of the window."""

    op: Literal["exp", "add", "multiply", "min", "divide", "recentre"]
    at: Literal["file", "source"]
    by: Optional[str] = Field(default=None, min_length=1)
    constant: Optional[float] = None
    window: Optional[tuple[int, int]] = None
    skip_zero: Optional[str] = Field(default=None, min_length=1)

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
        if self.skip_zero is not None and self.op != "recentre":
            raise ValueError(
                f"op {self.op!r} takes no skip_zero. Only a recentre refuses a "
                f"group, and skip_zero names the groups it does not refuse."
            )
        return self

    def identity(self) -> dict:
        """What the step decides of a leaf's content. A step that sets no
        ``skip_zero`` has the identity it had before the field was."""
        record = self.model_dump()
        if record["skip_zero"] is None:
            del record["skip_zero"]
        return record


def apply_steps(
    frame: pd.DataFrame,
    steps: list[tuple[int, StepConfig]],
    value_col: str,
    time_col: str,
    joined: frozenset[str],
    where: str,
) -> tuple[pd.DataFrame, dict[int, int]]:
    """``frame`` with ``steps`` applied to its value in order, and by the
    step's place, for each "min" step the cells whose value its bound
    took and for each recentre with ``skip_zero`` the groups it spared.
    A NaN operand or bound makes the cell NaN.
    "recentre" groups by every column but the time, the value and the
    joined ones, and raises if a group lacks a value in any year of the
    window, since a mean over fewer years is another baseline. Under
    ``skip_zero`` a group whose named column is zero in every row takes
    the value zero in every row, and is not refused."""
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
            means, skipped, weightless = _window_mean(
                frame.assign(**{value_col: value}),
                step,
                place,
                value_col,
                time_col,
                joined,
                where,
            )
            value = value - means
            if step.skip_zero is not None:
                bounded[place] = skipped
                # zero times its denominator, which is zero, adds nothing to
                # either sum in any year, so a unit no other group weighs has
                # none
                value = value.where(~weightless, 0.0)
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
) -> tuple[np.ndarray, int, np.ndarray]:
    """Each row's group mean of the value over the step's window, in the
    frame's row order, how many groups ``skip_zero`` spared, those that
    lack a year of the window and whose ``skip_zero`` column is zero in
    every row, and the rows of every group whose ``skip_zero`` column is
    zero in every row, whose mean is NaN."""
    lo, hi = step.window
    years = hi - lo + 1
    keys = [
        c for c in frame.columns if c not in (value_col, time_col) and c not in joined
    ]
    inside = frame[(frame[time_col] >= lo) & (frame[time_col] <= hi)]
    valued = inside[inside[value_col].notna()]
    if not keys:
        count = int(valued[time_col].nunique())
        weightless = step.skip_zero is not None and bool(
            (frame[step.skip_zero].to_numpy() == 0).all()
        )
        if weightless:
            return (
                np.full(len(frame), np.nan),
                int(count != years),
                np.ones(len(frame), dtype=bool),
            )
        if count != years:
            raise ValueError(
                f"step {place} (recentre at {step.at}): {where} has a value in "
                f"{count} of the {years} years {lo}-{hi}. A mean over fewer years "
                f"is another baseline, so the window has to be complete."
            )
        return (
            np.full(len(frame), valued[value_col].mean()),
            0,
            np.zeros(len(frame), dtype=bool),
        )
    grouped = valued.groupby(keys, sort=False, dropna=False, observed=True)
    summary = pd.DataFrame(
        {"_mean": grouped[value_col].mean(), "_years": grouped[time_col].nunique()}
    )
    rows = frame[keys].merge(summary.reset_index(), on=keys, how="left")
    short = rows["_years"].fillna(0).to_numpy() != years
    skipped = 0
    weightless = np.zeros(len(rows), dtype=bool)
    if step.skip_zero is not None:
        # a group whose column is zero in every row weighs nothing in its
        # unit's ratio, so no value of it, and no year it lacks, moves a sum
        weightless = (
            frame[keys]
            .assign(_zero=frame[step.skip_zero].to_numpy() == 0)
            .groupby(keys, sort=False, dropna=False, observed=True)["_zero"]
            .transform("all")
            .to_numpy()
        )
        skipped = len(rows.loc[short & weightless, keys].drop_duplicates())
        short = short & ~weightless
        rows["_mean"] = rows["_mean"].mask(weightless)
    if short.any():
        first = rows.loc[short, keys].iloc[0].to_dict()
        raise ValueError(
            f"step {place} (recentre at {step.at}): {where} has {int(short.sum())} "
            f"rows whose group lacks a value in some year of {lo}-{hi} (first: "
            f"{first}). A mean over fewer years is another baseline, so the "
            f"window has to be complete."
        )
    return rows["_mean"].to_numpy(), skipped, weightless
