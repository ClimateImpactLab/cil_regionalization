"""Joins a declared table onto the rows of each leaf, as one column under
a declared name, on declared keys.

A key maps a column of the table to a dimension of the run, which is a
column the leaf has, a column an earlier join added, or a tree level.
The library knows no table, column or unit of its own, so every fact a
join relies on is in the config. A use refers to the column by its
name, and a column that only a later join keys on may hold text.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from cil_regionalization.config import _Strict
from cil_regionalization.statistics_input import refuse_statistics

# How many values a refusal or a record shows.
_SHOWN = 10


class JoinReduce(_Strict):
    """A reduction of a join's table over the columns ``over``, which are
    gone from it after, by ``by``. Only "max" is built. A NaN among the
    rows reduced leaves their value NaN."""

    over: list[str] = Field(min_length=1)
    by: Literal["max"]


class JoinConfig(_Strict):
    """One table joined onto each leaf's rows as the column ``name``.
    ``keys`` maps each key column of the table to a dimension of the
    run, which is a leaf column, a tree level or the column of an
    earlier join. Joins compose, so a table of region to country adds a
    column that only a later join keys on. ``fixed`` holds a key column
    of the table at one value. ``at`` has no default. At "file" a join
    is made on each file before the histclim difference and is gone
    after it. At "source" it is made on the difference before the
    weights, where a row is a source region in a year. "target" is not
    built yet.

    A run row with no table row, or with a NaN value, is refused under
    ``on_missing = "error"`` and becomes NaN under "nan". Without weights
    the regions are known only in the leaves, so each leaf refuses its
    own. Before any leaf is read a table is refused if it holds
    statistics, if a key repeats, if a value a use computes with is not
    a number, if a key column holds another kind of value than its
    dimension, or if a key column matches none of the run's values.
    ``path`` is a local file. The manifest records each table by its
    hash, with the values that match nothing and the rows it lacked."""

    name: str = Field(min_length=1)
    path: str = Field(min_length=1)
    format: Literal["parquet", "csv", "netcdf"]
    value: str = Field(min_length=1)
    keys: dict[str, str] = Field(min_length=1)
    fixed: dict[str, Union[str, int, float]] = Field(default_factory=dict)
    reduce: Optional[JoinReduce] = None
    at: Literal["file", "source", "target"]
    on_missing: Literal["error", "nan"] = "error"

    @model_validator(mode="after")
    def _coherent(self) -> "JoinConfig":
        if self.at == "target":
            raise ValueError(
                f"join {self.name!r}: at = 'target' is not built yet. Join at "
                f"'source', where a row is a source region in a year."
            )
        if "://" in self.path:
            raise ValueError(
                f"join {self.name!r}: {self.path} is remote, and a join reads "
                f"a local file. Copy the table next to the run."
            )
        both = sorted(set(self.keys) & set(self.fixed))
        if both:
            raise ValueError(
                f"join {self.name!r}: {both} are in both keys and fixed. A key "
                f"column of the table either follows a dimension or is held "
                f"at one value."
            )
        if self.value in self.keys or self.value in self.fixed:
            raise ValueError(
                f"join {self.name!r}: value {self.value!r} is also a key column"
            )
        if self.reduce is not None:
            taken = sorted(
                set(self.reduce.over)
                & (set(self.keys) | set(self.fixed) | {self.value})
            )
            if taken:
                raise ValueError(
                    f"join {self.name!r}: reduce.over {taken} are also keys, fixed "
                    f"or the value. A reduction takes its columns out of the table."
                )
        dims = list(self.keys.values())
        twice = sorted({d for d in dims if dims.count(d) > 1})
        if twice:
            raise ValueError(
                f"join {self.name!r}: more than one table column keys on {twice}"
            )
        return self

    def identity(self) -> dict:
        """What the join decides of a leaf's content, without its path."""
        return self.model_dump(exclude={"path"})


@dataclass(frozen=True)
class JoinTable:
    """A join's table as the leaves meet it, its key columns and its
    value in the rows ``fixed`` keeps, with the hash of the file."""

    config: JoinConfig
    frame: pd.DataFrame
    sha256: str
    file_rows: int
    # the rows the reduction took in, or None where there is none
    reduced_from: Optional[int] = None


def kind(dtype) -> str:
    """The kind keys are compared by, so that the same codes in a parquet
    string column and a csv object column match."""
    if isinstance(dtype, pd.CategoricalDtype):
        return kind(dtype.categories.dtype)
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if pd.api.types.is_string_dtype(dtype):
        return "string"
    return str(dtype)


def _value_kind(value) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "float"
    return "string"


def file_sha256(path: str) -> str:
    """The SHA256 of the file at ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(cfg: JoinConfig) -> pd.DataFrame:
    if cfg.format == "parquet":
        return pd.read_parquet(cfg.path)
    if cfg.format == "csv":
        return pd.read_csv(cfg.path)
    from cil_regionalization.netcdf_io import _import_xarray

    xr = _import_xarray()
    with xr.open_dataset(cfg.path) as ds:
        if cfg.value not in ds.data_vars:
            raise ValueError(
                f"join {cfg.name!r}: {cfg.path} has no variable {cfg.value!r} "
                f"(variables: {sorted(ds.data_vars)})"
            )
        return ds[[cfg.value]].to_dataframe().reset_index()


def load_table(cfg: JoinConfig, *, numeric: bool) -> JoinTable:
    """The table of ``cfg``, checked. ``numeric`` is whether a use
    computes with the value, which a value only later joins key on is
    spared. Raises if the file changed while it was read, if it holds
    statistics, if a declared column is missing, if a fixed value has
    another kind than its column or keeps no row, if a key is empty or
    repeats, or if a value to compute with is not a number."""
    before = file_sha256(cfg.path)
    table = _read(cfg)
    if file_sha256(cfg.path) != before:
        raise ValueError(f"join {cfg.name!r}: {cfg.path} changed while it was read")
    refuse_statistics(table, source=cfg.path)
    over = list(cfg.reduce.over) if cfg.reduce is not None else []
    wanted = list(cfg.keys) + list(cfg.fixed) + over + [cfg.value]
    absent = [c for c in wanted if c not in table.columns]
    if absent:
        raise ValueError(
            f"join {cfg.name!r}: {cfg.path} has no column {absent} "
            f"(columns: {sorted(map(str, table.columns))})"
        )
    rows = table
    for column, value in cfg.fixed.items():
        if kind(rows[column].dtype) != _value_kind(value):
            raise ValueError(
                f"join {cfg.name!r}: fixed {column} = {value!r} has kind "
                f"{_value_kind(value)}, and the column holds "
                f"{kind(rows[column].dtype)} values"
            )
        rows = rows[rows[column] == value]
    if cfg.fixed and rows.empty:
        raise ValueError(
            f"join {cfg.name!r}: no row of {cfg.path} has {dict(cfg.fixed)}"
        )
    keys = list(cfg.keys)
    rows = rows[keys + over + [cfg.value]].reset_index(drop=True)
    empty = [c for c in keys + over if rows[c].isna().any()]
    if empty:
        raise ValueError(
            f"join {cfg.name!r}: key columns {empty} of {cfg.path} have empty "
            f"values, which match no row"
        )
    # before a reduction the rows it takes in are named by the keys and
    # the columns it reduces over, so it reduces over those and no others
    repeated = rows.duplicated(subset=keys + over, keep=False)
    if repeated.any():
        first = rows.loc[repeated, keys + over].iloc[0].to_dict()
        raise ValueError(
            f"join {cfg.name!r}: {int(repeated.sum())} rows of {cfg.path} "
            f"share their keys with another row (first: {first}). A key "
            f"names one row. Declare the column that tells them apart in "
            f"keys or fixed."
        )
    if numeric or over:
        dtype = rows[cfg.value].dtype
        if not pd.api.types.is_numeric_dtype(dtype) or kind(dtype) == "bool":
            raise ValueError(
                f"join {cfg.name!r}: value {cfg.value!r} of {cfg.path} holds "
                f"{kind(dtype)} values, and "
                + ("its reduction" if over else "a use")
                + " computes with it"
            )
        rows[cfg.value] = rows[cfg.value].astype("float64")
    reduced_from = None
    if over:
        reduced_from = len(rows)
        rows = _reduced(rows, keys, cfg.value)
    return JoinTable(
        config=cfg,
        frame=rows,
        sha256=before,
        file_rows=len(table),
        reduced_from=reduced_from,
    )


def _reduced(rows: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    """The maximum of ``value`` for each combination of ``keys``, NaN where
    a row of it is NaN, so a missing value is not passed over."""
    out = rows.groupby(keys, sort=False)[value].max()
    gaps = rows[value].isna().groupby([rows[k] for k in keys], sort=False).any()
    out[gaps.reindex(out.index).to_numpy()] = np.nan
    return out.reset_index()


def join_leaf(
    frame: pd.DataFrame,
    labels: dict[str, str],
    tables: list[JoinTable],
    where: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """``frame`` with a column for each table, in order, and the rows of
    each join that found no value. A key on a tree level selects the
    table's rows of the leaf's level value, so it adds no column. Raises
    if a join's name is a column of the leaf, if a key's dimension is
    neither a column nor a level, if key kinds differ, or under
    "error" for a row with no value."""
    missing: dict[str, int] = {}
    for table in tables:
        cfg = table.config
        if cfg.name in frame.columns:
            raise ValueError(
                f"leaf {where} already has a column named {cfg.name!r}, the "
                f"name of a join"
            )
        rows = table.frame
        on: dict[str, str] = {}
        for column, dim in cfg.keys.items():
            if dim in frame.columns:
                if kind(rows[column].dtype) != kind(frame[dim].dtype):
                    raise ValueError(
                        f"join {cfg.name!r}: {column} of {cfg.path} holds "
                        f"{kind(rows[column].dtype)} values and {dim} of "
                        f"{where} holds {kind(frame[dim].dtype)} values"
                    )
                on[column] = dim
            elif dim in labels:
                rows = rows[rows[column] == labels[dim]]
            else:
                raise ValueError(
                    f"join {cfg.name!r} keys {column} on {dim!r}, which is "
                    f"neither a column of {where} nor a tree level"
                )
        if on:
            right = rows[list(on) + [cfg.value]].rename(
                columns={**on, cfg.value: cfg.name}
            )
            frame = frame.merge(
                right, on=list(on.values()), how="left", validate="many_to_one"
            )
        else:
            values = rows[cfg.value]
            frame = frame.assign(
                **{cfg.name: values.iloc[0] if len(values) else math.nan}
            )
        gap = frame[cfg.name].isna()
        n = int(gap.sum())
        if n and cfg.on_missing == "error":
            first = frame.loc[gap, list(on.values())].iloc[0].to_dict() if on else {}
            levels = {dim: labels[dim] for dim in cfg.keys.values() if dim in labels}
            raise ValueError(
                f"join {cfg.name!r}: {n} of {len(frame)} rows of {where} have "
                f"no value in {cfg.path} (first: {first | levels}). Add them "
                f"to the table, or declare on_missing = 'nan' if it leaves "
                f"them out on purpose."
            )
        missing[cfg.name] = n
    return frame, missing


def _shown(values) -> list:
    return [v.item() if hasattr(v, "item") else v for v in list(values)[:_SHOWN]]


def check_up_front(
    tables: list[JoinTable],
    known: dict[str, pd.Series],
    years_dim: Optional[str],
    years: list[int],
    level_rows: Optional[pd.DataFrame],
) -> list[dict]:
    """The record of each join, from what the run declares before a leaf
    is read. ``known`` holds the values of each dimension the run knows
    up front and ``level_rows`` the level values of its leaves. Rows the
    run may need and the table lacks are counted when every key of the
    join is known. Raises if a key column matches none of the run's
    values, if key kinds differ, or under "error" for a missing row."""
    records = []
    kinds: dict[str, str] = {}
    for table in tables:
        cfg = table.config
        unmatched = {}
        complete = True
        wanted: list[pd.DataFrame] = []
        for column, dim in cfg.keys.items():
            ours = None
            if dim in kinds:
                theirs = kind(table.frame[column].dtype)
                if theirs != kinds[dim]:
                    raise ValueError(
                        f"join {cfg.name!r}: {column} of {cfg.path} holds "
                        f"{theirs} values and join {dim!r} adds {kinds[dim]} "
                        f"values"
                    )
            if dim in known:
                ours = known[dim]
            elif dim == years_dim:
                ours = pd.Series(years, dtype="int64")
            elif level_rows is not None and dim in level_rows.columns:
                ours = level_rows[dim]
            if ours is None:
                complete = False
                continue
            if dim != years_dim and kind(table.frame[column].dtype) != kind(ours.dtype):
                raise ValueError(
                    f"join {cfg.name!r}: {column} of {cfg.path} holds "
                    f"{kind(table.frame[column].dtype)} values and {dim} holds "
                    f"{kind(ours.dtype)} values"
                )
            theirs = pd.Index(table.frame[column].unique())
            run = pd.Index(ours.unique())
            if dim == years_dim and kind(theirs.dtype) != "integer":
                theirs = theirs.astype("float64")
                run = run.astype("float64")
            if theirs.intersection(run).empty:
                raise ValueError(
                    f"join {cfg.name!r}: no value of {column} in {cfg.path} is "
                    f"a value of {dim} in the run (first in the table: "
                    f"{_shown(theirs)}, first in the run: {_shown(run)}). The "
                    f"key maps the wrong column."
                )
            surplus = theirs.difference(run)
            unmatched[column] = {"count": len(surplus), "first": _shown(surplus)}
            wanted.append(pd.DataFrame({column: run}))
        kinds[cfg.name] = kind(table.frame[cfg.value].dtype)
        lacking = None
        if complete:
            lacking = _lacking(table, wanted, level_rows)
            if lacking["count"] and cfg.on_missing == "error":
                raise ValueError(
                    f"join {cfg.name!r}: {cfg.path} has no value for "
                    f"{lacking['count']} rows the run declares (first: "
                    f"{lacking['first'][0]}). Add them to the table, or "
                    f"declare on_missing = 'nan' if it leaves them out on "
                    f"purpose."
                )
        records.append(
            {
                **cfg.model_dump(),
                "sha256": table.sha256,
                "file_rows": table.file_rows,
                "reduced_from": table.reduced_from,
                "rows": len(table.frame),
                "unmatched": unmatched,
                "lacking": lacking,
            }
        )
    return records


def _lacking(
    table: JoinTable, wanted: list[pd.DataFrame], level_rows: Optional[pd.DataFrame]
) -> dict:
    """The rows the run declares that the table has no value for, built
    one level combination at a time to keep the cross product small."""
    cfg = table.config
    level_columns = [
        c for c, dim in cfg.keys.items() if level_rows is not None and dim in level_rows
    ]
    others = [w for w in wanted if w.columns[0] not in level_columns]
    combos = (
        level_rows[[cfg.keys[c] for c in level_columns]]
        .drop_duplicates()
        .set_axis(level_columns, axis=1)
        if level_columns
        else pd.DataFrame(index=[0])
    )
    have = table.frame[table.frame[cfg.value].notna()]
    count, first = 0, []
    for _, combo in combos.iterrows():
        need = pd.DataFrame(index=[0])
        for part in others:
            need = need.merge(part, how="cross")
        for column in level_columns:
            need[column] = combo[column]
        need = need.drop_duplicates()
        found = need.merge(
            have[list(cfg.keys)].drop_duplicates(),
            on=list(cfg.keys),
            how="left",
            indicator=True,
        )
        gone = found.loc[found["_merge"] == "left_only", list(cfg.keys)]
        count += len(gone)
        if len(first) < _SHOWN:
            first += [
                {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
                for _, row in gone.head(_SHOWN - len(first)).iterrows()
            ]
    return {"count": count, "first": first}
