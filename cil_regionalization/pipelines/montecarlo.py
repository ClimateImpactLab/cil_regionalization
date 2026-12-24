"""Monte Carlo aggregation pipeline, with weights applied leaf by leaf and
statistics taken over the pooled leaves.

The tree of leaves is declared in the config, as an ordered list of
level names and the values each level takes. Every declared leaf has to
be on disk before any work starts. Each leaf is read, given to
`apply.apply_weights` with the configured kind, weight, version and
policies, and reduced to its window means by `stats.window_means`. Its
level values go on the reduced rows as columns. Coverage and mass
balance are checked leaf by leaf as in a direct call, and a failing
leaf fails the run. The reduced leaves are then pooled, and
`stats.pooled_statistics` takes the statistics once, with the window
label as an ordinary identity column. The statistics file and its
manifest are written only after every leaf has succeeded, with the rows
sorted by `_ordered` whatever order the leaves were pooled in.

Without a ``[weights]`` section the run is a passthrough. The tree
walk, the subtraction, the window means and the statistics are the
same, with no spatial aggregation. The rows are the leaf's own regions,
keyed by the column ``data.region_col`` names, and there is no coverage
or mass balance. A ratio is refused, since its numerator is divided by
its denominator at an aggregation target.

In this flow each leaf is reduced to its window means as it is
aggregated, so the windows are fixed before the first leaf is read.
Other windows take a new run, or a run of stage ``reduce`` if the
leaves were kept.

Stages. ``--stage aggregate`` writes the leaf files and their manifest,
``leaves/<stem>.leaves.manifest.json``, and no statistics. The manifest
is written before the first leaf, marked incomplete, and again when
every leaf has succeeded. ``--stage reduce`` takes the statistics from
leaf files written before. It checks them against their manifest, asks
a backend of the `reduce` package for the statistics, never opens the
source tree and reads the weights artifact only to hash it. The
windows, the quantiles and everything else under ``[stats]`` can differ
from the run that wrote the leaves. The default stage, ``all``, runs
everything in one process and holds every reduced leaf at once.

Time reduction. ``stats.time_reduction`` says what happens to the
years of a member. Under "window_mean" each member's window is reduced
to its mean first, as described above. Under "pooled" no mean is
taken, and every year of a member inside a window is a member of the
sample, so the statistics are over models, draws and years together.
Under "per_year" no mean is taken either, and the year stays in the
output, so the statistics are over the members within each year of
``stats.years``. The rows of the last two are the leaves' own rows, far
too many to hold at once, so their statistics always come from the
leaf files, one block of targets at a time. Stage ``all`` then writes
the leaves, as ``aggregate`` does, and reduces them, as ``reduce``
does.

Warming levels. With ``[stats.warming_levels]`` the statistics are over
the members at a warming level in a period, where a member is a
temperature series such as a model and a scenario. The level of each
member comes from `warming_levels.assign_warming_levels`, before any
leaf is read. A leaf is then pooled under the level its member has in
a period and left out of the periods in which it has none. This also
runs from the leaf files under every stage, so one aggregation serves
every level, every period and both ways of reducing.

The leaves must already carry the extensive quantity to aggregate. A
per-capita value is turned into a total by the step that writes the
tree.

With ``run.n_workers`` above 1 the leaves are processed in a
multiprocessing pool, and each worker loads the weights artifact once.
A dry run resolves the tree and reports the plan, with the leaves,
their paths, the missing ones and the output files, and creates or
writes nothing.

The entry point, which a scheduler template under ``examples/`` calls::

    python -m cil_regionalization.pipelines.montecarlo <config.toml>
        [--dry-run] [--stage all|aggregate|reduce] [--verify-leaves]
"""

# The window mean is taken before the leaves are pooled to save memory.
# It is taken per sample member either way, so the statistics are the
# same, which a test pins, and the pooled frame shrinks by the ratio of
# years to windows.
#
# Memory at scale is far above what a small run suggests. The pooled
# statistics stage holds the most, in the parent process, and a full
# ADM2 run needs a much larger request than an ADM1 one. Read the
# memory[...] lines the run prints, its own measure, before trusting
# any figure.

from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import hashlib
import itertools
import json
import logging
import math
import os
import string
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

from cil_regionalization import leaves as leaf_format
from cil_regionalization.apply import (
    NO_DATA,
    NO_WEIGHT,
    SHARE_COLUMN,
    WeightsArtifact,
    _load_hashed,
    _read_bytes,
    apply_weights,
    targets_line,
)
from cil_regionalization.config import SourceUnitPolicies, _Strict
from cil_regionalization.joins import (
    JoinConfig,
    JoinTable,
    check_up_front,
    file_sha256,
    join_leaf,
    load_table,
)
from cil_regionalization.manifest import (
    STATISTICS_MANIFEST_VERSION,
    collect_package_versions,
    file_record,
)
from cil_regionalization.model_weights import ModelWeights, read_model_weights
from cil_regionalization.roots import (
    check_paths,
    check_roots,
    declare_config_root,
    in_a_note,
    rooted,
    shown,
)
from cil_regionalization.model_weights import _listed as _quoted_list
from cil_regionalization.reduce import (
    LeafRequest,
    ReduceConfig,
    ReduceRequest,
    get_backend,
)
from cil_regionalization.resident import peak_resident_bytes
from cil_regionalization.statistics_input import (
    PLAIN_MEDIAN_COLUMN,
    QUANTILE_COLUMN,
    QUANTILE_NAME_RE,
    STATISTIC_COLUMN,
    refuse_statistics,
)
from cil_regionalization.stats import (
    _quantile_label,
    _warn_if_unweighted_models,
    PARTIAL_NAMED,
    _window_label,
    check_quantile_method,
    check_summation,
    over_whole_windows,
    partial_record,
    partial_windows,
    pooled_statistics,
    window_means,
    window_years,
)
from cil_regionalization.steps import (
    ALLOWED,
    COMPUTING,
    POINTS,
    StepConfig,
    apply_steps,
)
from cil_regionalization.validate import _holding_lines
from cil_regionalization.threads import pin_reader_threads, reader_threads
from cil_regionalization.warming_levels import (
    GMSTTable,
    Period,
    WarmingLevels,
    _checked_levels,
    _listed,
    assign_warming_levels,
    members_that_join,
    read_gmst,
)
from cil_regionalization.workers import StopAfterInFlight, WorkerDied, run_in_waves

logger = logging.getLogger(__name__)


VariableKind = Literal["extensive", "intensive", "ratio"]
# in a cell of tree.exclude, every value of the level
EVERY_VALUE = "*"
# The leaves a worker takes on average before new workers start, in
# waves of n_workers times this many. A worker's resident memory grows
# with the leaves it has processed, so the workers are renewed.
LEAVES_PER_WORKER = 16
Stage = Literal["all", "aggregate", "reduce"]


def _store_levels(store: str) -> list[str]:
    """The names in braces in ``tree.store``, the levels that pick a
    store."""
    return [name for _, name, _, _ in string.Formatter().parse(store) if name]


class PartialCoverage(_Strict):
    """The partial coverage a run accepts of its weights table.
    ``count`` is the most source units the table may record as partly
    covered by its targets, and ``smallest`` the least share of its own
    area any of them may have in them. A table with more such units, or
    with one of a smaller share, is refused, so the declaration is of
    the table that was looked at and another is met again."""

    count: int = Field(ge=1)
    smallest: float = Field(ge=0, le=1)


class WeightsRef(_Strict):
    """Where the weights artifact lives and which weight to apply."""

    dir: str = Field(min_length=1)
    stem: str = "weights"
    weight: str = Field(min_length=1)


class PipelineWeightsRef(WeightsRef):
    """The weights of a pipeline run, which applies them to each leaf.

    A table built against targets that do not hold every source unit
    whole records the units they hold in part, by the share of each
    unit's own area that lies in the targets. Such a unit's weights sum
    to one over that part, so its whole value goes to the targets it
    meets. A run is refused on a table that records any, unless
    ``partial_coverage`` declares how many it accepts and how small a
    share, and the table holds no more and none smaller."""

    partial_coverage: Optional[PartialCoverage] = None


class TreeConfig(_Strict):
    """Declared layout of the Monte Carlo tree.

    ``levels`` names the directory levels in path order, and a level
    that is not a sample dimension becomes a column of the statistics.
    ``expect`` gives the values of each level, and the leaves are every
    combination of them, each at ``root/<v1>/.../<vN>/filename``.
    ``exclude`` takes cells out of those combinations. A cell has one
    value for each level, and ``"*"`` stands for every value of its
    level. ``subtract_filename`` names a sibling file whose values are
    taken off the leaf's, row for row. Two NetCDF files have to state
    one unit of the value, and the run is refused at a leaf whose files
    state two, or one and none. A declared leaf that is not on
    disk fails the run before any work. A reduce may take fewer leaves
    than were aggregated, with a narrower ``expect`` or a longer
    ``exclude``, and its statistics then hold ``n_members`` whatever the
    config asks.

    Under ``data.format = "zarr"`` a leaf is a selection in a zarr
    store, and ``store`` takes the place of ``filename``. It is the
    store's path under ``root``, such as
    ``"mortality_damages_{batch}.zarr"``, where a level in braces picks
    the store. Every other level selects one value along the store's
    coordinate of its own name, or along the one ``data.level_coords``
    names.
    """

    root: str = Field(min_length=1)
    levels: list[str] = Field(min_length=1)
    filename: Optional[str] = Field(default=None, min_length=1)
    store: Optional[str] = Field(default=None, min_length=1)
    subtract_filename: Optional[str] = None
    expect: dict[str, list[str]]
    exclude: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _expect_covers_levels(self) -> "TreeConfig":
        check_expect(self.levels, self.expect, "tree", "tree.levels")
        if self.store is not None:
            for brace in _store_levels(self.store):
                if brace not in self.levels:
                    raise ValueError(
                        f"tree.store names {brace!r} in braces, which is not one "
                        f"of tree.levels ({self.levels})."
                    )
        if self.filename is not None and self.subtract_filename == self.filename:
            raise ValueError(
                "tree.subtract_filename equals tree.filename; subtracting a "
                "file from itself is always zero"
            )
        check_exclude(self.levels, self.expect, self.exclude, "tree")
        return self


def check_expect(
    levels: Sequence[str], expect: Mapping[str, Sequence[str]], table: str, of: str
) -> None:
    """Raise if ``expect``, of the config table ``table``, does not give
    the values of each of ``levels`` and of nothing else. ``of`` says
    what the levels are, in the message."""
    if set(expect) != set(levels):
        raise ValueError(
            f"{table}.expect keys {sorted(expect)} must match "
            f"{of} {list(levels)} exactly"
        )
    for level, values in expect.items():
        if not values:
            raise ValueError(f"{table}.expect.{level} must list at least one value")


def check_exclude(
    levels: Sequence[str],
    expect: Mapping[str, Sequence[str]],
    exclude: Sequence[Sequence[str]],
    table: str,
) -> None:
    """Raise if a cell of ``exclude``, of the config table ``table``,
    does not hold one value for each of ``levels``, each of them ``"*"``
    or a value ``expect`` declares, or leaves out every leaf."""
    for cell in exclude:
        if len(cell) != len(levels):
            raise ValueError(
                f"{table}.exclude entry {cell} must have one value per "
                f"level {list(levels)}"
            )
        if all(value == EVERY_VALUE for value in cell):
            raise ValueError(f"{table}.exclude entry {cell} leaves out every leaf")
        for level, value in zip(levels, cell):
            if value != EVERY_VALUE and value not in expect[level]:
                raise ValueError(
                    f"{table}.exclude entry {cell}: {value!r} is not a "
                    f"declared value of level {level!r}"
                )


def declared_leaves(
    levels: Sequence[str],
    expect: Mapping[str, Sequence[str]],
    exclude: Sequence[Sequence[str]],
) -> list[tuple[str, ...]]:
    """The leaves ``expect`` declares over ``levels``, every combination
    of its values in the order of the levels, less the cells of
    ``exclude``, where ``"*"`` stands for every value of its level. A
    run and a regroup both take their leaves from here."""
    excluded = [tuple(cell) for cell in exclude]
    return [
        combo
        for combo in itertools.product(*(expect[level] for level in levels))
        if not any(
            all(want in (EVERY_VALUE, value) for want, value in zip(cell, combo))
            for cell in excluded
        )
    ]


def refuse_leaves_not_aggregated(
    declared: Sequence[tuple[str, ...]], listed, path, taker: str
) -> None:
    """Raise if a leaf of ``declared`` is not among ``listed``, the leaves
    the leaves manifest at ``path`` lists. ``taker`` says in the message
    what takes them, which can take fewer leaves than were aggregated,
    not more."""
    absent = [leaf for leaf in declared if leaf not in listed]
    if absent:
        raise ValueError(
            f"{len(absent)} declared leaves are not in the leaves manifest "
            f"{path} (first: {'/'.join(absent[0])}). "
            f"{taker} fewer leaves than were aggregated, "
            f"not more."
        )


def fewer_leaves_said(taken: int, aggregated: int) -> list[str]:
    """Why the statistics carry their counts whatever the config says,
    where fewer leaves are taken than were aggregated, and nothing where
    all are."""
    if taken < aggregated:
        return [
            f"{aggregated - taken} of the {aggregated} aggregated leaves are not declared"
        ]
    return []


class DataConfig(_Strict):
    """What a leaf contains and how to aggregate it.

    ``format`` is declared and never inferred from the file extension.
    For ``netcdf`` leaves, which need the ``[netcdf]`` extra,
    ``value_col`` names the data variable and ``region_dim`` the file's
    region dimension. The reader turns it into the source key column of
    the weights artifact, or into ``region_col`` in a run without
    weights. Every other dimension passes through as a parquet column
    would. A leaf or histclim file that holds statistics is refused by
    its name, and a NetCDF file's dimensions and coordinates count as
    its columns.

    ``level_coords`` maps a tree level to the NetCDF coordinate that
    holds it in each leaf, as agriculture's leaves carry batch, rcp,
    gcm, ssp and their iam as ``model``. Each such coordinate has to
    hold one value equal, as text, to the leaf's level, and is then left
    out, so the tree path and the file check each other. A coordinate
    that is not declared and collides with no level passes through as
    any other, unless ``axis_values`` is set.

    ``axis_values`` names each other axis of a NetCDF leaf, one that is
    not a tree level, the region or the time, with the value every leaf
    holds on it, as agriculture's valued leaves hold variable,
    demand_topcode and Es_Ed. Each has to hold that one value, as text,
    and is left out, and an axis it does not name is refused, so no axis
    reaches the statistics as a column. Left unset, every such axis
    passes through as a column.

    ``dropped_labels`` names the NetCDF coordinates that lie along the
    region or the time, one label a region or a year, as agriculture's
    valued leaves carry trading_group, and each is left out. A label
    holds no one value, so ``axis_values`` cannot declare it, and with
    ``axis_values`` set a label not named here is refused. Left unset, a
    label passes through as a column, and a target whose regions hold
    two labels splits on it.

    ``format = "zarr"`` reads a variable of a zarr store, at zarr format
    2 or 3, and needs the ``[zarr]`` extra. ``value_col`` names the
    variable and ``region_dim`` the store's region dimension, whose
    coordinate holds the region ids. ``subtract_col`` names a variable
    of the same store, of the same dimensions and units, whose values
    are taken off the value's, cell for cell. ``add_col`` names a
    variable of the same store, of the same dimensions and units, whose
    values are added to the value's, cell for cell, before anything
    else is done with them, so a step at "file" and the subtraction act
    on the sum. A cell either of the two has no value in has none.
    ``level_coords`` names the
    coordinate a level selects along, where its name is not the level's.
    A coordinate of one value with no dimension holds the store's one
    value of its level. So does the coordinate named for a level that
    picks the store, which may also lie along a dimension of that one
    value, as a store of one batch holds a dimension batch of length
    one. ``axis_values`` and
    ``dropped_labels`` keep their meaning. A dimension or a coordinate
    that none of these declares is refused, whether or not
    ``axis_values`` is set. The dry run reads each store's own metadata
    and refuses what it can before any leaf is read. A leaf's
    selection is read with the others of one chunk of ``value_col``.

    ``units`` declares what the table's value is in, as a delta run's
    ``data.units`` does. The files' own units are recorded as they state
    them, under ``units``, and they are the input's, which need not be
    the table's: a share of GDP taken from files of dollars states
    dollars. The leaves manifest and the statistics manifest hold the
    declaration under ``declared_units``, beside them, and a run that
    declares none writes what it wrote. The declaration decides nothing
    a leaf holds, so it is no part of the aggregation's identity, and a
    reduce may declare the units of leaves aggregated without one. A
    reduce that declares other units than its leaves were aggregated
    under is refused.
    """

    # Inferring the format from the extension invites a mismatch between
    # what a user thinks is being read and what is read.
    format: Literal["parquet", "csv", "netcdf", "zarr"] = "parquet"
    value_col: str = "value"
    denominator_col: Optional[str] = None
    kind: VariableKind
    version: str = Field(min_length=1)
    group_col: Optional[str] = None
    region_dim: Optional[str] = None
    region_labels: Optional[str] = None
    region_col: Optional[str] = None
    level_coords: Optional[dict[str, str]] = None
    axis_values: Optional[dict[str, str]] = None
    dropped_labels: Optional[list[str]] = None
    subtract_col: Optional[str] = None
    add_col: Optional[str] = None
    units: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _factor_cols_is_a_step(cls, data):
        if isinstance(data, dict) and "factor_cols" in data:
            names = data["factor_cols"] or ["<join>"]
            forms = " and ".join(
                f'[[step]] op = "multiply", by = "{name}", at = "source"'
                for name in names
            )
            raise ValueError(f"data.factor_cols is replaced by steps. Declare {forms}.")
        return data

    @model_validator(mode="after")
    def _region_dim_matches_format(self) -> "DataConfig":
        if self.format == "netcdf" and self.region_dim is None:
            raise ValueError(
                "data.format='netcdf' requires data.region_dim: the file's "
                "region dimension name is declared, not assumed"
            )
        if self.format == "zarr" and self.region_dim is None:
            raise ValueError(
                "data.format='zarr' requires data.region_dim, the store's "
                "region dimension."
            )
        if self.subtract_col is not None and self.format != "zarr":
            raise ValueError(
                "data.subtract_col names a variable of the same store, and is "
                "only meaningful for data.format='zarr'. A file run subtracts "
                "a sibling file, named in tree.subtract_filename."
            )
        if self.subtract_col is not None and self.subtract_col == self.value_col:
            raise ValueError(
                "data.subtract_col equals data.value_col. Subtracting a "
                "variable from itself gives zero everywhere."
            )
        if self.add_col is not None and self.format != "zarr":
            raise ValueError(
                "data.add_col names a variable of the same store, and is only "
                "meaningful for data.format='zarr'. A file run adds a joined "
                "column with a step."
            )
        if self.add_col is not None and self.add_col in (
            self.value_col,
            self.subtract_col,
        ):
            other = (
                "data.value_col"
                if self.add_col == self.value_col
                else "data.subtract_col"
            )
            raise ValueError(
                f"data.add_col equals {other}. Adding a variable to itself "
                f"doubles it, and adding the one that is taken off leaves the "
                f"value as it was."
            )
        if self.format == "zarr":
            # a store is read by its dimensions and coordinates, as a
            # NetCDF file is
            if self.region_labels is not None:
                raise ValueError(
                    "data.region_labels is only meaningful for data.format="
                    "'netcdf'. A store's region coordinate holds the ids."
                )
            return self
        if self.format != "netcdf" and self.region_dim is not None:
            raise ValueError(
                "data.region_dim is only meaningful for data.format='netcdf'; "
                "parquet and csv leaves must already carry the artifact's "
                "source key columns"
            )
        if self.format != "netcdf" and self.region_labels is not None:
            raise ValueError(
                "data.region_labels is only meaningful for data.format='netcdf'"
            )
        if self.format != "netcdf" and self.level_coords is not None:
            raise ValueError(
                "data.level_coords names coordinates of NetCDF leaves, and is "
                "only meaningful for data.format='netcdf'"
            )
        if self.format != "netcdf" and self.axis_values is not None:
            raise ValueError(
                "data.axis_values names axes of NetCDF leaves, and is only "
                "meaningful for data.format='netcdf'"
            )
        if self.format != "netcdf" and self.dropped_labels is not None:
            raise ValueError(
                "data.dropped_labels names coordinates of NetCDF leaves, and "
                "is only meaningful for data.format='netcdf'"
            )
        if self.format != "netcdf" and self.region_col is not None:
            raise ValueError(
                "data.region_col is only meaningful for data.format="
                "'netcdf'; parquet and csv leaves already carry their key "
                "columns under their own names"
            )
        return self


class WarmingPeriod(_Strict):
    """A calendar period of a warming level product. ``gmst_span`` is
    the years the temperature is averaged over to pick a member's
    level, and ``impact_span`` the years of the impacts. Both include
    their first and last year. ``levels`` are the levels of this period
    alone, since the levels members reach by mid century are not those
    they reach by its end."""

    gmst_span: tuple[int, int]
    impact_span: tuple[int, int]
    levels: list[float] = Field(min_length=1)


class WarmingLevelsConfig(_Strict):
    """Warming levels in place of calendar windows.

    ``gmst`` is the temperature table and ``member`` its columns that
    name a series, each of them also a tree level. Nothing that decides
    a level has a default. ``reference_period`` and ``offset`` go
    together, since the offset is the warming up to that period.
    ``smoothing`` says in words how the series in the table was
    smoothed, and "unknown" is an answer. ``join`` names the members
    that join, "declared" for every member the tree declares, or a table
    of member columns to the values that join. A member of the tree
    that does not join is pooled at no level, and the record lists it.

    Each period gives its own ``levels``. A level's band holds a mean
    from ``half_width`` below it, included, to ``half_width`` above it,
    left out, so bands that touch share no mean, and a config whose
    bands overlap in a period is refused when it is read. Bands are
    taken as written in decimal, so 1.1 and 1.3 at half_width 0.1
    touch. For each
    period and level the record counts the members and the distinct
    models among them, a model being the values of ``stats.model_dims``,
    which have to be member columns, and it counts the members in no
    band of the period.

    A leaf is pooled under the level its member has in a period, and
    left out of the periods where it has none. The statistics gain a
    ``warming_level`` column beside ``window``, and their counts add
    ``n_bin_members``, the series of the table behind a statistic. A
    level nobody reaches in a period has no row, and the manifest gives
    it a zero. Statistics come from the leaf files under every stage.
    "per_year" is refused, and so are ``stats.windows`` and
    ``stats.model_weights``, since members at a level count equally. A
    member of the tree with no row in the table is refused before any
    leaf is read, and so is a leaf without a year of an impact span, as
    a row or as a value. The manifest holds the whole record under
    ``warming_levels``.
    """

    gmst: str = Field(min_length=1)
    member: list[str] = Field(min_length=1)
    time_col: str = "year"
    value_col: str = "temp"
    sep: str = ","
    reference_period: tuple[int, int]
    offset: float
    half_width: float = Field(gt=0)
    smoothing: str = Field(min_length=1)
    join: Union[Literal["declared"], dict[str, list[str]]]
    periods: list[WarmingPeriod] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _levels_are_given_by_period(cls, data):
        if isinstance(data, dict) and "levels" in data:
            raise ValueError(
                "stats.warming_levels.levels are given in each period, as "
                "levels in [[stats.warming_levels.periods]], since the levels "
                "of one period need not be those of another"
            )
        return data

    @model_validator(mode="after")
    def _join_names_member_columns(self) -> "WarmingLevelsConfig":
        try:
            _listed(self.join, self.member)
        except ValueError as error:
            raise ValueError(f"stats.warming_levels.{error}") from None
        return self

    @model_validator(mode="after")
    def _bands_do_not_overlap(self) -> "WarmingLevelsConfig":
        for period in self.periods:
            try:
                _checked_levels(
                    period.levels,
                    self.half_width,
                    _window_label(*period.impact_span),
                )
            except ValueError as error:
                raise ValueError(f"stats.warming_levels: {error}") from None
        return self

    def read_table(self) -> GMSTTable:
        """The temperature table, read with the columns named here."""
        return read_gmst(
            self.gmst,
            member_cols=self.member,
            time_col=self.time_col,
            value_col=self.value_col,
            sep=self.sep,
        )

    def assign(
        self, table: GMSTTable, declared: Iterable[Sequence[str]]
    ) -> WarmingLevels:
        """The levels of the members of ``declared`` that join, with the
        settings here. Raises if a member of ``declared`` has no row in
        ``table``, even one that does not join, and as
        `members_that_join` and `assign_warming_levels` raise."""
        declared = list(dict.fromkeys(tuple(member) for member in declared))
        known = set(table.members)
        absent = [member for member in declared if member not in known]
        if absent:
            raise ValueError(
                f"{len(absent)} of the {len(declared)} members the tree "
                f"declares have no row in the temperature table {self.gmst} "
                f"(first: {dict(zip(self.member, absent[0]))}). A name is "
                f"matched as it is written."
            )
        return assign_warming_levels(
            table,
            reference_period=tuple(self.reference_period),
            offset=self.offset,
            half_width=self.half_width,
            periods=[
                Period(
                    tuple(period.gmst_span),
                    tuple(period.impact_span),
                    tuple(period.levels),
                )
                for period in self.periods
            ],
            smoothing=self.smoothing,
            members=members_that_join(self.join, declared, self.member),
        )


class StatsConfig(_Strict):
    """Statistics stage.

    ``time_reduction`` has no default. "window_mean" averages each
    member's years in a window first. "pooled" takes every year of a
    member inside a window as a member of the sample, so a model weight
    applies to each year and ``summation`` acts on the pooled mean
    alone. A year inside two windows is pooled in both, and the counts
    add ``n_sample``, the member-years behind a statistic. "per_year"
    keeps each year from the first to the last of ``years``, which takes
    the place of ``windows``, and the file has a ``year`` column in place
    of ``window``. A year a member lacks there leaves it out of that
    year's statistics. Pooled years and years kept always reduce from
    the leaf files, so they need ``output.write_leaves`` and a
    ``[reduce.pandas]`` budget before a leaf is read, and refuse
    ``output.write_reduced`` and a run without ``[weights]``.

    Under stage ``all`` with "window_mean" each leaf is reduced to its
    window means as it is aggregated, so other ``windows`` take a new
    run, or a run of the reduce stage over leaves that were kept. A
    reduce may change any key here. Under "fast" the last bits of a
    mean follow the order the workers finish in. ``model_weight_names``
    declares the table row of each model whose name is not its row's,
    and the manifest keeps the rows used as ``model_weights_record``,
    beside ``time_reduction``, ``quantile_method``, ``summation`` and
    what the ``plain_median`` column means.
    """

    sample_dims: list[str] = Field(min_length=1)
    time_col: str = Field(min_length=1)
    windows: list[tuple[float, float]] = Field(default_factory=list)
    # In place of `windows`. The periods name their own years.
    warming_levels: Optional[WarmingLevelsConfig] = None
    quantiles: list[float] = Field(default_factory=list)
    include_mean: bool = True
    # Adds two count columns to the statistics file. n_members is the
    # samples each statistic was computed from, a batch of a model
    # counting once a batch, and n_models the climate models among them,
    # the distinct values of model_dims. Off unless asked for, and on
    # whatever the config says where a run pools fewer leaves than were
    # aggregated or takes warming levels.
    include_n_members: bool = False
    # How a quantile is computed. "inverted_cdf" is the estimator, the
    # standard inverse of the empirical distribution. "linear"
    # interpolates between two members and has no weighted form.
    # "lower_step" reproduces the extraction tool, one member below the
    # standard inverse, and is biased low. How a mean is summed. "fast" is the vectorised sum,
    # whose last bits depend on the order the workers hand their leaves
    # back in, and "exact" is the exactly rounded one. Neither has a
    # default, and the manifest records both. See
    # `stats.summarize_samples`.
    quantile_method: Literal["linear", "lower_step", "inverted_cdf"]
    summation: Literal["fast", "exact"]
    # What happens to the years of a member, with no default.
    # "window_mean" takes each member's mean over a window first.
    # "pooled" takes no mean, and the years inside a window are members
    # of the sample with the models and the draws; with include_n_members
    # the file gets an n_sample column as well, the rows behind a
    # statistic. "per_year" takes no mean either and keeps the year, so
    # the statistics are over the members within each year of `years`.
    # The last two take their statistics from the leaf files, by blocks,
    # under every stage. The manifest records it.
    time_reduction: Literal["window_mean", "pooled", "per_year"]
    # the first and the last year of a "per_year" product
    years: Optional[tuple[int, int]] = None
    model_weights: Optional[str] = None
    model_weight_level: Optional[str] = None
    # The row of each member of the weight level whose name is not that
    # of its row, member name to table name, written out. A member takes
    # the row of its own name otherwise, and nothing reads a name to
    # decide what it means. The published SMME tables need it until they
    # carry the members' names. The manifest records it.
    model_weight_names: dict[str, str] = Field(default_factory=dict)
    # The sample dimensions of the climate model, such as ["gcm"], which
    # the count of models beside the count of samples is taken over.
    # Required wherever the statistics carry their counts.
    model_dims: Optional[list[str]] = None

    def identity(self) -> dict:
        """What the settings decide of the statistics, as plain values. A
        setting left unset is not in it, and a file it names is not in
        it by its path, since its hash goes beside it."""
        return self.model_dump(
            mode="json",
            exclude_none=True,
            exclude={"model_weights": True, "warming_levels": {"gmst"}},
        )

    @model_validator(mode="before")
    @classmethod
    def _former_values_are_named(cls, data):
        # Both options were once "legacy". The message says which value
        # it meant for this config.
        if isinstance(data, dict):
            if "pool_years" in data:
                raise ValueError(
                    "stats.pool_years is replaced by stats.time_reduction. "
                    "Use 'pooled' where it was true and 'window_mean' where "
                    "it was false."
                )
            if data.get("quantile_method") == "legacy":
                check_quantile_method(
                    "legacy", weighted=data.get("model_weights") is not None
                )
            if data.get("summation") == "legacy":
                check_summation("legacy")
        return data

    @model_validator(mode="after")
    def _model_dims_are_pooled(self) -> "StatsConfig":
        if self.model_dims is not None:
            if not self.model_dims:
                raise ValueError("stats.model_dims must name at least one column")
            stray = [d for d in self.model_dims if d not in self.sample_dims]
            if stray:
                raise ValueError(
                    f"stats.model_dims {stray} must be among stats.sample_dims "
                    f"{self.sample_dims}; a climate model is counted among the "
                    f"members it pools"
                )
        counted = self.include_n_members or self.warming_levels is not None
        if counted and self.model_dims is None:
            why = (
                "stats.include_n_members is set"
                if self.include_n_members
                else "a warming level writes its counts"
            )
            raise ValueError(
                f"{why}, and the counts are of the samples and of the "
                f"climate models behind each statistic, so stats.model_dims "
                f"has to name the sample dimensions of the climate model, "
                f'such as ["gcm"]'
            )
        return self

    @model_validator(mode="after")
    def _weights_come_together(self) -> "StatsConfig":
        if (self.model_weights is None) != (self.model_weight_level is None):
            raise ValueError(
                "stats.model_weights and stats.model_weight_level come "
                "together: the file says what the weights are, the level "
                "says which sample dimension they attach to"
            )
        if self.model_weight_names and self.model_weights is None:
            raise ValueError(
                "stats.model_weight_names declares rows of a model weights "
                "file, and stats.model_weights names none"
            )
        empty = [m for m, row in self.model_weight_names.items() if not m or not row]
        if empty:
            raise ValueError(
                f"stats.model_weight_names maps a member name to a table name, "
                f"and {empty[0]!r} = {self.model_weight_names[empty[0]]!r} "
                f"leaves one empty"
            )
        rows: dict[str, list[str]] = {}
        for member, row in self.model_weight_names.items():
            rows.setdefault(row, []).append(member)
        shared = [(row, members) for row, members in rows.items() if len(members) > 1]
        if shared:
            row, members = shared[0]
            more = f", and {len(shared) - 1} more rows" if len(shared) > 1 else ""
            raise ValueError(
                f"stats.model_weight_names declares one row for more than one "
                f"member, the row {row!r} for "
                f"{_quoted_list(members)}{more}. Each member needs "
                f"a row of its own."
            )
        # "linear" with model weights is refused here, when the config is
        # read, and not after the leaves
        check_quantile_method(
            self.quantile_method, weighted=self.model_weights is not None
        )
        if (
            self.model_weight_level is not None
            and self.model_weight_level not in self.sample_dims
        ):
            raise ValueError(
                f"stats.model_weight_level {self.model_weight_level!r} must "
                f"be one of stats.sample_dims {self.sample_dims}"
            )
        if self.time_reduction != "window_mean" and self.time_col in self.sample_dims:
            raise ValueError(
                f"stats.time_reduction = {self.time_reduction!r} decides what "
                f"happens to stats.time_col {self.time_col!r} itself. Leave it "
                f"out of stats.sample_dims."
            )
        if self.time_reduction == "per_year":
            if self.years is None:
                raise ValueError(
                    "stats.time_reduction = 'per_year' needs stats.years, the "
                    "first and the last year of the product"
                )
            if self.years[0] > self.years[1]:
                raise ValueError(
                    f"stats.years starts in {self.years[0]}, after it ends in "
                    f"{self.years[1]}"
                )
            if self.windows:
                raise ValueError(
                    "stats.windows and stats.time_reduction = 'per_year' are "
                    "both set. A per-year product has no windows. Give its "
                    "years as stats.years."
                )
            if self.warming_levels is not None:
                raise ValueError(
                    "[stats.warming_levels] and stats.time_reduction = "
                    "'per_year' are both set. A warming level is reached over "
                    "a period, so its statistics are over the years of one."
                )
            return self
        if self.years is not None:
            raise ValueError(
                f"stats.years is for stats.time_reduction = 'per_year', and "
                f"this config has {self.time_reduction!r}"
            )
        if self.warming_levels is None:
            if not self.windows:
                raise ValueError(
                    "stats.windows must list at least one window, unless "
                    "[stats.warming_levels] gives the periods or "
                    "stats.time_reduction is 'per_year'"
                )
            return self
        if self.windows:
            raise ValueError(
                "stats.windows and [stats.warming_levels] are both set. A "
                "period of the warming levels names its own years, so leave "
                "stats.windows out."
            )
        if self.model_weights is not None:
            raise ValueError(
                "stats.model_weights and [stats.warming_levels] are both "
                "set. Model weights are made for a whole ensemble and say "
                "nothing of the members at one warming level, which count "
                "equally."
            )
        unpooled = [
            name for name in self.warming_levels.member if name not in self.sample_dims
        ]
        if unpooled:
            raise ValueError(
                f"stats.warming_levels.member {unpooled} must be among "
                f"stats.sample_dims {self.sample_dims}. A warming level "
                f"pools the members that are at it."
            )
        outside = [
            name
            for name in self.model_dims or []
            if name not in self.warming_levels.member
        ]
        if outside:
            raise ValueError(
                f"stats.model_dims {outside} must be among "
                f"stats.warming_levels.member {self.warming_levels.member}. "
                f"The models at a level are counted in the temperature table, "
                f"which knows only the member columns."
            )
        return self


class PipelineOutputConfig(_Strict):
    """Where the results are written. ``stem`` names the statistics and
    manifest files, so several runs can share one directory.
    ``write_reduced`` also writes the pooled window means, one row a
    target, window and sample member, which `regroup` works on.
    ``write_leaves`` keeps every aggregated leaf with its years under
    ``leaves/``. It is off unless asked for, because the leaves take far
    more disk than the statistics. ``leaves_stem`` names the leaves
    manifest, and is ``stem`` unless set, so a product with other
    windows can take its own stem and reduce the leaves of another.

    A leaf is a parquet file at
    ``leaves/<level values>/<name>.aggregated.parquet``, with
    ``target_ordinal``, the id fields, its own dimensions, the value and
    ``weight_share``. A ratio's leaf holds its ``numerator`` and
    ``denominator`` after the share, with its rows whose denominator
    sums to zero, so a ``[regroup]`` config can sum them. Its rows are
    sorted by target and cut into row
    groups of the same targets in every leaf, so a range of targets is
    read from every leaf without the rest. ``leaves/targets.<hash>.parquet``
    gives the ids of each ordinal in their own type, so an integer 1 and
    a string "1" are different targets. A leaf's own dimension has to be
    an integer, a float, a boolean or a plain string. Its footer names
    what made it, and paths are recorded and never compared. The leaves
    manifest is written with ``"complete": false`` before the first leaf
    and again when every leaf has succeeded. A run that would write a
    leaf another stem's manifest lists is refused, and ``write_reduced``
    is refused under stage ``reduce``.

    A store run is refused at a leaf whose value, or whose subtracted
    variable, is NaN in every cell, and a file run at a leaf whose two
    NetCDF files state different units. The leaves manifest then stays
    incomplete and records the refusal and each leaf's outcome,
    aggregated, refused, failed or not read. Under stage ``all`` the
    statistics manifest is written as well, with the refusal and no
    statistics. A reduce over such leaves says the run was refused, at
    which leaf and why.

    A leaf's record lists the targets it leaves out and counts, in
    ``n_without_basis``, those with no basis in any of its years. It
    holds no share, since a share is taken over the years of a window,
    and only the statistics know the windows. Where a leaves manifest
    is written, the statistics manifest names it by its path, the hash
    of its file and the hash of what it says, and keeps of each leaf
    only what its own run knows, the rows its window
    means came to and the peak memory of its worker, under
    ``leaf_runs``. A run that writes no leaves keeps each leaf's record
    under ``leaves``. A run that subtracts NetCDF files lists in
    both manifests, under ``units``, the units its leaves state, and a
    run that compares no units writes no such key. Leaves are written
    in format version 6 and versions 4 and 5 are read as well. Both
    manifests list their leaves in the plan's order."""

    dir: str = Field(min_length=1)
    write_leaves: bool = False
    leaves_stem: Optional[str] = None
    stem: str = "statistics"
    write_reduced: bool = False


class RunConfig(_Strict):
    """``n_workers`` processes aggregate the leaves in waves, each wave on
    new workers, since a worker's resident memory grows with the leaves
    it has taken. A worker that dies stops the run, naming the leaves in
    flight and saying how the workers ended."""

    n_workers: int = Field(default=1, ge=1)


class MonteCarloPipelineConfig(_Strict):
    """The config of a pipeline run. Without ``weights`` the run is a
    passthrough, with statistics per source region and no spatial
    aggregation. A config that needs an extra the environment lacks is
    refused before the tree is walked, by the dry run as well."""

    weights: Optional[PipelineWeightsRef] = None
    tree: TreeConfig
    data: DataConfig
    stats: StatsConfig
    output: PipelineOutputConfig
    policies: SourceUnitPolicies = Field(default_factory=SourceUnitPolicies)
    run: RunConfig = Field(default_factory=RunConfig)
    reduce: ReduceConfig = Field(default_factory=ReduceConfig)
    join: list[JoinConfig] = Field(default_factory=list)
    step: list[StepConfig] = Field(default_factory=list)
    # where this machine keeps what the run reads, each a name and an
    # absolute path, and in no identity
    roots: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _paths_under_roots(self) -> "MonteCarloPipelineConfig":
        check_roots(self.roots)
        check_paths(self.roots, self.read_paths())
        return self

    def read_paths(self) -> dict[str, Optional[str]]:
        """Every path the run reads, by the setting that names it. Each
        rooted one has to lie under a declared root."""
        warming = self.stats.warming_levels
        return {
            **({"weights.dir": self.weights.dir} if self.weights is not None else {}),
            "tree.root": self.tree.root,
            "stats.model_weights": self.stats.model_weights,
            **(
                {"stats.warming_levels.gmst": warming.gmst}
                if warming is not None
                else {}
            ),
            **{f"the path of join {j.name!r}": j.path for j in self.join},
        }

    @model_validator(mode="after")
    def _store_matches_format(self) -> "MonteCarloPipelineConfig":
        zarr = self.data.format == "zarr"
        if zarr and self.tree.filename is not None:
            raise ValueError(
                "data.format='zarr' reads the store tree.store names. "
                "tree.filename names a file, and a store run has none."
            )
        if zarr and self.tree.store is None:
            raise ValueError(
                "data.format='zarr' reads the store tree.store names, and the "
                "config has no tree.store."
            )
        if not zarr and self.tree.store is not None:
            raise ValueError(
                "tree.store names a zarr store, which only data.format='zarr' "
                "reads. A file run names its file in tree.filename."
            )
        if not zarr and self.tree.filename is None:
            raise ValueError(
                "tree.filename names the file of each leaf, and the config has none."
            )
        if zarr and self.tree.subtract_filename is not None:
            raise ValueError(
                "data.format='zarr' subtracts a variable of the same store, "
                "named in data.subtract_col, and tree.subtract_filename names "
                "a sibling file."
            )
        if zarr and self.weights is None:
            # A gap, not a rule. Nothing makes such a run meaningless, but
            # its leaf file has no name yet, since a run without weights
            # names its leaf after tree.filename.
            raise ValueError(
                "data.format = 'zarr' needs [weights]. A store run without "
                "weights has no name for its leaf files yet, so it is refused."
            )
        return self

    @model_validator(mode="after")
    def _passthrough_is_coherent(self) -> "MonteCarloPipelineConfig":
        if self.weights is None:
            if self.data.kind == "ratio" or self.data.denominator_col is not None:
                raise ValueError(
                    "a ratio needs [weights]: dividing numerator by "
                    "denominator happens at the aggregation target, and "
                    "without weights there is no aggregation step to do "
                    "it in"
                )
            if self.data.format == "netcdf" and self.data.region_col is None:
                raise ValueError(
                    "without [weights] there is no artifact to name the "
                    "region column; declare data.region_col (the "
                    "projection trees key regions as 'hierid')"
                )
            if self.policies != SourceUnitPolicies():
                raise ValueError(
                    "[policies] governs how source units meet the weights; "
                    "without [weights] there is nothing for it to govern"
                )
            if self.stats.time_reduction != "window_mean":
                raise ValueError(
                    f"stats.time_reduction = {self.stats.time_reduction!r} "
                    f"needs [weights]. Its statistics are reduced from the "
                    f"leaf files, and a passthrough run writes none of the "
                    f"kind that reads."
                )
            if self.stats.warming_levels is not None:
                raise ValueError(
                    "[stats.warming_levels] needs [weights]. Warming levels "
                    "are reduced from the leaf files, and a passthrough run "
                    "writes none of the kind that reads."
                )
        elif self.data.region_col is not None:
            raise ValueError(
                "data.region_col is only for passthrough runs without "
                "[weights]; with an artifact the source key column comes "
                "from the artifact schema"
            )
        return self

    @model_validator(mode="after")
    def _subtract_has_no_denominator(self) -> "MonteCarloPipelineConfig":
        subtracts = (
            "tree.subtract_filename"
            if self.tree.subtract_filename is not None
            else "data.subtract_col"
            if self.data.subtract_col is not None
            else None
        )
        if (
            subtracts is not None
            and self.data.denominator_col is not None
            and self.data.denominator_col not in {j.name for j in self.join}
        ):
            raise ValueError(
                f"{subtracts} with a data.denominator_col of the "
                "leaf is not supported: differencing a ratio's numerator and "
                "denominator is a different operation from differencing a "
                "value. A denominator joined from a table is joined after "
                "the difference."
            )
        strangers = [
            level
            for level in (self.data.level_coords or {})
            if level not in self.tree.levels
        ]
        if strangers:
            raise ValueError(
                f"data.level_coords names {strangers[0]!r}, which is not a tree "
                f"level {self.tree.levels}"
            )
        level_of = {
            coord: level for level, coord in (self.data.level_coords or {}).items()
        }
        for axis in self.data.axis_values or {}:
            if axis in (self.data.region_dim, self.stats.time_col):
                what = (
                    "the region dimension"
                    if axis == self.data.region_dim
                    else "the time, stats.time_col"
                )
                raise ValueError(
                    f"data.axis_values names {axis!r}, which is {what}. It names "
                    f"the other axes, each held at one value."
                )
            if axis in level_of:
                raise ValueError(
                    f"data.axis_values names {axis!r}, which data.level_coords "
                    f"declares as holding tree level {level_of[axis]!r}"
                )
            if axis in self.tree.levels:
                raise ValueError(
                    f"data.axis_values names {axis!r}, which is a tree level. A "
                    f"coordinate that holds a tree level is declared in "
                    f"data.level_coords."
                )
        for name in self.data.dropped_labels or []:
            if name in (self.data.region_dim, self.stats.time_col):
                what = (
                    "the region dimension"
                    if name == self.data.region_dim
                    else "the time, stats.time_col"
                )
                raise ValueError(
                    f"data.dropped_labels names {name!r}, which is {what}. It "
                    f"names the labels along them, which the run leaves out."
                )
            if name in level_of:
                raise ValueError(
                    f"data.dropped_labels names {name!r}, which data.level_coords "
                    f"declares as holding tree level {level_of[name]!r}"
                )
            if name in (self.data.axis_values or {}):
                raise ValueError(
                    f"data.dropped_labels names {name!r}, which data.axis_values "
                    f"declares as an axis of one value"
                )
            if name in self.tree.levels:
                raise ValueError(
                    f"data.dropped_labels names {name!r}, which is a tree level. "
                    f"A coordinate that holds a tree level is declared in "
                    f"data.level_coords."
                )
        if (
            self.stats.model_weight_level is not None
            and self.stats.model_weight_level not in self.tree.levels
        ):
            raise ValueError(
                f"stats.model_weight_level {self.stats.model_weight_level!r} "
                f"must be a tree level {self.tree.levels}"
            )
        if self.stats.warming_levels is not None:
            strangers = [
                name
                for name in self.stats.warming_levels.member
                if name not in self.tree.levels
            ]
            if strangers:
                raise ValueError(
                    f"stats.warming_levels.member {strangers} must be tree "
                    f"levels {self.tree.levels}. A leaf's member is read off "
                    f"its level values."
                )
        _check_pass(self)
        return self


def _check_pass(cfg: "MonteCarloPipelineConfig") -> None:
    """Raise if the joins, the steps and their uses do not fit the run or
    are not in the order the pass takes them. A join's name is a column
    no other part of the run has, a join keys only on an earlier one at
    its own point, every join is used, and a step reads a join made at
    its own point."""
    names = [j.name for j in cfg.join]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"join names {twice} are used twice")
    taken = {
        "a tree level": set(cfg.tree.levels),
        "data.value_col": {cfg.data.value_col},
        "data.group_col": {cfg.data.group_col} - {None},
        "stats.time_col": {cfg.stats.time_col},
        "stats.sample_dims": set(cfg.stats.sample_dims),
    }
    marks = (STATISTIC_COLUMN, PLAIN_MEDIAN_COLUMN, QUANTILE_COLUMN)
    for i, join in enumerate(cfg.join):
        for what, columns in taken.items():
            if join.name in columns:
                raise ValueError(
                    f"join {join.name!r} has the name of {what}. A join adds "
                    f"a column, so its name has to be new."
                )
        if join.name in marks or QUANTILE_NAME_RE.search(join.name):
            raise ValueError(
                f"join {join.name!r} has a name that marks statistics. Name "
                f"it for what it holds."
            )
        later = [d for d in join.keys.values() if d in names[i:]]
        if later:
            raise ValueError(
                f"join {join.name!r} keys on {later}, which is not joined "
                f"before it. A join keys only on the joins declared above it."
            )
        made_at = {j.name: j.at for j in cfg.join[:i]}
        elsewhere = [
            d for d in join.keys.values() if made_at.get(d, join.at) != join.at
        ]
        if elsewhere:
            raise ValueError(
                f"join {join.name!r} at {join.at} keys on {elsewhere}, joined at "
                f"another point. A join keys only on joins made at its own point."
            )
    _in_pass_order([(f"join {j.name!r} at {j.at}", j.at) for j in cfg.join], "joins")
    _in_pass_order(
        [(f"step {i} ({st.op} at {st.at})", st.at) for i, st in enumerate(cfg.step, 1)],
        "steps",
    )
    joins_at = {j.name: j.at for j in cfg.join}
    for i, step in enumerate(cfg.step, 1):
        where = f"step {i} ({step.op} at {step.at})"
        if step.at not in ALLOWED[step.op]:
            raise ValueError(
                f"{where}: {step.op} runs only at {list(ALLOWED[step.op])}."
            )
        if step.by is not None:
            if step.by not in joins_at:
                raise ValueError(
                    f"{where} reads {step.by!r}, which is not a join. A step reads "
                    f"a column a [[join]] adds."
                )
            if joins_at[step.by] != step.at:
                raise ValueError(
                    f"{where} reads {step.by!r}, joined at {joins_at[step.by]}. A "
                    f"step reads a join made at its own point."
                )
        if step.skip_zero is not None:
            if step.skip_zero not in joins_at:
                raise ValueError(
                    f"{where} skips where {step.skip_zero!r} is zero, which is "
                    f"not a join. skip_zero names a column a [[join]] adds."
                )
            if joins_at[step.skip_zero] != step.at:
                raise ValueError(
                    f"{where} skips where {step.skip_zero!r} is zero, joined at "
                    f"{joins_at[step.skip_zero]}. A step reads a join made at "
                    f"its own point."
                )
            if cfg.data.kind != "ratio" or step.skip_zero != cfg.data.denominator_col:
                raise ValueError(
                    f"{where} skips where {step.skip_zero!r} is zero, which is "
                    f"not the denominator of a ratio. A group is spared only "
                    f"where it weighs nothing, and a region weighs nothing in "
                    f"its unit's ratio where data.denominator_col is zero."
                )
        # dividing by a constant scales every cell alike, so the weights
        # sum what they would have summed
        if step.op == "divide" and step.by is not None and cfg.weights is not None:
            raise ValueError(
                f"{where} divides by {step.by!r} in a run with weights, which "
                f"would sum or average ratios. Declare kind = 'ratio' with "
                f"denominator_col = {step.by!r} for a ratio of totals, or divide "
                f"in a run without weights."
            )
    denominator = cfg.data.denominator_col
    if denominator in joins_at and joins_at[denominator] != "source":
        raise ValueError(
            f"data.denominator_col {denominator!r} is joined at "
            f"{joins_at[denominator]}. A denominator is joined at source, after "
            f"the difference, so it is not differenced."
        )
    keyed = {d for j in cfg.join for d in j.keys.values()}
    used = {denominator} | {st.by for st in cfg.step} | keyed
    unused = [n for n in names if n not in used]
    if unused:
        raise ValueError(
            f"joins {unused} are used by nothing. A use names the column, as "
            f"data.denominator_col, a step's by or a later join's key, and an "
            f"unused column would be taken as a dimension."
        )


def _in_pass_order(entries: list[tuple[str, str]], what: str) -> None:
    """Raise if ``entries``, each a description and its point, are not in
    the order the pass reaches the points in ``POINTS``."""
    for (before, at_before), (after, at_after) in zip(entries, entries[1:]):
        if POINTS.index(at_after) < POINTS.index(at_before):
            raise ValueError(
                f"{after} is listed after {before}, and the pass reaches "
                f"{at_after} first. List the {what} in the order they run."
            )


def load_pipeline_config(path: str | Path) -> MonteCarloPipelineConfig:
    """The validated config of a pipeline TOML.

    ``weights.dir``, ``tree.root``, ``output.dir``,
    ``stats.model_weights`` and ``stats.warming_levels.gmst`` given as
    relative paths resolve against the config file's directory, as in
    `config.load_config`. Raises if the file does not exist.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"pipeline config not found: {p}")
    data = _read_toml(p)

    relative: list[str] = []

    def _resolve(value: str) -> str:
        return _resolved(value, p.parent, relative)

    for *sections, key in (
        ("weights", "dir"),
        ("tree", "root"),
        ("output", "dir"),
        ("stats", "model_weights"),
        ("stats", "warming_levels", "gmst"),
    ):
        block = data
        for section in sections:
            block = block.get(section) if isinstance(block, dict) else None
        if isinstance(block, dict) and isinstance(block.get(key), str):
            # where a run writes needs no root, so it is not under config's
            block[key] = (
                _resolved(block[key], p.parent)
                if (sections, key) == (["output"], "dir")
                else _resolve(block[key])
            )
    for entry in data.get("join") or []:
        if isinstance(entry, dict) and isinstance(entry.get("path"), str):
            entry["path"] = _resolve(entry["path"])
    declare_config_root(data, p.parent, relative)
    return MonteCarloPipelineConfig.model_validate(data)


def _read_toml(path: Path) -> dict:
    """The TOML file at ``path`` as a dict, read as every pipeline config
    is, by tomllib or by tomli below Python 3.11."""
    with Path(path).open("rb") as f:
        return tomllib.load(f)


def _resolved(value: str, base: Path, relative: Optional[list] = None) -> str:
    """``value`` as a path from the root of the disk, taken from ``base``
    where it is relative. A path that was relative is added to
    ``relative``."""
    if "://" in value or value.startswith("/"):
        return value
    resolved = str((base / value).resolve())
    if relative is not None:
        relative.append(resolved)
    return resolved


def load_model_weight_names(path: str | Path) -> dict[str, str]:
    """The ``[stats.model_weight_names]`` table of a TOML file, member
    name to table name, so that a run and a script can declare the same
    rows. Raises if the file has no such table, or a name is not a
    string."""
    p = Path(path).resolve()
    with p.open("rb") as f:
        data = tomllib.load(f)
    names = data.get("stats", {}).get("model_weight_names")
    if not isinstance(names, dict):
        raise ValueError(f"{p} has no [stats.model_weight_names] table")
    bad = [(k, v) for k, v in names.items() if not isinstance(v, str) or not v]
    if bad:
        raise ValueError(
            f"{p} maps a member name to a table name, both strings; got "
            f"{bad[0][0]!r} = {bad[0][1]!r}"
        )
    return dict(names)


def load_warming_levels(path: str | Path) -> WarmingLevelsConfig:
    """The ``[stats.warming_levels]`` table of a TOML file, validated,
    so that a run and a test can read the same settings. A relative
    ``gmst`` resolves against the file's directory, as in
    `load_pipeline_config`. Raises if the file has no such table."""
    p = Path(path).resolve()
    with p.open("rb") as f:
        data = tomllib.load(f)
    warming = data.get("stats", {}).get("warming_levels")
    if not isinstance(warming, dict):
        raise ValueError(f"{p} has no [stats.warming_levels] table")
    if isinstance(warming.get("gmst"), str):
        warming["gmst"] = _resolved(warming["gmst"], p.parent)
    return WarmingLevelsConfig.model_validate(warming)


@dataclass(frozen=True)
class Leaf:
    """One unit of work, its level values and its resolved paths.
    ``output_path`` is None when the run writes no leaf file. In a store
    run ``path`` is the store, and ``selection`` pairs each coordinate
    the leaf selects along with its value. It is None in a file run."""

    values: tuple[str, ...]
    path: Path
    output_path: Path | None
    subtract_path: Path | None = None
    selection: Optional[tuple[tuple[str, str], ...]] = None

    def labels(self, levels: list[str]) -> dict[str, str]:
        return dict(zip(levels, self.values))


@dataclass(frozen=True)
class PipelinePlan:
    """What a run would do. A dry run returns it, and a run carries it
    out."""

    leaves: list[Leaf]
    missing: list[Leaf]
    stats_path: Path
    manifest_path: Path
    # set when the run writes leaf files in the layout of `leaves`
    leaves_manifest_path: Path | None = None
    stage: str = "all"
    # what a dry run of the reduce stage found, one line each
    notes: tuple[str, ...] = ()
    # in a store run, why leaves are missing, what refuses the run and
    # what each store holds, all found before any leaf is read
    missing_lines: tuple[str, ...] = ()
    refusals: tuple[str, ...] = ()
    stores: tuple = ()

    def summary(self) -> str:
        lines = [f"pipeline plan: {len(self.leaves)} declared leaves"]
        if self.stage != "aggregate":
            lines += [
                f"  statistics -> {self.stats_path}",
                f"  manifest   -> {self.manifest_path}",
            ]
        if self.leaves_manifest_path is not None:
            lines.append(f"  leaves     -> {self.leaves_manifest_path}")
        lines += list(self.notes)
        if self.missing and self.missing_lines:
            lines.append(f"  MISSING {len(self.missing)} declared leaves:")
            lines += [f"    {line}" for line in self.missing_lines]
        elif self.missing:
            lines.append(
                f"  MISSING {len(self.missing)} declared leaves, e.g. "
                f"{[str(m.path) for m in self.missing[:5]]}"
            )
        if self.refusals:
            lines.append("  REFUSED before any leaf is read:")
            lines += [f"    {line}" for line in self.refusals]
        return "\n".join(lines)


@dataclass
class PipelineResult:
    """Statistics frame plus per-leaf accounting for a completed run.
    ``stats`` is None after the aggregate stage, which takes none."""

    stats: Optional[pd.DataFrame]
    leaf_reports: list[dict]
    paths: dict[str, str] = field(default_factory=dict)


def resolve_plan(cfg: MonteCarloPipelineConfig, stage: Stage = "all") -> PipelinePlan:
    """The plan of a run, with every declared leaf and those missing on
    disk. Under stage "reduce" a leaf is missing if its leaf file is,
    and otherwise if its source file or its subtract file is. Nothing is
    created or written. In a store run outside stage "reduce" each
    store's metadata is read and checked, and a leaf is missing if its
    store is, or a value it selects."""
    root = Path(cfg.tree.root)
    out_root = Path(cfg.output.dir)
    leaves: list[Leaf] = []
    missing: list[Leaf] = []
    for combo in declared_leaves(cfg.tree.levels, cfg.tree.expect, cfg.tree.exclude):
        rel = Path(*combo)
        selection = None
        if cfg.tree.store is not None:
            labels = dict(zip(cfg.tree.levels, combo))
            path = root / cfg.tree.store.format(**labels)
            selection = tuple(
                (coord, labels[level]) for level, coord in _store_coords(cfg).items()
            )
        else:
            path = root / rel / cfg.tree.filename
        subtract_path = (
            root / rel / cfg.tree.subtract_filename
            if cfg.tree.subtract_filename is not None
            else None
        )
        if not (cfg.output.write_leaves or stage == "reduce"):
            output_path = None
        elif cfg.weights is None:
            # passthrough has no targets to lay a leaf out by, and keeps
            # the file it always wrote
            output_path = out_root / "leaves" / rel / f"aggregated_{cfg.tree.filename}"
        else:
            # a store run's leaf is named after its variable, as a file
            # run's is after its file
            named = (
                cfg.data.value_col
                if cfg.tree.store is not None
                else Path(cfg.tree.filename).stem
            )
            output_path = out_root / "leaves" / rel / f"{named}.aggregated.parquet"
        leaf = Leaf(
            values=tuple(combo),
            path=path,
            output_path=output_path,
            subtract_path=subtract_path,
            selection=selection,
        )
        leaves.append(leaf)
        if stage == "reduce":
            # the source tree is not opened, only the leaf files
            if not output_path.exists():
                missing.append(leaf)
        elif cfg.tree.store is not None:
            # a store's leaves are checked together below
            pass
        elif not path.exists() or (
            subtract_path is not None and not subtract_path.exists()
        ):
            missing.append(leaf)
    found: dict = {}
    if cfg.tree.store is not None and stage != "reduce":
        found = _stores_checked(cfg, leaves, stage)
        missing = [leaf for leaf in leaves if leaf in found["missing"]]
    refusals = list(found.get("refusals", ()))
    if cfg.weights is not None and stage != "reduce":
        # a table whose targets hold some source units in part is taken
        # only as the config declares, and the plan says so before a leaf
        # is read
        try:
            _partial_coverage_accepted(
                cfg.weights, _recorded_partial_coverage(cfg.weights)
            )
        except ValueError as error:
            refusals.append(str(error))
    return PipelinePlan(
        leaves=leaves,
        missing=missing,
        stats_path=out_root / f"{cfg.output.stem}.parquet",
        manifest_path=out_root / f"{cfg.output.stem}.manifest.json",
        leaves_manifest_path=(
            out_root / "leaves" / f"{_leaves_stem(cfg)}.leaves.manifest.json"
            if (cfg.output.write_leaves or stage == "reduce")
            and cfg.weights is not None
            else None
        ),
        stage=stage,
        notes=found.get("notes", ()),
        missing_lines=found.get("missing_lines", ()),
        refusals=tuple(refusals),
        stores=found.get("stores", ()),
    )


def _stores_checked(
    cfg: MonteCarloPipelineConfig, leaves: list[Leaf], stage: str
) -> dict:
    """What each store of a store run holds of its leaves, read from the
    store's own metadata. It gives the leaves each store lacks and why,
    what refuses the run, a line on the objects outside the stores'
    hierarchy, and each store as `zarr_io.inspect_store` found it."""
    from cil_regionalization import zarr_io

    picks = _store_levels(cfg.tree.store)
    selecting = _store_coords(cfg)
    coords = cfg.data.level_coords or {}
    declared = zarr_io.Declared(
        value_col=cfg.data.value_col,
        subtract_col=cfg.data.subtract_col,
        add_col=cfg.data.add_col,
        other_variables=_store_denominator(cfg),
        region_dim=cfg.data.region_dim,
        time_dim=cfg.stats.time_col,
        selecting=tuple(selecting.items()),
        checked=tuple((level, coords[level]) for level in picks if level in coords),
        axis_values=tuple((cfg.data.axis_values or {}).items()),
        dropped_labels=tuple(cfg.data.dropped_labels or ()),
        kind=cfg.data.kind,
        # Not an omission. The aggregate takes no window and its leaves
        # keep every year, so one set of leaves serves whatever windows a
        # later reduce declares. Checking the windows here would tie the
        # leaves to this config's.
        windows=tuple(_windows(cfg)) if stage != "aggregate" else (),
    )
    by_store: dict[Path, list[Leaf]] = {}
    for leaf in leaves:
        by_store.setdefault(leaf.path, []).append(leaf)
    root = Path(cfg.tree.root)
    stores, missing, missing_lines, refusals = [], set(), [], []
    for path, held in by_store.items():
        labels = held[0].labels(cfg.tree.levels)
        store = zarr_io.inspect_store(
            path,
            path.relative_to(root).as_posix(),
            {level: labels[level] for level in picks},
            [
                {level: leaf.labels(cfg.tree.levels)[level] for level in selecting}
                for leaf in held
            ],
            declared,
        )
        stores.append(store)
        refusals += store.refusals
        for line, lacking in store.absent:
            missing_lines.append(line)
            missing.update(held[i] for i in lacking)
    outside: dict[str, int] = {}
    for store in stores:
        for name in (store.record or {}).get("outside_hierarchy", []):
            outside[name] = outside.get(name, 0) + 1
    notes = tuple(
        f"  objects outside the zarr hierarchy: {name!r} at the root of {n} of "
        f"{len(stores)} stores"
        for name, n in outside.items()
    )
    return {
        "stores": tuple(stores),
        "missing": missing,
        "missing_lines": tuple(missing_lines),
        "refusals": tuple(refusals),
        "notes": notes,
    }


def _store_denominator(cfg: MonteCarloPipelineConfig) -> tuple[str, ...]:
    """The denominator a store run reads beside its value, unless a join
    gives it."""
    denominator = cfg.data.denominator_col
    if denominator is None or denominator in {j.name for j in cfg.join}:
        return ()
    return (denominator,)


def _leaves_stem(cfg: MonteCarloPipelineConfig) -> str:
    return cfg.output.leaves_stem or cfg.output.stem


# What the plain_median column of the statistics says, recorded in every
# manifest beside the method.
_PLAIN_MEDIAN_MEANING = (
    'true on a q50 row that "lower_step" gives as the plain median of '
    "members that count equally, as WeightedECDF.inverse of the historical "
    "extraction tool gives it, and not a point of the step, so it can sit "
    "above the quantile at the next level and is left out of the check of "
    "the quantiles' order. False on every other row."
)


@dataclass(frozen=True)
class _Aggregation:
    """What a run aggregates its leaves with, made before its first leaf
    is read and before anything is written. ``start`` is the leaves
    manifest `_begin_leaves` writes, or None for a run that writes no
    leaves. ``join_tables`` is empty except in a dry run, which
    aggregates its leaf in this process with the tables it checked."""

    artifact: Optional["WeightsArtifact"]
    artifact_sha256: Optional[dict]
    model_weights: Optional[ModelWeights]
    join_records: list
    groups: list
    threads: dict
    identity: dict
    targets: Optional[leaf_format.TargetTable]
    start: Optional[dict]
    common_task: tuple
    initargs: tuple
    join_tables: tuple = ()


def _aggregation(
    cfg: MonteCarloPipelineConfig,
    plan: PipelinePlan,
    stage: Stage,
    by_blocks: bool,
    *,
    lay_out_only: bool = False,
) -> _Aggregation:
    """What a run at ``stage`` aggregates its leaves with. Under
    ``lay_out_only`` a leaf is laid out and nothing of it is written,
    as a dry run aggregates one, and the join tables are kept for it.
    Raises if the tree's level names and the weights' id fields
    collide, or a join is refused."""
    artifact, artifact_sha256 = (
        _load_artifact(cfg.weights.dir, cfg.weights.stem)
        if cfg.weights is not None
        else (None, None)
    )
    _check_level_names(
        cfg.tree.levels,
        list(artifact.schema.id_fields) if artifact is not None else [],
    )
    model_weights = _model_weights(cfg) if stage != "aggregate" else None
    join_records, join_tables = (
        _joins_checked(cfg, plan, artifact) if cfg.join else ([], [])
    )

    # a store run reads the leaves of one chunk of its value together
    groups = (
        _store_groups(cfg, plan)
        if cfg.tree.store is not None
        else [(leaf,) for leaf in plan.leaves]
    )
    # as many processes read as there are workers, or the parent alone
    readers = 1 if cfg.run.n_workers == 1 or len(groups) <= 1 else cfg.run.n_workers
    threads = reader_threads(readers)
    identity = _aggregation_identity(cfg, artifact, artifact_sha256, join_tables)
    job = {
        "reduce": stage == "all" and not by_blocks,
        # judged here once, before any leaf is read
        "allow_partial_coverage": _partial_coverage_accepted(
            cfg.weights, artifact.partial_coverage if artifact is not None else None
        ),
        "artifact_sha256": artifact_sha256,
        "join_sha256": [t.sha256 for t in join_tables],
        "joined": frozenset(j.name for j in cfg.join),
        "steps": list(enumerate(cfg.step, 1)),
        "leaf_file": None,
    }
    if lay_out_only:
        job["lay_out_only"] = True
    targets = start = None
    if plan.leaves_manifest_path is not None:
        targets = leaf_format.TargetTable.from_frame(
            artifact.frame, artifact.schema.id_fields
        )
        start = _leaves_start(cfg, plan, targets, identity, threads, join_records)
        job["leaf_file"] = {
            # read here and sent along, because a worker that is spawned
            # imports the module afresh
            "targets_per_group": start["targets_per_group"],
            "target_digest": targets.digest,
            "aggregation": identity,
            "aggregation_digest": start["aggregation_digest"],
            "roots": cfg.roots,
        }
    common_task = (
        cfg.tree.levels,
        cfg.data,
        cfg.weights.weight if cfg.weights is not None else None,
        cfg.policies,
        cfg.stats,
        job,
    )
    initargs = (
        cfg.weights.dir if cfg.weights is not None else None,
        cfg.weights.stem if cfg.weights is not None else None,
        model_weights,
        readers,
        list(cfg.join),
        _computed_with(cfg),
    )
    return _Aggregation(
        artifact=artifact,
        artifact_sha256=artifact_sha256,
        model_weights=model_weights,
        join_records=join_records,
        groups=groups,
        threads=threads,
        identity=identity,
        targets=targets,
        start=start,
        common_task=common_task,
        initargs=initargs,
        join_tables=tuple(join_tables) if lay_out_only else (),
    )


def _tasks(
    cfg: MonteCarloPipelineConfig, plan: PipelinePlan, setup: _Aggregation
) -> tuple[list, Callable, Callable]:
    """The tasks of a run, one a group of ``setup``, with the function
    that takes one and the one that names it. A store run's task holds
    what to read, and the read is the task's own."""
    if cfg.tree.store is None:
        return (
            [(leaf, *setup.common_task) for (leaf,) in setup.groups],
            _process_leaf,
            (lambda task: "/".join(task[0].values)),
        )
    read = _group_read(cfg, plan, setup.artifact)
    return (
        [(group, *setup.common_task, read(group)) for group in setup.groups],
        _process_group,
        _group_name,
    )


def run_pipeline(
    cfg: MonteCarloPipelineConfig,
    *,
    dry_run: bool = False,
    stage: Stage = "all",
    verify_leaves: bool = False,
    read_every_leaf: bool = False,
) -> PipelinePlan | PipelineResult:
    """The result of a run, or under ``dry_run`` its plan, with nothing
    written. ``stage="aggregate"`` writes the leaf files and their
    manifest and stops, and the result's ``stats`` is then None.
    ``stage="reduce"`` takes the statistics from leaf files written
    before, never opens the source tree and reads the weights artifact
    only to hash it. ``verify_leaves`` goes with stage "reduce" alone
    and hashes every leaf file first, which reads all of them. A dry run
    of stage "all" or "aggregate" plans the reduce's blocks from a leaf
    it aggregates and writes nothing of, and ``read_every_leaf`` makes it
    read every leaf's structure as well, which it needs to refuse a plan
    it has not confirmed. Outside a dry run, raises if a declared leaf
    is missing or any leaf fails."""
    _check_stage(cfg, stage)
    _check_extras(cfg, stage)
    if verify_leaves and stage != "reduce":
        raise ValueError(
            "verify_leaves checks the leaf files the reduce stage reads, so "
            "it goes with stage 'reduce'"
        )
    if read_every_leaf and not (dry_run and stage != "reduce"):
        raise ValueError(
            "read_every_leaf reads the leaves a dry run of stage 'all' or "
            "'aggregate' plans the reduce's blocks from, so it goes with "
            "dry_run at those stages"
        )
    plan = resolve_plan(cfg, stage)
    if stage == "reduce":
        return _run_reduce(cfg, plan, dry_run=dry_run, verify_leaves=verify_leaves)
    # pooled years, years kept and warming levels are reduced from the
    # leaf files this run writes
    by_blocks = stage == "all" and bool(_from_leaf_files(cfg))
    warming = None
    if by_blocks:
        # asked before pass 1, which may take hours
        backend = get_backend(cfg.reduce)
        backend.check_options()
        _check_methods_supported(cfg, backend)
        warming = _warming_levels(cfg, plan)
    if dry_run:
        notes, setup = _blocks_planned(
            cfg, plan, stage, by_blocks, warming, read_every_leaf
        )
        if cfg.join and setup is not None:
            # checked once, by the setup the leaf was aggregated with
            notes = notes + _join_notes(setup.join_records)
        elif cfg.join:
            artifact = (
                _load_artifact(cfg.weights.dir, cfg.weights.stem)[0]
                if cfg.weights is not None
                else None
            )
            notes = notes + _join_notes(_joins_checked(cfg, plan, artifact)[0])
        if cfg.step:
            notes = notes + _step_notes(cfg)
        return _with_notes(plan, notes) if notes else plan
    if plan.refusals:
        raise ValueError(
            "pipeline: the run is refused before any leaf is read.\n  "
            + "\n  ".join(plan.refusals)
        )
    if plan.missing:
        shown = [str(m.path) for m in plan.missing[:10]]
        why = (
            "; ".join(plan.missing_lines)
            if plan.missing_lines
            else f"first {len(shown)}: {shown}"
        )
        raise ValueError(
            f"pipeline: {len(plan.missing)} of {len(plan.leaves)} declared "
            f"leaves are missing on disk ({why}). "
            f"Fix the tree or the [tree.expect] declaration; the pipeline "
            f"does not run over a partial universe."
        )
    for line in plan.notes:
        # what the stores hold outside their hierarchy, said once
        print(line.strip(), flush=True)

    setup = _aggregation(cfg, plan, stage, by_blocks)
    artifact, artifact_sha256 = setup.artifact, setup.artifact_sha256
    model_weights, join_records = setup.model_weights, setup.join_records
    groups, aggregate_threads, identity = setup.groups, setup.threads, setup.identity
    leaves_document = None
    if setup.start is not None:
        # Nothing has been created under the output directory so far.
        # The config, the level names and the model weights are checked.
        leaves_document = _begin_leaves(plan, setup.start, setup.targets, cfg.roots)
    tasks, process, name = _tasks(cfg, plan, setup)
    initargs = setup.initargs
    # the log states which code ran: an editable install picks up
    # whatever is on disk at launch, so the file path plus this marker
    # ties a run to a pipeline build
    print(
        f"pipeline code: {Path(__file__).resolve()} "
        f"(worker-init, per-leaf weights, memory instrumentation)",
        flush=True,
    )
    _log_memory("start")

    outcomes: list[dict] = []
    first_written: dict = {}

    def collect(outcome: dict) -> None:
        # The first leaf file to arrive fixes the columns. A later one
        # that differs stops the run there, not after the last leaf.
        written = outcome.get("leaf_file")
        if written is not None and not first_written:
            first_written.update(leaf=outcome["leaf"], schema=written["schema"])
        elif written is not None and written["schema"] != first_written["schema"]:
            raise ValueError(
                f"leaf {'/'.join(outcome['leaf'])} was written with columns "
                f"{written['schema']} where leaf "
                f"{'/'.join(first_written['leaf'])} has "
                f"{first_written['schema']}. The leaves of one tree need "
                f"the same columns and dtypes. The run stopped after "
                f"{len(outcomes) + 1} of {len(plan.leaves)} leaves, and the "
                f"leaves manifest is left incomplete."
            )
        outcomes.append(outcome)
        if outcome.get("refused") is not None:
            # A leaf refused stops the run there. Beside the stop above,
            # and not a copy of it, since this one writes its records.
            raise StopAfterInFlight()

    def each(result) -> list[dict]:
        # a task of a store run hands back an outcome for each of its leaves
        return result if isinstance(result, list) else [result]

    if cfg.run.n_workers == 1 or len(tasks) <= 1:
        _init_worker(*initargs)
        try:
            for task in tasks:
                for outcome in each(process(task)):
                    collect(outcome)
        except StopAfterInFlight:
            pass
    else:
        # The artifact loads once per worker (initializer), not once per
        # task: shipping it in every task pickle made long-lived workers
        # churn through thousands of unpickled copies, and their resident
        # memory grew with leaves processed. New workers for every wave of
        # LEAVES_PER_WORKER leaves a worker bound what churn remains. A
        # worker that dies stops the run, where a multiprocessing.Pool
        # waited for ever for the leaf it held.
        worker_peak = 0.0

        def take(result) -> None:
            nonlocal worker_peak
            for outcome in each(result):
                collect(outcome)
                worker_peak = max(worker_peak, outcome.get("worker_peak_gb") or 0.0)
                if len(outcomes) % 250 == 0 or len(outcomes) == len(plan.leaves):
                    _log_memory(
                        f"leaves {len(outcomes)}/{len(plan.leaves)}, "
                        f"max worker peak {worker_peak:.1f}G"
                    )

        try:
            run_in_waves(
                process,
                tasks,
                n_workers=cfg.run.n_workers,
                # a worker takes about as many leaves as in a file run
                per_worker=max(1, LEAVES_PER_WORKER // max(map(len, groups))),
                initializer=_init_worker,
                initargs=initargs,
                on_result=take,
                name=name,
                what="pipeline",
            )
        except StopAfterInFlight:
            # the tasks in flight are done and collected
            pass
        except WorkerDied as error:
            kept = (
                " The leaf files written so far are kept, and the leaves "
                "manifest is left incomplete."
                if leaves_document is not None
                else ""
            )
            raise WorkerDied(f"{error} No statistics were written.{kept}") from None
    _log_memory("all leaves collected")
    if any(o.get("refused") is not None for o in outcomes):
        _refused_run(
            cfg, plan, stage, leaves_document, outcomes, aggregate_threads, identity
        )

    failures = [o for o in outcomes if o["error"] is not None]
    if failures:
        done = len(outcomes) - len(failures)
        # thousands of leaves usually fail the same way; report each
        # distinct error once with a count, not one message per leaf
        by_error: dict[str, list] = {}
        for f in failures:
            by_error.setdefault(f["error"][:400], []).append(f["leaf"])
        detail = "; ".join(
            f"{len(leaves)} leaves (first {'/'.join(leaves[0])}): {err}"
            for err, leaves in list(by_error.items())[:3]
        )
        raise ValueError(
            f"pipeline: partial run, {done} of {len(outcomes)} leaves "
            f"succeeded and {len(failures)} failed with "
            f"{len(by_error)} distinct errors ({detail}). No statistics "
            f"were written."
        )
    _say_once(outcomes)
    units = _units_stated(outcomes)

    files = {tuple(o["leaf"]): o.pop("leaf_file") for o in outcomes}
    common = _split_targets(outcomes)
    if leaves_document is not None:
        _finish_leaves(
            plan, leaves_document, outcomes, files, common, units, roots=cfg.roots
        )
        if not by_blocks:
            # the second pass prints it
            print(_unlisted_report(plan.leaves_manifest_path.parent), flush=True)
    if stage == "aggregate":
        for o in outcomes:
            o.pop("frame")
        return PipelineResult(
            stats=None,
            leaf_reports=outcomes,
            paths={"leaves_manifest": str(plan.leaves_manifest_path)},
        )
    if by_blocks:
        del outcomes
        try:
            return _run_reduce(
                cfg,
                plan,
                dry_run=False,
                verify_leaves=False,
                model_weights=model_weights,
                warming=warming,
                stage="all",
            )
        except (ValueError, RuntimeError) as error:
            # a subclass may not take a message alone
            kind = RuntimeError if isinstance(error, RuntimeError) else ValueError
            raise kind(
                f"{error} The leaves are written and their manifest is "
                f"complete ({plan.leaves_manifest_path}). Stage 'reduce' "
                f"takes the statistics from them without aggregating again."
            ) from error

    # Leaves arrive already reduced to window means (see _process_leaf),
    # so the pooled frame is targets x dims x windows per leaf, not
    # targets x dims x years. One pooled-statistics call serves every
    # window: the window label is an ordinary identity dimension.
    combined = pd.concat([o.pop("frame") for o in outcomes], ignore_index=True)
    _log_memory(f"after concat ({len(combined)} rows)")
    weight_col = "model_weight" if model_weights is not None else None
    stats = pooled_statistics(
        combined,
        sample_dims=cfg.stats.sample_dims,
        value_col=cfg.data.value_col,
        quantiles=cfg.stats.quantiles,
        include_mean=cfg.stats.include_mean,
        weight_col=weight_col,
        include_n_members=cfg.stats.include_n_members,
        model_dims=cfg.stats.model_dims,
        quantile_method=cfg.stats.quantile_method,
        summation=cfg.stats.summation,
    )
    # Passthrough leaves dictionary-encode their region and window
    # columns for the pooled frame (see _process_leaf); the statistics
    # file goes out as plain strings either way, matching the schema of
    # every aggregated product.
    for col in stats.columns:
        if isinstance(stats[col].dtype, pd.CategoricalDtype):
            stats[col] = stats[col].astype(str)
    targets = None
    if artifact is not None:
        targets = _target_coverage(
            stats,
            list(artifact.schema.id_fields),
            common,
            [o["target_coverage"] for o in outcomes],
        )
    stats = _ordered(stats, cfg)
    _log_memory("after pooled statistics")

    out_root = Path(cfg.output.dir)
    out_root.mkdir(parents=True, exist_ok=True)
    _write_parquet(stats, plan.stats_path)
    reduced_path = None
    if cfg.output.write_reduced:
        reduced_path = out_root / f"{cfg.output.stem}.reduced.parquet"
        # sorted for the file only, after the statistics: what was
        # pooled, and in what order, is as it was
        _ordered(combined, cfg).to_parquet(reduced_path, index=False)
    _log_memory("after writes")
    # the leaves in the plan's order, whatever order they finished in, so
    # that two runs of one config list them alike
    place = {leaf.values: i for i, leaf in enumerate(plan.leaves)}
    in_plan = sorted(outcomes, key=lambda o: place[tuple(o["leaf"])])
    partial = partial_record(o.pop("partial_windows") for o in in_plan)
    if plan.leaves_manifest_path is not None:
        # the leaves manifest holds each leaf's record, and this run
        # keeps what it alone knows of each
        of_leaves = {
            "leaf_runs": [
                {
                    "leaf": o["leaf"],
                    "rows_reduced": o["rows_reduced"],
                    "worker_peak_gb": o["worker_peak_gb"],
                }
                for o in in_plan
            ],
            **_two_hashes(plan.leaves_manifest_path),
        }
    else:
        for o in outcomes:
            written = o.pop("output_file", None)
            if written is not None:
                o["output"] = {
                    "file": Path(o["output"]).relative_to(out_root).as_posix(),
                    **written,
                }
        of_leaves = {"leaves": in_plan}
    made = _statistics_identity(
        {
            "aggregation_digest": leaf_format.canonical_digest(identity),
            "leaves": _leaves_digest(plan),
        },
        cfg.stats,
        model_weights,
        None,
    )
    manifest = {
        "manifest_version": STATISTICS_MANIFEST_VERSION,
        **of_leaves,
        "n_leaves": len(outcomes),
        "stage": stage,
        "statistics": file_record(plan.stats_path, out_root),
        **_made_by(cfg, identity),
        "statistics_identity": made,
        "statistics_digest": leaf_format.canonical_digest(made),
        "partial_windows": partial,
        "leaves_manifest": _from_folder(plan.leaves_manifest_path, out_root),
        "artifact_sha256": artifact_sha256,
        "weight": cfg.weights.weight if cfg.weights is not None else None,
        "spatial_aggregation": (
            "weighted"
            if cfg.weights is not None
            else "none: passthrough per source region"
        ),
        "kind": cfg.data.kind,
        "data_version": cfg.data.version,
        "artifact_source_version": (
            artifact.source_version if artifact is not None else None
        ),
        "artifact_regions_version": (
            artifact.regions_version if artifact is not None else None
        ),
        "sample_dims": cfg.stats.sample_dims,
        "windows": [_window_label(lo, hi) for lo, hi in cfg.stats.windows],
        "quantiles": cfg.stats.quantiles,
        "quantile_method": cfg.stats.quantile_method,
        "plain_median": _PLAIN_MEDIAN_MEANING,
        "summation": cfg.stats.summation,
        "time_reduction": cfg.stats.time_reduction,
        "years": None,
        "warming_levels": None,
        "target_coverage": targets,
        "reduced": file_record(reduced_path, out_root) if reduced_path else None,
        "model_weights": cfg.stats.model_weights,
        "model_weight_level": cfg.stats.model_weight_level,
        "model_weight_names": cfg.stats.model_weight_names,
        "model_dims": cfg.stats.model_dims,
        **({"level_coords": cfg.data.level_coords} if cfg.data.level_coords else {}),
        **(
            {"axis_values": cfg.data.axis_values}
            if cfg.data.axis_values is not None
            else {}
        ),
        **(
            {"dropped_labels": cfg.data.dropped_labels}
            if cfg.data.dropped_labels is not None
            else {}
        ),
        "model_weights_record": _model_weights_record(
            cfg, model_weights, [o["leaf"] for o in outcomes]
        ),
        "subtract_filename": cfg.tree.subtract_filename,
        **({"units": units} if units is not None else {}),
        **_declared(cfg.data.units),
        **_store_record(cfg, [store.record for store in plan.stores]),
        "excluded_leaves": [list(c) for c in cfg.tree.exclude],
        "aggregate_threads": aggregate_threads,
        "package_versions": collect_package_versions(),
        **({"joins": _with_missing(join_records, outcomes)} if join_records else {}),
        **({"steps": _with_bounded(_steps_record(cfg), outcomes)} if cfg.step else {}),
    }
    leaf_format.write_document(plan.manifest_path, manifest, cfg.roots)

    return PipelineResult(
        stats=stats,
        leaf_reports=outcomes,
        paths={
            "statistics": str(plan.stats_path),
            "manifest": str(plan.manifest_path),
            **(
                {"leaves_manifest": str(plan.leaves_manifest_path)}
                if plan.leaves_manifest_path is not None
                else {}
            ),
        },
    )


def _two_hashes(path: Optional[Path]) -> dict:
    """How a statistics manifest names the leaves manifest at ``path``
    beside where it is: the SHA256 of its file, and the
    `content_sha256` of what it says, from one read. Both are None for
    no leaves manifest."""
    if path is None:
        return {"leaves_manifest_sha256": None, "leaves_manifest_content_sha256": None}
    raw = Path(path).read_bytes()
    return {
        "leaves_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "leaves_manifest_content_sha256": leaf_format.content_sha256(json.loads(raw)),
    }


def _from_folder(path: Optional[Path], folder: Path) -> Optional[str]:
    """A file the run wrote, as a document in ``folder`` names it, by
    its path from that folder. None for no file."""
    return None if path is None else Path(path).relative_to(folder).as_posix()


def _accepted(weights: Optional[PipelineWeightsRef]) -> dict:
    """What a manifest records of the partial coverage a config accepts
    of its weights table, by its ``weights``, and nothing where it
    declares none. What the table itself records is in the table's own
    manifest, which the run's manifest names by its hash."""
    declared = weights.partial_coverage if weights is not None else None
    if declared is None:
        return {}
    return {"partial_coverage_accepted": declared.model_dump()}


def _paths(cfg: MonteCarloPipelineConfig) -> dict:
    """Where the weights and the tree were, recorded and never compared,
    and the column the mass balance groups by, which gives each leaf's
    mass balance record its meaning."""
    return {
        "paths": {
            **(
                {"weights_dir": cfg.weights.dir, "weights_stem": cfg.weights.stem}
                if cfg.weights is not None
                else {}
            ),
            "tree_root": cfg.tree.root,
        },
        "group_col": cfg.data.group_col,
    }


def _made_by(cfg: MonteCarloPipelineConfig, identity: dict) -> dict:
    """What a statistics manifest says made the leaves, the identity with
    its hash, and where the run read from."""
    return {
        "aggregation": identity,
        "aggregation_digest": leaf_format.canonical_digest(identity),
        **_paths(cfg),
        **_accepted(cfg.weights),
    }


def _leaves_digest(plan: PipelinePlan) -> str:
    """The hash of the leaves a run pools, in the order it pools them."""
    return leaf_format.canonical_digest([list(leaf.values) for leaf in plan.leaves])


def _statistics_identity(
    made_by: dict, stats: StatsConfig, model_weights, warming
) -> dict:
    """What made a statistics file, as the hashes ``made_by`` gives of
    what it was taken from, with the statistics settings and the hashes
    of the files they name. The settings come from their own model, so a
    setting added to it is in this with nothing to list."""
    return {
        **made_by,
        "stats": stats.identity(),
        **(
            {"model_weights_sha256": model_weights.sha256}
            if model_weights is not None
            else {}
        ),
        **({"gmst_sha256": warming.table.sha256} if warming is not None else {}),
    }


def _store_record(cfg: MonteCarloPipelineConfig, stores) -> dict:
    """What a statistics manifest of a store run records of its stores,
    and nothing in a file run. ``stores`` are the records the dry run
    made, or those a leaves manifest holds."""
    if cfg.tree.store is None:
        return {}
    return {
        "store": cfg.tree.store,
        "subtract_col": cfg.data.subtract_col,
        # only a run that adds a variable says so, so that every other
        # run's record is what it was
        **_set(add_col=cfg.data.add_col),
        "stores": stores,
    }


def _leaf_targets(report, without_basis: int) -> dict:
    """What `apply_weights` reported of one leaf's targets, as plain
    values, those it leaves out, and how many of the rest have no basis
    in any year of the leaf. No share is kept, since each statistic
    takes its share from the rows of its window."""
    return {
        "basis": report.basis,
        "left_out": {
            reason: [list(key) for key in ids]
            for reason, ids in report.left_out.items()
        },
        "n_without_basis": without_basis,
        "by_weight": [list(key) for key in report.by_weight],
    }


def _without_basis(frame: pd.DataFrame, id_fields: list[str]) -> int:
    """How many targets of a leaf's rows have no basis behind any of
    them, a share of zero or none in every year. That holds whatever
    the windows, so the aggregate can say it."""
    largest = frame.groupby(id_fields, sort=False, observed=True)[SHARE_COLUMN].max()
    return int((largest.fillna(0.0) <= 0.0).sum())


# The kinds of line the leaves keep, each with the manifest field that
# holds them all and what the lines beyond the most common are said to
# do, in the order an application gives them.
_KINDS_SAID = {
    "sources": ("coverage", "skip source units"),
    "targets": ("target_coverage", "leave out targets or rest on part of them"),
}
# The ways the leaves differ, in one kind, that are said one by one.
_LINES_SAID = 3


def _say_once(outcomes: list[dict]) -> None:
    """Log once each line the leaves kept about the source units they
    skip and their targets, the most common of a kind first, with how
    many leaves give it, and take the lines off the outcomes."""
    per_leaf = [set(o.pop("said", None) or ()) for o in outcomes]
    counts = Counter(said for lines in per_leaf for said in lines)
    for kind, (listed_in, other) in _KINDS_SAID.items():
        ranked = sorted(
            ((line, n) for (k, line), n in counts.items() if k == kind),
            key=lambda item: (-item[1], item[0]),
        )
        for line, n in ranked[:_LINES_SAID]:
            logger.warning(
                "%d of %d leaves: %s; see %s in the manifest",
                n,
                len(outcomes),
                line,
                listed_in,
            )
        rest = {(kind, line) for line, _ in ranked[_LINES_SAID:]}
        if rest:
            logger.warning(
                "%d of %d leaves: %s in %d other ways; see %s in the manifest",
                sum(1 for lines in per_leaf if lines & rest),
                len(outcomes),
                other,
                len(rest),
                listed_in,
            )


def _declared(units: Optional[str]) -> dict:
    """``units``, a config's declaration of the table's units, as a
    manifest holds it, or nothing where there is none."""
    return {"declared_units": units} if units is not None else {}


def declared_units(declared: Optional[str], document: dict) -> dict:
    """What a statistics manifest holds of the table's units beside those
    the files state: ``declared``, a reduce's ``data.units`` or a
    regroup's ``regroup.units``, or else the units the leaves of
    ``document`` were aggregated under. Raises where both are given and
    differ, since a table has one unit."""
    theirs = document.get("declared_units")
    if declared is not None and theirs is not None and declared != theirs:
        raise ValueError(
            f"the config declares the table's units {declared!r}, and the "
            f"leaves were aggregated under {theirs!r}. A table has one unit: "
            f"declare the leaves' or none."
        )
    return _declared(declared if declared is not None else theirs)


def _units_stated(outcomes: list[dict]) -> Optional[dict]:
    """The distinct units the leaves state, by variable, sorted with None
    last, taken off the outcomes, or None where no leaf compared units.
    A leaf's two files state one unit or the run is refused, so each
    leaf adds one, and more than one means leaves in different units."""
    stated: dict[str, set] = {}
    for outcome in outcomes:
        for variable, unit in (outcome.pop("units", None) or {}).items():
            stated.setdefault(variable, set()).add(unit)
    if not stated:
        return None
    return {
        variable: sorted(units, key=lambda u: (u is None, u or ""))
        for variable, units in stated.items()
    }


def _split_targets(outcomes: list[dict]) -> Optional[dict]:
    """The targets every leaf leaves out, by reason, with the basis the
    shares are taken against and the targets any leaf measured by their
    weights, or None if no leaf was weighted. Each outcome's
    ``target_coverage`` is rewritten in place to the targets it leaves
    out that not every leaf does."""
    reports = [
        o["target_coverage"] for o in outcomes if o.get("target_coverage") is not None
    ]
    if not reports:
        return None
    reasons = list(reports[0]["left_out"])
    every = {
        reason: set.intersection(
            *({tuple(key) for key in report["left_out"][reason]} for report in reports)
        )
        for reason in reasons
    }
    for outcome in outcomes:
        report = outcome.get("target_coverage")
        if report is None:
            continue
        outcome["target_coverage"] = {
            "left_out": {
                reason: [
                    list(key)
                    for key in sorted(
                        {tuple(k) for k in report["left_out"][reason]} - every[reason]
                    )
                ]
                for reason in reasons
            },
            "n_without_basis": report["n_without_basis"],
        }
    # a target's basis is the weights', so a leaf with its data measures
    # it as every other such leaf does
    measured = {tuple(key) for report in reports for key in report["by_weight"]}
    return {
        "basis": reports[0]["basis"],
        "left_out": {
            reason: [list(key) for key in sorted(every[reason])] for reason in reasons
        },
        "measured_by_weights": [list(key) for key in sorted(measured)],
    }


def _target_coverage(
    stats: pd.DataFrame, id_fields: list[str], common: dict, leaves: list[dict]
) -> dict:
    """What the manifest says of the targets. Those left out of every
    pooled leaf, by reason, those a statistic rests on part of, each
    with the smallest share of its statistics, taken from the statistics'
    own column, and those measured by their weights, whose share is one
    of their weights. A target that no statistic has a member behind
    rests on nothing that is measured, and is listed with None."""
    left_out = {}
    for reason, ids in common["left_out"].items():
        extra = [{tuple(key) for key in leaf["left_out"][reason]} for leaf in leaves]
        keys = {tuple(key) for key in ids} | (
            set.intersection(*extra) if extra else set()
        )
        left_out[reason] = {
            "count": len(keys),
            "ids": [list(key) for key in sorted(keys)],
        }
    smallest = stats.groupby(id_fields, sort=False, observed=True, dropna=False)[
        SHARE_COLUMN
    ].min()
    # below 1, or no share at all
    smallest = smallest[~(smallest >= 1.0)]
    partial = sorted(
        (
            tuple(_plain(v) for v in (key if isinstance(key, tuple) else (key,))),
            None if np.isnan(share) else float(share),
        )
        for key, share in smallest.items()
    )
    measured = common["measured_by_weights"]
    return {
        "basis": common["basis"],
        "left_out": left_out,
        "measured_by_weights": {"count": len(measured), "ids": measured},
        "partial": {
            "count": len(partial),
            "smallest": min(
                (share for _, share in partial if share is not None), default=None
            ),
            "targets": [list(key) + [share] for key, share in partial],
        },
    }


def _plain(value):
    """A numpy scalar as the Python value JSON writes."""
    return value.item() if isinstance(value, np.generic) else value


def _model_dims(
    cfg: MonteCarloPipelineConfig, reasons: list[str], warming
) -> list[str]:
    """The columns the climate models are counted over, none if the
    statistics carry no counts. Raises if they carry them for ``reasons``
    and the config names none."""
    if not (cfg.stats.include_n_members or reasons or warming is not None):
        return []
    if cfg.stats.model_dims is None:
        raise ValueError(
            f"the statistics carry their counts ({'; '.join(reasons)}), and "
            f"they are of the samples and of the climate models behind each "
            f"statistic, so stats.model_dims has to name the sample "
            f'dimensions of the climate model, such as ["gcm"]'
        )
    return list(cfg.stats.model_dims)


def _model_weights(cfg: MonteCarloPipelineConfig) -> Optional[ModelWeights]:
    """The model weights table, read once, or None if the config has
    none. Raises if a declared value of the weight level has no row, or
    if a row whose weight is not zero is taken by none of the values the
    leaves of the run hold, those `tree.exclude` leaves out every leaf of
    taking no row."""
    if cfg.stats.model_weights is None:
        return None
    # The file is read here and nowhere else. The workers get these
    # rows, so a file edited during the run cannot give different
    # leaves different weights.
    model_weights = read_model_weights(
        cfg.stats.model_weights, table_names=cfg.stats.model_weight_names
    )
    # fail before the run, not after it: every declared value of the
    # weight level must have a row in the table, and one of its own, and
    # the values the run's leaves hold must take every row that carries
    # weight, so a model whose every leaf is excluded takes none
    level = cfg.stats.model_weight_level
    model_weights.check(cfg.tree.expect[level])
    at = cfg.tree.levels.index(level)
    held = {
        leaf[at]
        for leaf in declared_leaves(cfg.tree.levels, cfg.tree.expect, cfg.tree.exclude)
    }
    model_weights.check_whole([m for m in cfg.tree.expect[level] if m in held])
    return model_weights


def _model_weights_record(
    cfg: MonteCarloPipelineConfig,
    model_weights: Optional[ModelWeights],
    leaves: list[list[str]],
) -> Optional[dict]:
    """The manifest record of the model weights, taken from the members
    of the pooled leaves and not from the values the config declares.
    None without model weights."""
    if model_weights is None:
        return None
    level = cfg.tree.levels.index(cfg.stats.model_weight_level)
    return model_weights.record(values[level] for values in leaves)


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write under a temporary name, then rename, so a file under
    ``path`` is always whole."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _check_stage(cfg: MonteCarloPipelineConfig, stage: str) -> None:
    if stage not in ("all", "aggregate", "reduce"):
        raise ValueError(
            f"unknown stage {stage!r}; expected 'all', 'aggregate' or 'reduce'"
        )
    if (
        cfg.stats.time_reduction != "window_mean"
        and stage != "aggregate"
        and cfg.output.write_reduced
    ):
        raise ValueError(
            f"stats.time_reduction = {cfg.stats.time_reduction!r} cannot "
            f"write the reduced file. Its rows are the leaves' own rows, one "
            f"block of targets at a time, and the leaf files already hold "
            f"them. Set output.write_reduced = false."
        )
    if (
        cfg.stats.warming_levels is not None
        and stage != "aggregate"
        and cfg.output.write_reduced
    ):
        raise ValueError(
            "[stats.warming_levels] cannot write the reduced file. Its "
            "statistics come from the leaf files, one block of targets at "
            "a time. Set output.write_reduced = false."
        )
    if stage == "reduce":
        if cfg.weights is None:
            raise ValueError(
                "stage 'reduce' needs [weights]. A passthrough run writes "
                "no leaves of the kind it reads."
            )
        if cfg.output.write_reduced:
            raise ValueError(
                "stage 'reduce' cannot write the reduced file. It pools one "
                "block of targets at a time, and the reduced file is sorted "
                "with the tree levels ahead of the target. Set "
                "output.write_reduced = false, or use stage 'all'."
            )
    if stage == "all" and _from_leaf_files(cfg) and not cfg.output.write_leaves:
        raise ValueError(
            f"{_from_leaf_files(cfg)[0]} takes the statistics from the leaf "
            f"files, so stage 'all' needs output.write_leaves = true"
        )
    if stage == "aggregate":
        if cfg.weights is None:
            raise ValueError(
                "stage 'aggregate' needs [weights]. A passthrough run "
                "aggregates nothing, so its leaves are the source tree."
            )
        if not cfg.output.write_leaves:
            raise ValueError(
                "stage 'aggregate' writes the leaf files and nothing else, "
                "so it needs output.write_leaves = true"
            )


def _computed_with(cfg: MonteCarloPipelineConfig) -> frozenset[str]:
    """The joins a use computes with, which have to hold numbers."""
    computing = {st.by for st in cfg.step if st.op in COMPUTING}
    return frozenset({cfg.data.denominator_col, *computing}) & {
        j.name for j in cfg.join
    }


def _joins_checked(
    cfg: MonteCarloPipelineConfig,
    plan: PipelinePlan,
    artifact: Optional[WeightsArtifact],
) -> tuple[list[dict], list[JoinTable]]:
    """The record of each join and its table, checked against what the
    run declares, its source units, the years its statistics take and
    the level values of its leaves."""
    numeric = _computed_with(cfg)
    tables = [load_table(j, numeric=j.name in numeric) for j in cfg.join]
    known = {}
    if artifact is not None:
        source_keys = list(artifact.schema.source_units.key_columns)
        # a key of several columns is checked leaf by leaf, since its
        # columns one by one would ask for every combination
        if len(source_keys) == 1:
            known[source_keys[0]] = pd.Series(artifact.frame[source_keys[0]].unique())
    years = sorted(
        {
            year
            for lo, hi in _windows(cfg)
            for year in range(math.ceil(lo), math.floor(hi) + 1)
        }
    )
    level_rows = pd.DataFrame(
        [leaf.labels(cfg.tree.levels) for leaf in plan.leaves],
        columns=cfg.tree.levels,
    )
    records = check_up_front(tables, known, cfg.stats.time_col, years, level_rows)
    return records, tables


def _join_notes(records: list[dict]) -> list[str]:
    """One line a join for the dry run."""
    lines = []
    for record in records:
        unmatched = ", ".join(
            f"{column} {entry['count']}"
            for column, entry in record["unmatched"].items()
        )
        lacking = record["lacking"]
        reduced = (
            f" reduced by {record['reduce']['by']} over {record['reduce']['over']} "
            f"from {record['reduced_from']} rows"
            if record.get("reduce")
            else ""
        )
        lines.append(
            f"join {record['name']}: {record['rows']} rows of {record['path']}"
            f"{reduced}, "
            f"values that match nothing: {unmatched or 'none checked'}, rows the "
            f"run declares and the table lacks: "
            + (str(lacking["count"]) if lacking is not None else "checked leaf by leaf")
        )
    return lines


def _steps_record(cfg: MonteCarloPipelineConfig) -> list[dict]:
    """The steps as the run takes them, each with its place in the list."""
    return [{"place": i, **st.identity()} for i, st in enumerate(cfg.step, 1)]


def _with_bounded(records: list[dict], reports: list[dict]) -> list[dict]:
    """``records`` with, for each "min" step, the cells whose value its
    bound took, over the leaves, and how many leaves had such cells, and
    for each recentre with ``skip_zero`` the groups it spared that lacked
    a year of the window, over the leaves, and how many leaves had such
    groups."""
    out = []
    for record in records:
        if record["op"] == "min":
            counts = [
                r.get("bounded", {}).get(str(record["place"]), 0) for r in reports
            ]
            out.append(
                {
                    **record,
                    "bounded": {
                        "cells": int(sum(counts)),
                        "leaves": sum(1 for c in counts if c),
                    },
                }
            )
        elif record.get("skip_zero") is not None:
            counts = [
                r.get("skipped", {}).get(str(record["place"]), 0) for r in reports
            ]
            out.append(
                {
                    **record,
                    "skipped": {
                        "groups": int(sum(counts)),
                        "leaves": sum(1 for c in counts if c),
                    },
                }
            )
        else:
            out.append(record)
    return out


def _partial_named(leaf, partial: dict) -> tuple[int, list]:
    """How many groups of a leaf's rows cover one of the windows in part,
    and the first of them, each with its leaf, its window, where it is
    and the years it has a value in. They have no value in that
    window."""
    count, named = 0, []
    for (lo, hi), found in partial.items():
        count += len(found.groups)
        for row in found.groups.head(PARTIAL_NAMED - len(named)).to_dict("records"):
            years = int(row.pop("years"))
            named.append(
                {
                    "leaf": "/".join(leaf.values),
                    "window": _window_label(lo, hi),
                    "at": {k: _plain(v) for k, v in row.items()},
                    "years": years,
                    "of": window_years(lo, hi),
                }
            )
    return count, named


def _step_notes(cfg: MonteCarloPipelineConfig) -> list[str]:
    """One line a step for the dry run, in the order the pass takes them."""
    lines = []
    for i, step in enumerate(cfg.step, 1):
        if step.by is not None:
            operand = f" by {step.by}"
        elif step.constant is not None:
            operand = f" {step.constant:g}"
        elif step.window is not None:
            operand = f" over {step.window[0]}-{step.window[1]}"
            if step.skip_zero is not None:
                operand += f", a group with {step.skip_zero} zero in every row spared"
        else:
            operand = ""
        lines.append(f"step {i} at {step.at}: {step.op}{operand}")
    return lines


def _add_counts(into: dict, counts: dict) -> None:
    for key, n in counts.items():
        into[key] = into.get(key, 0) + n


def _with_missing(records: list[dict], reports: list[dict]) -> list[dict]:
    """``records`` with the rows each join found no value for, over the
    leaves, and how many leaves had such rows."""
    out = []
    for record in records:
        counts = [r.get("join_missing", {}).get(record["name"], 0) for r in reports]
        out.append(
            {
                **record,
                "missing": {
                    "rows": int(sum(counts)),
                    "leaves": sum(1 for c in counts if c),
                },
            }
        )
    return out


def _check_extras(cfg: MonteCarloPipelineConfig, stage: str) -> None:
    """Raise if the run needs a package of an extra that the environment
    does not have, before the tree is walked. NetCDF leaves need xarray
    and zarr stores xarray and zarr, in the stages that read them, which
    "reduce" does not. Weights at a gs:// prefix need gcsfs in every
    stage."""
    if cfg.data.format == "netcdf" and stage != "reduce":
        from cil_regionalization.netcdf_io import _import_xarray

        try:
            _import_xarray()
        except ImportError as error:
            raise ImportError(
                "data.format = 'netcdf' needs xarray, which the [netcdf] extra "
                "installs and this environment does not have. Install "
                "cil_regionalization[netcdf] before the run."
            ) from error
    if cfg.data.format == "zarr" and stage != "reduce":
        from cil_regionalization.netcdf_io import _import_xarray

        try:
            _import_xarray()
            import zarr  # noqa: F401
        except ImportError as error:
            raise ImportError(
                "data.format = 'zarr' needs xarray and zarr, which the [zarr] "
                "extra installs and this environment does not have. Install "
                "cil_regionalization[zarr] before the run."
            ) from error
    netcdf = [j.name for j in cfg.join if j.format == "netcdf"]
    if netcdf and stage != "reduce":
        from cil_regionalization.netcdf_io import _import_xarray

        try:
            _import_xarray()
        except ImportError as error:
            raise ImportError(
                f"joins {netcdf} read NetCDF tables with xarray, which the "
                f"[netcdf] extra installs and this environment does not "
                f"have. Install cil_regionalization[netcdf] before the run."
            ) from error
    if cfg.weights is not None and cfg.weights.dir.startswith("gs://"):
        try:
            import gcsfs  # noqa: F401
        except ImportError as error:
            raise ImportError(
                f"weights.dir {cfg.weights.dir} is read with gcsfs, which the "
                f"[bigquery] extra installs and this environment does not "
                f"have. Install cil_regionalization[bigquery] before the run."
            ) from error


def _artifact_sha256(weights_dir: str, stem: str) -> dict[str, str]:
    """SHA256 of the two files of a weights artifact."""
    base = str(weights_dir).rstrip("/")
    return {
        "table": hashlib.sha256(_read_bytes(f"{base}/{stem}.parquet")).hexdigest(),
        "manifest": hashlib.sha256(
            _read_bytes(f"{base}/{stem}.manifest.json")
        ).hexdigest(),
    }


def _recorded_partial_coverage(weights: PipelineWeightsRef) -> Optional[dict]:
    """The table's own record of the source units its targets hold in
    part, read from the manifest of the table ``weights`` names. None
    where the manifest is not there, which the run meets when it loads
    the table."""
    path = Path(weights.dir) / f"{weights.stem}.manifest.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get("partial_coverage")


def _partial_coverage_accepted(
    weights: Optional[PipelineWeightsRef], record: Optional[dict]
) -> bool:
    """Whether the weights are applied to a table that records source
    units its targets hold in part, which is so where ``record``, the
    table's own, names some and ``weights.partial_coverage`` accepts as
    many and as small a share. Raises where the table records some and
    the config declares nothing, fewer, or a larger smallest share. A
    table that records none is applied as it is, whatever the config
    declares. A Monte Carlo run and a delta run decide it here alike."""
    count = (record or {}).get("count", 0)
    if not count:
        return False
    units = record.get("units", [])
    worst = min(units, key=lambda unit: unit["coverage_ratio"], default=None)
    smallest = worst["coverage_ratio"] if worst is not None else None
    named = (
        ""
        if worst is None
        else ", the smallest "
        + f"{smallest:.6g} of "
        + json.dumps({k: v for k, v in worst.items() if k != "coverage_ratio"})
    )
    found = (
        f"the weights table records {count} source units that its targets hold "
        f"in part, below {record.get('threshold')} of their own area{named}"
    )
    declared = weights.partial_coverage if weights is not None else None
    if declared is None:
        floor = math.floor((smallest or 0.0) * 1000) / 1000
        raise ValueError(
            f"{found}. Their weights sum to one over the part the targets hold, "
            f"so the whole value of such a unit goes to the targets it meets. "
            f"Once it is known where those units lie, declare what the run "
            f"accepts under [weights.partial_coverage], as count = {count} and "
            f"smallest = {floor:g}."
        )
    if count > declared.count:
        raise ValueError(
            f"{found}, and weights.partial_coverage.count accepts "
            f"{declared.count}. The table is not the one the declaration was "
            f"made for."
        )
    if smallest is not None and smallest < declared.smallest:
        raise ValueError(
            f"{found}, and weights.partial_coverage.smallest accepts "
            f"{declared.smallest:g}. The table is not the one the declaration "
            f"was made for."
        )
    return True


def _load_artifact(
    weights_dir: str, stem: str
) -> tuple[WeightsArtifact, dict[str, str]]:
    """The artifact and the SHA256 of its two files, each the hash of
    the bytes that were parsed."""
    return _load_hashed(WeightsArtifact, weights_dir, stem)


def _aggregation_identity(
    cfg: MonteCarloPipelineConfig,
    artifact: WeightsArtifact,
    sha256: dict,
    join_tables: Sequence[JoinTable] = (),
) -> dict:
    """What decides the content of an aggregated leaf, apart from the
    leaf itself. It holds the hashes of the weights artifact and of the
    join tables, and no path. A run without weights passes ``artifact``
    None and its identity has no artifact key."""
    # A path says where something was, and the hashes say what it was.
    return {
        **_config_identity(cfg),
        **(
            {
                "artifact": {
                    **_set(
                        source_version=artifact.source_version,
                        regions_version=artifact.regions_version,
                    ),
                    "sha256": sha256,
                }
            }
            if artifact is not None
            else {}
        ),
        **(
            {
                "join_tables": [
                    {"name": t.config.name, "sha256": t.sha256} for t in join_tables
                ]
            }
            if join_tables
            else {}
        ),
    }


# Keys of the identity only a run that uses them has, so that the
# identity of every other run is what it was.
_OPTIONAL_IDENTITY = (
    "joins",
    "steps",
    "store",
    "subtract_col",
    "add_col",
    "denominator_col",
    "region_dim",
    "region_labels",
    "filename",
    "subtract_filename",
    "weight",
    "region_col",
    "level_coords",
    "axis_values",
    "dropped_labels",
)


def _set(**values) -> dict:
    """``values`` without those that are None, so a key a config leaves
    unset is not written. A reduce's check cannot tell None from an
    absent key."""
    return {key: value for key, value in values.items() if value is not None}


def _config_identity(cfg: MonteCarloPipelineConfig) -> dict:
    """The part of the identity that the config alone says. It covers
    what decides what the output says, a name in it included, so it
    holds stats.time_col, which the aggregate reads, and the NetCDF
    declarations, which decide which columns a leaf holds. A key the
    config leaves unset is not in it."""
    return {
        **({"weight": cfg.weights.weight} if cfg.weights is not None else {}),
        "kind": cfg.data.kind,
        "data_version": cfg.data.version,
        "data_format": cfg.data.format,
        "value_col": cfg.data.value_col,
        "policies": cfg.policies.model_dump(),
        "levels": list(cfg.tree.levels),
        "time_col": cfg.stats.time_col,
        **_set(
            denominator_col=cfg.data.denominator_col,
            region_dim=cfg.data.region_dim,
            region_labels=cfg.data.region_labels,
            filename=cfg.tree.filename,
            subtract_filename=cfg.tree.subtract_filename,
            # where a run without weights puts the region, by name
            region_col=cfg.data.region_col,
            # a coordinate, axis or label left undeclared is a column
            axis_values=cfg.data.axis_values,
            dropped_labels=cfg.data.dropped_labels,
        ),
        **({"level_coords": cfg.data.level_coords} if cfg.data.level_coords else {}),
        **({"joins": [_set(**j.identity()) for j in cfg.join]} if cfg.join else {}),
        **({"steps": [_set(**st.identity()) for st in cfg.step]} if cfg.step else {}),
        **(
            {
                # what a level selects along decides what is read
                "store": {"path": cfg.tree.store, "coords": _store_coords(cfg)},
                **_set(subtract_col=cfg.data.subtract_col, add_col=cfg.data.add_col),
            }
            if cfg.tree.store is not None
            else {}
        ),
    }


def _store_coords(cfg: MonteCarloPipelineConfig) -> dict[str, str]:
    """The coordinate each level that does not pick the store selects
    along, by level."""
    picks = _store_levels(cfg.tree.store)
    coords = cfg.data.level_coords or {}
    return {
        level: coords.get(level, level)
        for level in cfg.tree.levels
        if level not in picks
    }


def _claimed_elsewhere(leaves_dir: Path, own: Path, files: list[str]) -> None:
    """Raise if the leaves manifest of another output stem in the
    directory lists one of ``files``, whether it is complete or not."""
    for other in sorted(leaves_dir.glob("*.leaves.manifest.json")):
        if other == own:
            continue
        document = json.loads(other.read_text())
        taken = sorted({entry["file"] for entry in document["leaves"]} & set(files))
        if taken:
            raise ValueError(
                f"{len(taken)} leaf files this run would write belong to the "
                f"leaves of output stem {document['stem']!r} (first: "
                f"{taken[0]}, listed in {other}). Two stems share a "
                f"directory only when their leaves differ. Use another "
                f"output.dir, or that output.stem to write them again."
            )


def _leaves_start(
    cfg: MonteCarloPipelineConfig,
    plan: PipelinePlan,
    targets: leaf_format.TargetTable,
    identity: dict,
    threads: dict,
    join_records: Sequence[dict] = (),
) -> dict:
    """The leaves manifest of this stem as `_begin_leaves` writes it,
    marked incomplete, listing the leaf files the run is about to
    write."""
    leaves_dir = plan.leaves_manifest_path.parent
    return {
        "complete": False,
        "format_version": leaf_format.FORMAT_VERSION,
        "manifest_version": leaf_format.MANIFEST_VERSION,
        "stem": _leaves_stem(cfg),
        "targets_per_group": leaf_format.TARGETS_PER_GROUP,
        "targets": {
            "file": targets.filename,
            "digest": targets.digest,
            "n_targets": len(targets),
            "id_fields": list(targets.id_fields),
        },
        "aggregation": identity,
        "aggregation_digest": leaf_format.canonical_digest(identity),
        **_declared(cfg.data.units),
        "aggregate_threads": threads,
        **({"joins": list(join_records)} if join_records else {}),
        **({"level_coords": cfg.data.level_coords} if cfg.data.level_coords else {}),
        **(
            {"axis_values": cfg.data.axis_values}
            if cfg.data.axis_values is not None
            else {}
        ),
        **(
            {"dropped_labels": cfg.data.dropped_labels}
            if cfg.data.dropped_labels is not None
            else {}
        ),
        **({"steps": _steps_record(cfg)} if cfg.step else {}),
        **({"stores": [store.record for store in plan.stores]} if plan.stores else {}),
        # recorded, and never compared
        **_paths(cfg),
        **_accepted(cfg.weights),
        "leaves": [
            {
                "leaf": list(leaf.values),
                "file": leaf.output_path.relative_to(leaves_dir).as_posix(),
            }
            for leaf in plan.leaves
        ],
    }


def _begin_leaves(
    plan: PipelinePlan, document: dict, targets: leaf_format.TargetTable, roots: dict
) -> dict:
    """Write the target table and ``document``, the leaves manifest of
    this stem as `_leaves_start` gives it, and return it. It lists the
    leaf files the run is about to write, so that no run under another
    stem writes over them, even if this one is killed."""
    path = plan.leaves_manifest_path
    leaves_dir = path.parent
    files = [entry["file"] for entry in document["leaves"]]
    if leaves_dir.exists():
        _claimed_elsewhere(leaves_dir, path, files)
    leaves_dir.mkdir(parents=True, exist_ok=True)
    targets.write(leaves_dir)
    leaf_format.write_document(path, document, roots)
    try:
        # a run under another stem may have started in between
        _claimed_elsewhere(leaves_dir, path, files)
    except ValueError:
        path.unlink(missing_ok=True)
        raise
    return document


def _finish_leaves(
    plan: PipelinePlan,
    document: dict,
    outcomes: list[dict],
    files: dict,
    common: Optional[dict],
    units: Optional[dict] = None,
    *,
    roots: dict,
) -> None:
    """Write the leaves manifest again, complete, as `_complete_leaves`
    gives it."""
    leaf_format.write_document(
        plan.leaves_manifest_path,
        _complete_leaves(plan, document, outcomes, files, common, units),
        roots,
    )


def _complete_leaves(
    plan: PipelinePlan,
    document: dict,
    outcomes: list[dict],
    files: dict,
    common: Optional[dict],
    units: Optional[dict] = None,
) -> dict:
    """The leaves manifest, complete, with the accounting of every leaf
    in plan order. ``common`` is what `_split_targets` found every leaf
    shares, ``outcomes`` hold what each adds, and ``units`` are those
    `_units_stated` found, written where not None."""
    by_leaf = {tuple(o["leaf"]): o for o in outcomes}
    schema = files[plan.leaves[0].values]["schema"]
    profiles: list[dict] = []
    rows_per_group = np.zeros(
        len(files[plan.leaves[0].values]["rows_per_group"]), dtype=np.int64
    )
    entries = []
    for leaf, claimed in zip(plan.leaves, document["leaves"]):
        written, outcome = files[leaf.values], by_leaf[leaf.values]
        rows_per_group += np.asarray(written["rows_per_group"], dtype=np.int64)
        if written["profile"] not in profiles:
            profiles.append(written["profile"])
        entries.append(
            {
                **claimed,
                "sources": [str(leaf.path)]
                + ([str(leaf.subtract_path)] if leaf.subtract_path else []),
                "rows_in": outcome["rows_in"],
                "rows_out": outcome["rows_out"],
                "rows_zero_denominator": outcome["rows_zero_denominator"],
                "coverage": outcome["coverage"],
                "target_coverage": outcome["target_coverage"],
                "mass_balance_rel_error": outcome["mass_balance_rel_error"],
                "size": written["size"],
                "sha256": written["sha256"],
                "profile": profiles.index(written["profile"]),
                **(
                    {"join_missing": outcome["join_missing"]}
                    if "join_missing" in outcome
                    else {}
                ),
                **({"bounded": outcome["bounded"]} if "bounded" in outcome else {}),
                **({"skipped": outcome["skipped"]} if "skipped" in outcome else {}),
                **(
                    {"task_leaves": outcome["task_leaves"]}
                    if "task_leaves" in outcome
                    else {}
                ),
            }
        )
    if "joins" in document:
        document = {**document, "joins": _with_missing(document["joins"], entries)}
    if "steps" in document:
        document = {**document, "steps": _with_bounded(document["steps"], entries)}
    return {
        **document,
        "complete": True,
        "target_coverage": common,
        **({"units": units} if units is not None else {}),
        "leaves": entries,
        "schema": schema,
        "rows_per_group": rows_per_group.tolist(),
        "profiles": profiles,
        "package_versions": collect_package_versions(),
    }


def _refused_run(
    cfg: MonteCarloPipelineConfig,
    plan: PipelinePlan,
    stage: str,
    leaves_document: Optional[dict],
    outcomes: list[dict],
    threads: dict,
    identity: dict,
) -> None:
    """Write the records of a run refused at a leaf, read them back, and
    raise with the message rendered from them. Each declared leaf's entry
    holds its outcome, aggregated, refused, failed or not read, and the
    leaves manifest stays incomplete. The statistics manifest is written
    at stage "all" although no statistics are, and holds the entries
    itself where the run writes no leaves manifest."""
    first = next(o for o in outcomes if o.get("refused") is not None)
    by_leaf = {tuple(o["leaf"]): o for o in outcomes}
    claimed = leaves_document["leaves"] if leaves_document is not None else None
    entries = []
    for i, leaf in enumerate(plan.leaves):
        outcome = by_leaf.get(leaf.values)
        entry = dict(claimed[i]) if claimed else {"leaf": list(leaf.values)}
        if outcome is None:
            entry["outcome"] = "not read"
        elif outcome.get("refused") is not None:
            entry.update(outcome="refused", refused=outcome["refused"])
        elif outcome["error"] is not None:
            entry.update(outcome="failed", error=outcome["error"])
        else:
            entry["outcome"] = "aggregated"
            written = outcome.get("leaf_file")
            if written is not None:
                entry.update(size=written["size"], sha256=written["sha256"])
        entries.append(entry)
    stores = [store.record for store in plan.stores]
    holder = None
    if leaves_document is not None:
        leaf_format.write_document(
            plan.leaves_manifest_path,
            {
                **leaves_document,
                "complete": False,
                "refused": first["refused"],
                "leaves": entries,
                "package_versions": collect_package_versions(),
            },
            cfg.roots,
        )
        holder = plan.leaves_manifest_path
    if stage != "aggregate":
        plan.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        leaf_format.write_document(
            plan.manifest_path,
            {
                "manifest_version": STATISTICS_MANIFEST_VERSION,
                "refused": first["refused"],
                "statistics": None,
                **_made_by(cfg, identity),
                "n_leaves": len(plan.leaves),
                "stage": stage,
                "leaves_manifest": _from_folder(holder, plan.manifest_path.parent),
                **_two_hashes(holder),
                **({"leaves": entries} if holder is None else {}),
                "weight": cfg.weights.weight,
                "kind": cfg.data.kind,
                "data_version": cfg.data.version,
                "subtract_filename": cfg.tree.subtract_filename,
                **_store_record(cfg, stores),
                "excluded_leaves": [list(c) for c in cfg.tree.exclude],
                "aggregate_threads": threads,
                "package_versions": collect_package_versions(),
            },
            cfg.roots,
        )
        holder = holder or plan.manifest_path
    # the message is the record's, as it was written
    document = json.loads(holder.read_text())
    raise ValueError(
        f"pipeline: the run is refused. "
        f"{_refusal_said(document['refused'], document.get('roots'))} Its "
        f"manifest, {holder}, records {_outcomes_said(document['leaves'])}, and "
        f"no statistics were written."
    )


def _refusal_said(record: dict, roots: Optional[dict] = None) -> str:
    """Why the run was refused at a leaf, from its ``refused`` record, and
    what to do. For a member with no values that is the cell of
    tree.exclude that leaves the leaf out, and how a cell with "*" leaves
    out the whole member. It says nothing of the member's other leaves,
    which the run has not read. For two files in two units it is to state
    one, since leaving out values that may be right is no remedy for a
    unit written two ways."""
    if record["refusal"] == 34:
        stated = (record["units"], record["subtract_units"])
        said = ["no unit" if u is None else repr(u) for u in stated]
        return (
            f"leaf {'/'.join(record['leaf'])}: {record['variable']} is in "
            f"{said[0]} in {shown(record['file'], roots)} and in {said[1]} in "
            f"{shown(record['subtract_file'], roots)}. A difference needs one "
            f"unit, and no "
            f"setting can treat two units as the same. Run it again once both "
            f"files state the same units."
        )
    years = f"{record['years']:,} year{'' if record['years'] == 1 else 's'}"
    where = (
        f"{record['variable']} in {shown(record['store'], roots)} is NaN in all "
        f"{record['cells']:,} cells, {record['regions']:,} regions in {years}"
    )
    if record["refusal"] == 18:
        why = f"{where}. A declared member holds values, and this one holds none."
    else:
        why = (
            f"{where}, and {record['value_col']} is not, so the difference "
            f"would be NaN everywhere."
        )
    # The leaf's own cell is the least that works. Whether the rest of
    # the member holds no values is the user's to know, since the reader
    # has looked at this leaf alone.
    return (
        f"leaf {'/'.join(record['leaf'])}: {why} Leave the member out with "
        f"tree.exclude, as the cell {json.dumps(record['leaf'])}. A value in a "
        f'cell can also be "*", which stands for every value of its level, so '
        f"where the whole member is known to hold no values it is left out "
        f"everywhere by one cell."
    )


def _outcomes_said(entries: list[dict]) -> str:
    """How many entries have each outcome, in the order aggregated,
    refused, failed and not read, leaving out an outcome no entry has."""
    counts = Counter(entry["outcome"] for entry in entries)
    said = []
    for outcome in ("aggregated", "refused", "failed", "not read"):
        if counts[outcome]:
            n = counts[outcome]
            noun = f" {'leaf' if n == 1 else 'leaves'}" if not said else ""
            said.append(f"{n:,}{noun} {outcome}")
    return ", ".join(said[:-1]) + f" and {said[-1]}" if len(said) > 1 else said[0]


def leaf_file_rows(entry: dict) -> int:
    """The rows a leaf file holds, by its leaves manifest entry. They
    are the rows that came out of its aggregation, ``rows_out``, and a
    ratio's rows whose denominator sums to zero, which its leaf keeps."""
    return entry["rows_out"] + entry["rows_zero_denominator"]


def _load_leaves_document(path: Path) -> tuple[dict, str]:
    """The leaves manifest and the SHA256 of its bytes. Raises if it is
    missing, as it is beside leaf files of the old layout, if the run
    that wrote it was refused at a leaf or did not finish, or if its
    layout version is not the one this library reads. A run refused at a
    leaf is told apart by the refusal its manifest records."""
    if not path.exists():
        raise ValueError(
            f"stage 'reduce' reads the leaves manifest {path}, and it is not "
            f"there. Leaf files written before the manifest existed cannot "
            f"be reduced. Run stage 'aggregate' first, or set "
            f"output.leaves_stem to the stem the leaves were written under."
        )
    raw = path.read_bytes()
    document = json.loads(raw)
    if not document.get("complete") and document.get("refused") is not None:
        record = document["refused"]
        again = (
            # the record is printed as written, and only the aggregate
            # writes it again, so a reduce run again meets the same one
            " The leaves manifest is written only by the aggregate. Once both "
            "files state the same units, aggregate the run again and then "
            "reduce it."
            if record["refusal"] == 34
            else " Aggregate again once the config leaves the member out."
        )
        raise ValueError(
            f"the leaves manifest {path} records a run refused at a leaf. "
            f"{_refusal_said(record, document.get('roots'))} Its leaves are "
            f"not all there, so they "
            f"are not reduced.{again}"
        )
    if not document.get("complete"):
        raise ValueError(
            f"the leaves manifest {path} is incomplete. The run that wrote "
            f"it did not finish, so its leaves are not all there. Run stage "
            f"'aggregate' again."
        )
    if document["format_version"] not in leaf_format.READ_FORMATS:
        raise ValueError(
            f"the leaves under {path} have layout version "
            f"{document['format_version']}, and this version of the library "
            f"reads versions {list(leaf_format.READ_FORMATS)}. Write the leaves "
            f"again with stage 'aggregate'."
        )
    return document, hashlib.sha256(raw).hexdigest()


def _as_recorded(value):
    """``value`` as a manifest holds it, written as JSON and read back,
    so a tuple is a list there as it is in the record it is compared
    with."""
    return json.loads(json.dumps(value))


def _check_identity(cfg: MonteCarloPipelineConfig, document: dict) -> list[str]:
    """Raise if the config would aggregate other leaves than those the
    manifest describes, naming the field. The config's side is taken in
    the form the manifest holds, so a step's window, a tuple in the
    config and a list in the manifest, compares as one. A path that
    differs is not a reason to refuse. It comes back as a note, and so
    does a weights artifact that is no longer where the config says."""
    recorded = document["aggregation"]
    ours = _config_identity(cfg)
    for key in list(ours) + [k for k in _OPTIONAL_IDENTITY if k not in ours]:
        if recorded.get(key) != _as_recorded(ours.get(key)):
            raise ValueError(
                f"the leaves were aggregated with {key} = {recorded.get(key)!r} "
                f"and the config has {ours.get(key)!r}. Stage 'reduce' pools "
                f"the leaves as they are. To change {key}, aggregate again."
            )
    notes = []
    paths = {j.name: j.path for j in cfg.join}
    for entry in recorded.get("join_tables", []):
        path = paths[entry["name"]]
        try:
            found = file_sha256(path)
        except OSError:
            notes.append(
                f"the table of join {entry['name']!r} is not at "
                f"{in_a_note(path, cfg.roots)}. The leaves manifest holds its "
                f"hash, and the leaves are reduced as they are."
            )
            continue
        if found != entry["sha256"]:
            raise ValueError(
                f"the table of join {entry['name']!r} at {path} is not the one "
                f"the leaves were aggregated with. It hashes to {found} and "
                f"the leaves manifest has {entry['sha256']}."
            )
    try:
        found = _artifact_sha256(cfg.weights.dir, cfg.weights.stem)
    except OSError:
        notes.append(
            f"the weights artifact is not at "
            f"{in_a_note(cfg.weights.dir, cfg.roots)}. The leaves manifest "
            f"holds its hashes, and the leaves are reduced as they are."
        )
    else:
        if found != recorded["artifact"]["sha256"]:
            raise ValueError(
                f"the weights artifact at {cfg.weights.dir} is not the one "
                f"the leaves were aggregated with. Its files hash to {found} "
                f"and the leaves manifest has "
                f"{recorded['artifact']['sha256']}."
            )
    now = {
        "weights_dir": cfg.weights.dir,
        "weights_stem": cfg.weights.stem,
        "tree_root": cfg.tree.root,
    }
    # a manifest of version 3 names a path by its root and the part
    # below, with its own table of roots, and an older one from the root
    # of the disk
    table = document.get("roots") or {}
    for name, value in now.items():
        recorded = document["paths"][name]
        if recorded == rooted(value, cfg.roots):
            continue
        # one place under another root's name has not moved
        if value.startswith("/") and shown(recorded, table) == os.path.normpath(value):
            continue
        # a note is kept in the reduce's document, so it says a path as
        # that document would
        notes.append(
            f"{name} was {in_a_note(recorded, cfg.roots)} when the leaves "
            f"were written and is {in_a_note(value, cfg.roots)} in the "
            f"config. Paths are recorded and not compared."
        )
    return notes


def _reduce_request(
    cfg: MonteCarloPipelineConfig,
    plan: PipelinePlan,
    document: dict,
    model_weights: Optional[ModelWeights],
    windows_of=None,
    warming: Optional[WarmingLevels] = None,
) -> tuple[ReduceRequest, list[str]]:
    """The request for the declared leaves, and the reasons, if any, the
    member counts are switched on whatever the config says.

    ``windows_of`` gives a leaf's own windows from its level values, and
    every leaf has the spans of `_windows` unless it is given. With
    ``warming`` it is not used, and a leaf has the periods in which its
    member is at a level, each under a label that names the period and
    the level. Raises if a declared leaf is not in the manifest, if a
    window of a leaf has no row in it, or, but for a run that keeps each
    year, if a leaf has no row for a year of one of its windows.
    """
    time_col = cfg.stats.time_col
    columns = [c["name"] for c in document["schema"]]
    if time_col not in columns:
        raise ValueError(
            f"stats.time_col {time_col!r} is not a column of the leaves "
            f"(they have {columns})"
        )
    if cfg.stats.time_reduction == "pooled" and "n_sample" in columns:
        raise ValueError(
            "the leaves have a column named 'n_sample', which is the column "
            "stats.time_reduction = 'pooled' writes its pooled rows in"
        )
    if warming is not None:
        refuse_level_columns(columns)

        def windows_of(values):
            return windows_at_levels(warming, _bin_member(cfg, values))

    common = tuple((_window_label(lo, hi), lo, hi) for lo, hi in _windows(cfg))
    listed = {tuple(entry["leaf"]): entry for entry in document["leaves"]}
    refuse_leaves_not_aggregated(
        [leaf.values for leaf in plan.leaves],
        listed,
        plan.leaves_manifest_path,
        "Stage 'reduce' can pool",
    )
    weight_level = (
        cfg.tree.levels.index(cfg.stats.model_weight_level)
        if model_weights is not None
        else None
    )
    leaves = []
    for leaf in plan.leaves:
        entry = listed[leaf.values]
        profile = document["profiles"][entry["profile"]].get(time_col)
        if profile is None:
            raise ValueError(
                f"the leaves manifest has no profile of {time_col!r}, so "
                f"the windows cannot be checked or the blocks sized. A "
                f"profile is kept for a numeric dimension of at most "
                f"{leaf_format.PROFILE_LIMIT} distinct values."
            )
        windows = common if windows_of is None else tuple(windows_of(leaf.values))
        for label, lo, hi in windows:
            if not any(lo <= value <= hi for value in profile["values"]):
                raise ValueError(
                    f"window ({lo}, {hi}) on {time_col!r} selects no rows in "
                    f"leaf {'/'.join(leaf.values)} (it spans "
                    f"{min(profile['values'])} to {max(profile['values'])})"
                )
            if cfg.stats.time_reduction != "per_year":
                _refuse_short_window(
                    f"leaf {'/'.join(leaf.values)}", profile["values"], lo, hi
                )
        leaves.append(
            LeafRequest(
                file=entry["file"],
                levels=leaf.values,
                windows=windows,
                rows=leaf_file_rows(entry),
                profile=profile,
                model_weight=(
                    model_weights.weight_of(leaf.values[weight_level])
                    if model_weights is not None
                    else None
                ),
                bin_member=(
                    _bin_member(cfg, leaf.values) if warming is not None else None
                ),
            )
        )

    reasons = fewer_leaves_said(len(leaves), len(document["leaves"]))
    if warming is None and len({leaf.windows for leaf in leaves}) > 1:
        reasons.append("the windows differ between leaves")

    # the manifest has the rows of a group summed over all its leaves
    kept = sum(leaf.rows for leaf in leaves)
    every = sum(leaf_file_rows(entry) for entry in document["leaves"])
    scale = kept / every if every else 0.0
    if warming is None:
        labels = list(dict.fromkeys(label for label, _, _ in common))
        for leaf in leaves:
            labels += [label for label, _, _ in leaf.windows if label not in labels]
    else:
        labels = list(_level_windows(cfg))
    request = ReduceRequest(
        leaves_root=str(plan.leaves_manifest_path.parent),
        leaves=tuple(leaves),
        footer={
            "format_version": document["format_version"],
            "targets_per_group": document["targets_per_group"],
            "n_targets": document["targets"]["n_targets"],
            "target_digest": document["targets"]["digest"],
            "aggregation_digest": document["aggregation_digest"],
        },
        targets_file=document["targets"]["file"],
        rows_per_group=tuple(n * scale for n in document["rows_per_group"]),
        schema=tuple(document["schema"]),
        id_fields=tuple(document["targets"]["id_fields"]),
        level_names=tuple(cfg.tree.levels),
        time_col=time_col,
        value_col=cfg.data.value_col,
        window_labels=tuple(labels),
        sample_dims=tuple(cfg.stats.sample_dims),
        quantiles=tuple(cfg.stats.quantiles),
        include_mean=cfg.stats.include_mean,
        # a statistic of a warming level is always written with its counts
        include_n_members=(
            cfg.stats.include_n_members or bool(reasons) or warming is not None
        ),
        model_dims=tuple(_model_dims(cfg, reasons, warming)),
        quantile_method=cfg.stats.quantile_method,
        summation=cfg.stats.summation,
        time_reduction=cfg.stats.time_reduction,
        include_n_bin_members=warming is not None,
        # a window mean is never over fewer years than its window, and a
        # warming level's span is a window
        whole_spans=(warming is not None or cfg.stats.time_reduction == "window_mean"),
        n_workers=cfg.run.n_workers,
    )
    return request, reasons


def _refuse_short_window(where: str, years, lo: float, hi: float) -> None:
    """Raise if ``years``, those the rows of a leaf hold, lack a whole year
    of the window from ``lo`` to ``hi``, since a window over fewer years
    than its span is another quantity. A year whose row holds no value
    is covered."""
    have = set(years)
    span = range(math.ceil(lo), math.floor(hi) + 1)
    lacking = [year for year in span if year not in have]
    if lacking:
        raise ValueError(
            f"{where} has no row for {len(lacking)} of the {len(span)} years "
            f"{lo:g} to {hi:g} (first: {lacking[:5]}). A window over fewer "
            f"years than its span is refused."
        )


def _windows(cfg: MonteCarloPipelineConfig) -> list[tuple[float, float]]:
    """The spans the impacts are reduced over. With warming levels they
    are the impact years of the periods, and per year it is the one
    span of ``stats.years``."""
    warming = cfg.stats.warming_levels
    if cfg.stats.time_reduction == "per_year":
        return [tuple(cfg.stats.years)]
    if warming is None:
        return list(cfg.stats.windows)
    return [tuple(period.impact_span) for period in warming.periods]


def _from_leaf_files(cfg: MonteCarloPipelineConfig) -> list[str]:
    """The options set that take the statistics from the leaf files
    under every stage."""
    shape = cfg.stats.time_reduction
    return ([f"stats.time_reduction = {shape!r}"] if shape != "window_mean" else []) + (
        ["[stats.warming_levels]"] if cfg.stats.warming_levels is not None else []
    )


def member_of(
    levels: Sequence[str], warming: WarmingLevelsConfig, values
) -> tuple[str, ...]:
    """The member of the temperature table a leaf belongs to, read off
    its level values, ``levels`` naming the levels of its tree."""
    return tuple(values[list(levels).index(name)] for name in warming.member)


def _bin_member(cfg: MonteCarloPipelineConfig, values) -> tuple[str, ...]:
    """`member_of` a leaf of the config's tree."""
    return member_of(cfg.tree.levels, cfg.stats.warming_levels, values)


def _level_window(level: float, window: str) -> str:
    return f"{window} at {level:g}"


def refuse_level_columns(columns: Sequence[str]) -> None:
    """Raise if the leaves hold a column ``[stats.warming_levels]``
    writes."""
    for name in ("warming_level", "n_bin_members"):
        if name in columns:
            raise ValueError(
                f"the leaves have a column named {name!r}, which is a "
                f"column [stats.warming_levels] writes"
            )


def windows_at_levels(
    warming: WarmingLevels, member: tuple[str, ...]
) -> list[tuple[str, float, float]]:
    """The windows of a leaf whose member is ``member``: the periods in
    which the member is at a level, each under the label that names the
    period and the level, with the period's impact years."""
    return [
        (_level_window(at.level, at.window), at.start, at.end)
        for at in warming.windows_of(member)
    ]


def with_warming_level(stats: pd.DataFrame, cfg) -> pd.DataFrame:
    """``stats`` as a backend gave them for a warming level request, with
    the level of each row in 'warming_level', before 'window', which
    then names the period alone. The window a block was reduced under
    names a period and a level. ``cfg`` is any config with ``[stats]``."""
    of_label = _level_windows(cfg)
    labels = stats["window"]
    stats.insert(
        list(stats.columns).index("window"),
        "warming_level",
        labels.map({label: level for label, (level, _) in of_label.items()}).astype(
            np.float64
        ),
    )
    stats["window"] = labels.map(
        {label: window for label, (_, window) in of_label.items()}
    )
    return stats


def warming_record(stats: StatsConfig, warming: WarmingLevels, members) -> dict:
    """What a statistics manifest holds under ``warming_levels``: the
    record of the levels of ``members``, those of the leaves pooled, and
    the members that join as the config names them."""
    return {
        **warming.record(dict.fromkeys(members), model_cols=stats.model_dims),
        "join": stats.warming_levels.join,
    }


def _level_windows(cfg) -> dict[str, tuple[float, str]]:
    """The level and the period of every label a warming level request
    uses for a window, in the order of the periods and then of the
    levels ascending. ``cfg`` is any config with ``[stats]``."""
    warming = cfg.stats.warming_levels
    return {
        _level_window(level, _window_label(*period.impact_span)): (
            float(level),
            _window_label(*period.impact_span),
        )
        for period in warming.periods
        for level in sorted(period.levels)
    }


def _warming_levels(
    cfg: MonteCarloPipelineConfig, plan: PipelinePlan
) -> Optional[WarmingLevels]:
    """The warming levels of the members of the tree that join, as
    `levels_of_members` gives them, or None if the config has no warming
    levels. The table is read once, there."""
    warming = cfg.stats.warming_levels
    if warming is None:
        return None
    return levels_of_members(
        warming, dict.fromkeys(_bin_member(cfg, leaf.values) for leaf in plan.leaves)
    )


def levels_of_members(warming: WarmingLevelsConfig, members) -> WarmingLevels:
    """The warming levels of those of ``members`` that join, the members
    of the leaves to pool. The table is read here. Raises if a member
    has no row in it, or if none is at any level."""
    members = list(dict.fromkeys(tuple(member) for member in members))
    levels = warming.assign(warming.read_table(), members)
    if not any(levels.windows_of(member) for member in members):
        declared = {
            _window_label(*period.impact_span): period.levels
            for period in warming.periods
        }
        raise ValueError(
            f"none of the {len(members)} members the tree declares is at "
            f"any of the levels of its period {declared}, so there is "
            f"nothing to take statistics of"
        )
    return levels


def _verify_leaves(leaves_dir: Path, entries: list[dict], n_workers: int) -> None:
    """Hash every leaf file and raise if one differs from the manifest.
    This reads every byte of every leaf."""

    def differs(entry: dict) -> bool:
        return leaf_format.file_sha256(leaves_dir / entry["file"]) != entry["sha256"]

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        changed = list(pool.map(differs, entries))
    bad = [entry["file"] for entry, wrong in zip(entries, changed) if wrong]
    if bad:
        raise ValueError(
            f"{len(bad)} of {len(entries)} leaf files do not hash to what "
            f"the leaves manifest has (first: {bad[:5]}). They were changed "
            f"after they were written. No statistics were written."
        )
    print(f"leaves: {len(entries)} files hash to what the manifest has", flush=True)


# the model weights are still to be read
_UNREAD = object()


def _check_methods_supported(cfg: MonteCarloPipelineConfig, backend) -> None:
    methods = (cfg.stats.quantile_method, cfg.stats.summation)
    if methods not in backend.supports:
        raise ValueError(
            f"the {backend.kind!r} reduce backend does not give "
            f"quantile_method={methods[0]!r} with summation={methods[1]!r} "
            f"to the last bit. It supports {sorted(backend.supports)}."
        )


def _with_notes(plan: PipelinePlan, notes: list[str]) -> PipelinePlan:
    return dataclasses.replace(
        plan, notes=plan.notes + tuple(f"  {line.strip()}" for line in notes)
    )


# How many structures of leaf a dry run that reads every leaf aggregates
# a leaf of. Past it the plan is not confirmed. It decides only whether a
# plan can be judged, never a number in an output.
STRUCTURES_AGGREGATED = 4


class _NotConfirmed(ValueError):
    """What a reading of every leaf found that keeps it from confirming
    a plan."""


class _PlanRefused(ValueError):
    """The reduce's refusal of a plan the dry run made as the reduce would,
    with the lines it printed on the way."""

    def __init__(self, lines: list[str], error: ValueError) -> None:
        super().__init__(str(error))
        self.lines = lines


class _LeafPlanning:
    """The leaves manifest a run would write, as a dry run builds it from
    leaves it aggregates and writes nothing of, by the code the aggregate
    writes it with. Making one aggregates the first leaf. ``stats`` are
    those of the reduce the plan is for, the run's own unless a regroup
    of its leaves gives others."""

    def __init__(
        self,
        cfg: MonteCarloPipelineConfig,
        plan: PipelinePlan,
        stage: Stage,
        by_blocks: bool,
        stats: Optional[StatsConfig] = None,
    ) -> None:
        self.cfg, self.plan = cfg, plan
        self.setup = _aggregation(cfg, plan, stage, by_blocks, lay_out_only=True)
        self.tasks, self.process, _ = _tasks(cfg, plan, self.setup)
        self.task_of = {
            leaf.values: i
            for i, group in enumerate(self.setup.groups)
            for leaf in group
        }
        _init_worker(*self.setup.initargs, loaded=self.setup)
        started = time.monotonic()
        self.aggregated = self._aggregate(self.tasks[0])
        self.seconds = time.monotonic() - started
        self.first = next(iter(self.aggregated.values()))
        left_out = self.first["target_coverage"]["left_out"]
        self.n_targets = len(self.setup.targets) - sum(
            len(left_out.get(reason, ())) for reason in (NO_WEIGHT, NO_DATA)
        )
        # whether every leaf's structure is known without reading a leaf
        self.free = cfg.tree.store is not None
        # Why a plan with every leaf as the first may not be the reduce's,
        # or None where it is. A leaf with no row for a year of a window
        # is refused, so in a run that can finish two leaves with the
        # same regions hold the same rows inside windows they share.
        stats = stats if stats is not None else cfg.stats
        self.inexact = (
            "Under [stats.warming_levels] each leaf has its own windows, "
            "which this leaf's years need not cover."
            if stats.warming_levels is not None
            else "Under stats.time_reduction = 'per_year' a leaf may hold "
            "part of its window, so its rows inside it need not be this "
            "leaf's."
            if stats.time_reduction == "per_year"
            else None
        )

    def _aggregate(self, task: tuple) -> dict:
        """Each leaf of ``task``'s outcome, by its level values. Raises
        where a leaf fails or is refused, as the run would."""
        result = self.process(task)
        found = {}
        for outcome in result if isinstance(result, list) else [result]:
            name = "/".join(outcome["leaf"])
            if outcome.get("refused") is not None:
                raise ValueError(
                    f"leaf {name}, which the dry run aggregated, is refused: "
                    f"{_refusal_said(outcome['refused'])}"
                )
            if outcome["error"] is not None:
                raise ValueError(
                    f"leaf {name}, which the dry run aggregated, failed: "
                    f"{outcome['error']}"
                )
            found[tuple(outcome["leaf"])] = outcome
        return found

    def _document(self, chosen: dict) -> dict:
        """The complete leaves manifest with each leaf given the outcome
        ``chosen`` holds for its level values."""
        outcomes = []
        for leaf in self.plan.leaves:
            outcome = copy.deepcopy(chosen[leaf.values])
            outcome["leaf"] = list(leaf.values)
            outcomes.append(outcome)
        files = {tuple(o["leaf"]): o.pop("leaf_file") for o in outcomes}
        common = _split_targets(outcomes)
        units = _units_stated(outcomes)
        return _complete_leaves(
            self.plan, self.setup.start, outcomes, files, common, units
        )

    def said(self) -> str:
        name = "/".join(self.first["leaf"])
        return (
            f"reduce: planned from leaf {name}, aggregated here in "
            f"{self.seconds:.1f} s and not written. The plan takes every leaf "
            f"to hold these {self.n_targets:,} targets and these rows inside "
            f"the windows. The reduce plans again from the leaves the "
            f"aggregate writes."
        )

    def as_first(self) -> dict:
        """The leaves manifest with every leaf as the first, but for a
        leaf the dry run aggregated, which is its own."""
        return self._document(
            {
                leaf.values: self.aggregated.get(leaf.values, self.first)
                for leaf in self.plan.leaves
            }
        )

    def _structure(self, leaf) -> Optional[str]:
        """What decides the rows a reduce keeps of ``leaf``, as a hash, or
        None where it cannot be read without reading the leaf's values."""
        cfg = self.cfg
        if cfg.tree.store is not None:
            # every leaf of a store holds the store's coordinates
            return str(leaf.path)
        if cfg.data.format != "netcdf":
            return None
        from cil_regionalization import netcdf_io

        try:
            return netcdf_io.leaf_structure(
                [p for p in (leaf.path, leaf.subtract_path) if p is not None],
                time_dim=cfg.stats.time_col,
                spans=_windows(cfg),
                region_labels=cfg.data.region_labels,
            )
        except (OSError, ValueError, KeyError):
            return None

    def as_read(self) -> tuple[dict, list[str]]:
        """The leaves manifest with each leaf as an aggregated leaf of its
        structure, and the lines saying how the leaves were read. Raises
        `_NotConfirmed` where a leaf's structure cannot be read, or the
        leaves are of more structures than `STRUCTURES_AGGREGATED`, since
        a leaf planned with no rows would make the plan too small."""
        keys = {leaf.values: self._structure(leaf) for leaf in self.plan.leaves}
        unread = sum(1 for key in keys.values() if key is None)
        if unread:
            raise _NotConfirmed(
                f"the structure of {unread} of the {len(keys)} leaves cannot be "
                f"read without their values, since only a NetCDF leaf's or a "
                f"store's can"
            )
        structures = list(dict.fromkeys(keys.values()))
        if len(structures) > STRUCTURES_AGGREGATED:
            raise _NotConfirmed(
                f"the leaves are of {len(structures)} structures, more than the "
                f"{STRUCTURES_AGGREGATED} a dry run aggregates a leaf of"
            )
        by_key: dict = {}
        for values, outcome in self.aggregated.items():
            by_key.setdefault(keys[values], outcome)
        more = 0
        for leaf in self.plan.leaves:
            if keys[leaf.values] in by_key:
                continue
            found = self._aggregate(self.tasks[self.task_of[leaf.values]])
            self.aggregated.update(found)
            by_key[keys[leaf.values]] = found[leaf.values]
            more += 1
        chosen = {
            leaf.values: self.aggregated.get(leaf.values, by_key[keys[leaf.values]])
            for leaf in self.plan.leaves
        }
        lines = [
            f"reduce: read the structure of every leaf's sources, "
            f"{len(structures)} in all by what a reduce keeps of a leaf: its "
            f"regions, its other axes and its years inside the windows. Each "
            f"leaf is planned as the leaf of its structure aggregated here."
        ]
        if more:
            lines.append(
                f"reduce: aggregated a leaf of {more} more structures here, and "
                f"wrote none"
            )
        return self._document(chosen), lines


def _planned_lines(
    planning: _LeafPlanning, plan_with: Callable, read_every_leaf: bool
) -> list[str]:
    """The lines of the plan ``plan_with`` makes from the leaves manifest
    a run would write, with every leaf as the first unless the dry run
    reads every leaf's structure, as ``read_every_leaf`` asks and a store
    run does without reading a leaf. Raises `_PlanRefused` where the plan
    is refused and the reading is the reduce's, and otherwise says the
    refusal and does not refuse. Raises where ``read_every_leaf`` cannot
    confirm the plan, which then has no verdict."""
    lines = [planning.said()]
    document, confirmed = None, False
    if read_every_leaf or planning.free:
        try:
            document, read = planning.as_read()
        except _NotConfirmed as found:
            if read_every_leaf:
                raise ValueError(
                    f"--read-every-leaf gives no verdict: {found}, so the plan "
                    f"is not confirmed."
                ) from None
            lines.append(f"reduce: {found}, so every leaf is planned as the first")
        else:
            lines += read
            confirmed = True
    if document is None:
        document = planning.as_first()
    try:
        return lines + plan_with(document, planning.setup.targets)
    except ValueError as error:
        if confirmed or planning.inexact is None:
            raise _PlanRefused(lines, error) from None
        return lines + [
            f"reduce: with every leaf as this one, the plan is refused: {error}",
            f"reduce: the dry run does not refuse on it. {planning.inexact} "
            f"With --read-every-leaf it reads the structure of every leaf's "
            f"sources and refuses where the plan is still refused.",
        ]


def _blocks_planned(
    cfg: MonteCarloPipelineConfig,
    plan: PipelinePlan,
    stage: Stage,
    by_blocks: bool,
    warming: Optional[WarmingLevels],
    read_every_leaf: bool,
) -> tuple[list[str], Optional[_Aggregation]]:
    """What a dry run of stage 'all' or 'aggregate' says of the blocks a
    reduce of the leaves it would write takes, planned by the reduce's
    code from leaves the dry run aggregates and writes nothing of, with
    the setup it aggregated them with, or None where it aggregated
    none. A run that writes no leaves, or reduces without blocks, has
    none to plan. Raises at stage 'all' where the reduce refuses a plan
    the dry run made as the reduce would. At stage 'aggregate' it says
    so and does not refuse, since a later reduce may be given another
    config."""
    if plan.leaves_manifest_path is None or (stage == "all" and not by_blocks):
        return [], None
    heading = (
        f"reduce: {_from_leaf_files(cfg)[0]} takes the statistics from the "
        f"leaf files, by blocks, after every leaf is written"
        if stage == "all"
        else "reduce: the blocks a stage 'reduce' of these leaves takes with "
        "this config"
    )
    if plan.missing or plan.refusals:
        return [
            heading,
            "reduce: the blocks are not planned, since the run is refused "
            "before any leaf is read",
        ], None
    backend = get_backend(cfg.reduce)
    if stage == "aggregate":
        try:
            backend.check_options()
            _check_methods_supported(cfg, backend)
        except ValueError as error:
            return [heading, f"reduce: the blocks are not planned: {error}"], None
        warming = _warming_levels(cfg, plan)
    model_weights = _model_weights(cfg)

    def plan_with(document: dict, _targets) -> list[str]:
        request, _ = _reduce_request(
            cfg, plan, document, model_weights, warming=warming
        )
        return backend.describe(request)["text"]

    planning = _LeafPlanning(cfg, plan, stage, by_blocks)
    try:
        lines = [heading] + _planned_lines(planning, plan_with, read_every_leaf)
    except _PlanRefused as refused:
        if stage == "all":
            for line in [heading, *refused.lines]:
                print(line, flush=True)
            raise ValueError(
                f"pipeline: the run is refused before any leaf is written, "
                f"since its reduce refuses the blocks: {refused}"
            ) from None
        lines = [
            heading,
            *refused.lines,
            f"reduce: a stage 'reduce' with this config refuses these "
            f"blocks: {refused}",
        ]
    return lines, planning.setup


def _run_reduce(
    cfg: MonteCarloPipelineConfig,
    plan: PipelinePlan,
    *,
    dry_run: bool,
    verify_leaves: bool,
    model_weights=_UNREAD,
    warming=_UNREAD,
    stage: str = "reduce",
) -> PipelinePlan | PipelineResult:
    """The result of taking the statistics from leaf files that a run of
    stage 'aggregate' or 'all' wrote, checked against their manifest
    first, or under ``dry_run`` the plan with what the checks found.
    The source tree is not opened, and the weights artifact is only
    hashed, if it is still there. ``model_weights`` and ``warming`` are
    passed when the caller has read them already, and ``stage`` is the
    stage the manifest records."""
    leaves_dir = plan.leaves_manifest_path.parent
    document, document_sha256 = _load_leaves_document(plan.leaves_manifest_path)
    if "target_coverage" not in document:
        raise ValueError(
            f"the leaves manifest {plan.leaves_manifest_path} was written "
            f"before each leaf recorded its targets left out and the shares "
            f"of its partial ones, so the statistics could not say which "
            f"rest on part of a target. Aggregate the leaves again."
        )
    notes = _check_identity(cfg, document)
    units_declared = declared_units(cfg.data.units, document)
    _check_level_names(cfg.tree.levels, document["targets"]["id_fields"])
    if model_weights is _UNREAD:
        model_weights = _model_weights(cfg)
    if warming is _UNREAD:
        warming = _warming_levels(cfg, plan)
    request, forced = _reduce_request(
        cfg, plan, document, model_weights, warming=warming
    )
    for reason in forced:
        notes.append(
            f"n_members is written although the config does not ask for "
            f"it, because {reason}"
        )
    backend = get_backend(cfg.reduce)
    _check_methods_supported(cfg, backend)
    description = backend.describe(request)
    summary = description["text"] + [_unlisted_report(leaves_dir)]
    if dry_run:
        return _with_notes(plan, summary + notes)

    listed = {tuple(entry["leaf"]): entry for entry in document["leaves"]}
    entries = [listed[leaf.values] for leaf in plan.leaves]
    for entry in entries:
        file = leaves_dir / entry["file"]
        if not file.exists():
            raise ValueError(
                f"leaf file {file} is in the leaves manifest and not on disk"
            )
        if file.stat().st_size != entry["size"]:
            raise ValueError(
                f"leaf file {file} is {file.stat().st_size} bytes and the "
                f"leaves manifest has {entry['size']}. It was changed after "
                f"it was written."
            )
    for line in summary:
        print(line, flush=True)
    for note in notes:
        warnings.warn(note, stacklevel=3)
    if verify_leaves:
        _verify_leaves(leaves_dir, entries, cfg.run.n_workers)
    if warming is None:
        # the members at a warming level count equally by design
        _warn_if_unweighted_models(
            cfg.stats.model_dims, model_weights is not None, "stats.model_weights"
        )
    _log_memory("reduce start")
    stats, report = backend.run(request)
    partial = report.pop("partial_windows", None)
    stats = stats[request.columns]
    if warming is not None:
        stats = with_warming_level(stats, cfg)
    for id_field, column in zip(request.id_fields, document["schema"][1:]):
        # The ids in the dtype the aggregated leaf held them in, which is
        # the weights artifact's. An integer keeps its width, and a string
        # is what the same strings are in a frame of the pipeline's own.
        recorded = column["pandas"]
        if recorded.startswith(("int", "uint")):
            wanted = recorded
        elif recorded == "string":
            wanted = "string"
        else:
            wanted = pd.Series(["a"]).dtype
        stats[id_field] = stats[id_field].astype(wanted)
    targets = _target_coverage(
        stats,
        list(request.id_fields),
        document["target_coverage"],
        [entry["target_coverage"] for entry in entries],
    )
    stats = _ordered(stats, cfg)
    _log_memory("after reduce")

    out_root = Path(cfg.output.dir)
    out_root.mkdir(parents=True, exist_ok=True)
    _write_parquet(stats, plan.stats_path)
    declared = {leaf.values for leaf in plan.leaves}
    made = _statistics_identity(
        {
            "aggregation_digest": document["aggregation_digest"],
            "leaves": _leaves_digest(plan),
        },
        cfg.stats,
        model_weights,
        warming,
    )
    manifest = {
        "manifest_version": STATISTICS_MANIFEST_VERSION,
        "n_leaves": len(entries),
        "stage": stage,
        "statistics": file_record(plan.stats_path, out_root),
        # what made the leaves, as their manifest says, which the config
        # was checked against
        "aggregation": document["aggregation"],
        "aggregation_digest": document["aggregation_digest"],
        # where the aggregate read from is the leaves manifest's to say,
        # and this document names that manifest
        "group_col": document["group_col"],
        "statistics_identity": made,
        "statistics_digest": leaf_format.canonical_digest(made),
        "leaves_manifest": _from_folder(plan.leaves_manifest_path, out_root),
        "leaves_manifest_sha256": document_sha256,
        "leaves_manifest_content_sha256": leaf_format.content_sha256(document),
        "leaves_left_out": [
            entry["leaf"]
            for entry in document["leaves"]
            if tuple(entry["leaf"]) not in declared
        ],
        "leaves_verified": verify_leaves,
        "n_members_forced": forced,
        "notes": notes,
        "reduce": report,
        **({"partial_windows": partial} if partial is not None else {}),
        "artifact_sha256": document["aggregation"]["artifact"]["sha256"],
        "weight": cfg.weights.weight,
        "spatial_aggregation": "weighted",
        "kind": cfg.data.kind,
        "data_version": cfg.data.version,
        # a version the weights do not declare is not in the identity
        "artifact_source_version": document["aggregation"]["artifact"].get(
            "source_version"
        ),
        "artifact_regions_version": document["aggregation"]["artifact"].get(
            "regions_version"
        ),
        "sample_dims": cfg.stats.sample_dims,
        "windows": (
            []
            if cfg.stats.time_reduction == "per_year"
            else [_window_label(lo, hi) for lo, hi in _windows(cfg)]
        ),
        "quantiles": cfg.stats.quantiles,
        "quantile_method": cfg.stats.quantile_method,
        "plain_median": _PLAIN_MEDIAN_MEANING,
        "summation": cfg.stats.summation,
        "time_reduction": cfg.stats.time_reduction,
        "years": list(cfg.stats.years) if cfg.stats.years else None,
        "target_coverage": targets,
        "warming_levels": (
            warming_record(
                cfg.stats,
                warming,
                (_bin_member(cfg, leaf.values) for leaf in plan.leaves),
            )
            if warming is not None
            else None
        ),
        "reduced": None,
        "model_weights": cfg.stats.model_weights,
        "model_weight_level": cfg.stats.model_weight_level,
        "model_weight_names": cfg.stats.model_weight_names,
        "model_dims": cfg.stats.model_dims,
        **({"level_coords": cfg.data.level_coords} if cfg.data.level_coords else {}),
        **(
            {"axis_values": cfg.data.axis_values}
            if cfg.data.axis_values is not None
            else {}
        ),
        **(
            {"dropped_labels": cfg.data.dropped_labels}
            if cfg.data.dropped_labels is not None
            else {}
        ),
        "model_weights_record": _model_weights_record(
            cfg, model_weights, [entry["leaf"] for entry in entries]
        ),
        "subtract_filename": cfg.tree.subtract_filename,
        **({"units": document["units"]} if "units" in document else {}),
        **units_declared,
        **_store_record(cfg, document.get("stores")),
        "excluded_leaves": [list(c) for c in cfg.tree.exclude],
        "aggregate_threads": document.get("aggregate_threads"),
        "package_versions": collect_package_versions(),
        **(
            {
                # each join as the leaves manifest has it, but for where
                # its table was
                "joins": [
                    {key: value for key, value in join.items() if key != "path"}
                    for join in document["joins"]
                ]
            }
            if "joins" in document
            else {}
        ),
        **({"steps": document["steps"]} if "steps" in document else {}),
    }
    leaf_format.write_document(plan.manifest_path, manifest, cfg.roots)
    return PipelineResult(
        stats=stats,
        leaf_reports=entries,
        paths={
            "statistics": str(plan.stats_path),
            "manifest": str(plan.manifest_path),
            "leaves_manifest": str(plan.leaves_manifest_path),
        },
    )


def _unlisted_report(leaves_dir: Path) -> str:
    """One line on the files under ``leaves_dir`` that no leaves
    manifest there lists, with their number and total size. The
    manifests of every stem count, complete or not, and so do the
    target tables they name. Nothing is deleted."""
    listed = set()
    for manifest in leaves_dir.glob("*.leaves.manifest.json"):
        document = json.loads(manifest.read_text())
        listed.add(manifest.name)
        listed.add(document["targets"]["file"])
        listed.update(entry["file"] for entry in document["leaves"])
    unlisted = sorted(
        path
        for path in leaves_dir.rglob("*")
        if path.is_file() and path.relative_to(leaves_dir).as_posix() not in listed
    )
    if not unlisted:
        return f"leaves: every file under {leaves_dir} is in a leaves manifest"
    size = sum(path.stat().st_size for path in unlisted)
    shown = [path.relative_to(leaves_dir).as_posix() for path in unlisted[:3]]
    return (
        f"leaves: {len(unlisted)} files under {leaves_dir} are in no leaves "
        f"manifest, {size:,} bytes ({size / 1e9:.2f} GB), first {shown}. "
        f"Nothing was deleted."
    )


def _check_level_names(levels: list[str], id_fields: list[str]) -> None:
    """Raise if a tree level is named like an id field of the weights
    artifact or like a column the pipeline writes itself."""
    taken = {
        **{name: "an id field of the weights artifact" for name in id_fields},
        "window": "the column of window labels",
        "statistic": "the column of statistic labels",
        "plain_median": "the column that marks a plain median",
        "n_members": "the column stats.include_n_members writes",
        "n_models": "the column of the climate models behind a statistic",
        "n_sample": "the column of pooled rows stats.time_reduction writes",
        "warming_level": "the column of levels [stats.warming_levels] writes",
        "n_bin_members": "the column of members [stats.warming_levels] writes",
        SHARE_COLUMN: "the column of the share of each target's weight basis",
        "model_weight": "the column the model weights travel in",
        leaf_format.ORDINAL_COLUMN: "the ordinal column of a leaf file",
    }
    for level in levels:
        if level in taken:
            raise ValueError(
                f"tree level {level!r} is also {taken[level]}. A tree "
                f"level becomes a column of the output, so it needs a "
                f"name of its own."
            )


def _labelled(
    frame: pd.DataFrame, labels: dict[str, str], before: Optional[str] = None
) -> pd.DataFrame:
    """``frame`` with one constant column per tree level, placed just
    before the column ``before``, or after every column if it is None."""
    columns = list(frame.columns)
    at = len(columns) if before is None else columns.index(before)
    return frame.assign(**labels)[columns[:at] + list(labels) + columns[at:]]


def _ordered(frame: pd.DataFrame, cfg: MonteCarloPipelineConfig) -> pd.DataFrame:
    """``frame`` in the order it is written in. Rows go by the
    statistic as requested, then each tree level by its declared
    values, then the window as configured, or the year ascending when
    each year is kept, then the other columns ascending in the order of
    the frame's columns, such as the target's id fields, leaving out the
    value, the counts, the share and the model weight. Together those
    name a row, so the order does not depend on the order the leaves
    were pooled in. Raises if a declared column holds a value the config
    does not declare."""
    if cfg.stats.time_reduction == "per_year":
        first, last = cfg.stats.years
        time = {cfg.stats.time_col: list(range(first, last + 1))}
    else:
        time = {"window": [_window_label(lo, hi) for lo, hi in _windows(cfg)]}
    declared = {
        "statistic": (["mean"] if cfg.stats.include_mean else [])
        + [_quantile_label(q) for q in cfg.stats.quantiles],
        **{level: list(cfg.tree.expect[level]) for level in cfg.tree.levels},
        **time,
    }
    return _in_declared_order(frame, declared, cfg.data.value_col)


def _in_declared_order(
    frame: pd.DataFrame, declared: dict[str, list], value_col: str
) -> pd.DataFrame:
    """``frame`` with its rows by the values ``declared`` gives each
    column, in that order, then the other columns ascending, leaving out
    ``value_col``, the counts, the share and the model weight. Raises if
    a declared column holds a value not declared."""
    # Rows are picked by label below, and a frame put together from
    # several without a new index has labels that repeat.
    frame = frame.reset_index(drop=True)
    keys = pd.DataFrame(index=frame.index)
    for column, values in declared.items():
        if column not in frame.columns:
            continue
        position = {value: i for i, value in enumerate(values)}
        col = frame[column]
        if isinstance(col.dtype, pd.CategoricalDtype):
            # one lookup per category, not per row
            of_category = np.array(
                [position.get(c, -1) for c in col.cat.categories], dtype=np.int64
            )
            codes = col.cat.codes.to_numpy()
            keys[column] = np.where(codes >= 0, of_category[codes], -1)
        else:
            keys[column] = col.map(position).fillna(-1).astype(np.int64)
        if (keys[column] < 0).any():
            unknown = sorted(set(col[keys[column] < 0].astype(str)))
            raise ValueError(
                f"column {column!r} holds values the config does not "
                f"declare: {unknown[:5]}"
            )
    for column in frame.columns:
        if column in declared or column in (
            value_col,
            "plain_median",
            "n_members",
            "n_sample",
            "n_models",
            "n_bin_members",
            SHARE_COLUMN,
            "model_weight",
        ):
            continue
        col = frame[column]
        if isinstance(col.dtype, pd.CategoricalDtype):
            # ascending by value, whatever order the categories are in
            col = col.cat.set_categories(sorted(col.cat.categories), ordered=True)
        keys[column] = col
    order = keys.sort_values(list(keys.columns), kind="stable").index
    return frame.loc[order].reset_index(drop=True)


def _peak_rss_gb() -> float:
    """This process's peak resident memory in GB, read as
    `resident.peak_resident_bytes` reads it, or NaN where it is not."""
    peak = peak_resident_bytes()
    return float("nan") if peak is None else peak / 1e9


def _current_rss_gb() -> Optional[float]:
    """This process's current resident memory in GB (Linux only). The
    count is in pages, of the size the machine reports."""
    import resource

    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * resource.getpagesize() / 1e9
    except OSError:
        return None


def _cgroup_gb() -> Optional[float]:
    """The memory charged to the job's cgroup in GB, which the OOM
    killer compares with the limit, or None outside a cgroup. It
    includes every worker and the page cache."""
    for path in (
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
    ):
        try:
            with open(path) as f:
                return int(f.read()) / 1e9
        except (OSError, ValueError):
            continue
    return None


def _log_memory(phase: str) -> None:
    parts = [f"peak={_peak_rss_gb():.1f}G"]
    current = _current_rss_gb()
    if current is not None:
        parts.insert(0, f"rss={current:.1f}G")
    cgroup = _cgroup_gb()
    if cgroup is not None:
        parts.append(f"cgroup={cgroup:.1f}G")
    print(f"memory[{phase}]: {' '.join(parts)}", flush=True)


# Per-worker state, set once by the pool initializer. The weights
# artifact and the model-weight table are identical for every leaf, so
# they load once per worker process instead of travelling inside every
# task.
_WORKER_STATE: dict = {}


def _init_worker(
    weights_dir: Optional[str],
    weights_stem: Optional[str],
    model_weights: Optional[ModelWeights],
    readers: int = 1,
    joins: Sequence[JoinConfig] = (),
    computed_with: frozenset[str] = frozenset(),
    *,
    loaded: Optional[_Aggregation] = None,
) -> None:
    # a spawned worker starts with the pools of the environment that
    # launched it, so each one sets its own share of the allotment
    _WORKER_STATE["threads"] = pin_reader_threads(readers)
    # a dry run aggregates in the process that loaded the weights and
    # the tables, and takes them from its setup
    _WORKER_STATE["artifact"], _WORKER_STATE["artifact_sha256"] = (
        (loaded.artifact, loaded.artifact_sha256)
        if loaded is not None
        else _load_artifact(weights_dir, weights_stem)
        if weights_dir is not None
        else (None, None)
    )
    _WORKER_STATE["targets"] = None
    _WORKER_STATE["model_weights"] = model_weights
    _WORKER_STATE["joins"] = (
        list(loaded.join_tables)
        if loaded is not None
        else [load_table(j, numeric=j.name in computed_with) for j in joins]
    )


def _read_leaf(
    path: Path,
    data_cfg: DataConfig,
    artifact: Optional["WeightsArtifact"],
    joined: frozenset[str] = frozenset(),
    labels: Optional[dict] = None,
    time_col: Optional[str] = None,
) -> pd.DataFrame:
    """One leaf, read in the declared format whatever its extension.
    ``labels`` are the leaf's level values, which a NetCDF leaf's
    declared level coordinates are checked against, and ``time_col``
    is the axis that ``data.axis_values`` leaves to the time.
    Raises for a NetCDF leaf if the artifact keys its sources by more
    than one column, and for a file that holds statistics, since a
    difference, an aggregation or a window mean has to be taken of
    draws. Gives back the frame, and the units each NetCDF variable
    states, or None for a format that states none."""
    frame, units = _read_leaf_file(path, data_cfg, artifact, joined, labels, time_col)
    refuse_statistics(frame, source=str(path))
    return frame, units


def _read_leaf_file(
    path: Path,
    data_cfg: DataConfig,
    artifact: Optional["WeightsArtifact"],
    joined: frozenset[str] = frozenset(),
    labels: Optional[dict] = None,
    time_col: Optional[str] = None,
) -> tuple[pd.DataFrame, Optional[dict]]:
    """The rows of the file at ``path`` and the units its variables
    state, as `_read_leaf` gives them before it looks for statistics."""
    if data_cfg.format == "parquet":
        return pd.read_parquet(path), None
    if data_cfg.format == "csv":
        return pd.read_csv(path), None
    # netcdf: lazy import so the extra stays optional for parquet users.
    from cil_regionalization.netcdf_io import _read_netcdf_leaf

    if artifact is not None:
        source_keys = list(artifact.schema.source_units.key_columns)
        if len(source_keys) != 1:
            raise ValueError(
                f"NetCDF leaves map one region dimension onto one source key "
                f"column; this artifact keys sources by {source_keys}"
            )
        region_col = source_keys[0]
    else:
        # passthrough: no artifact to name the key; config declares it
        region_col = data_cfg.region_col
    variables = [data_cfg.value_col]
    if data_cfg.denominator_col is not None and data_cfg.denominator_col not in joined:
        variables.append(data_cfg.denominator_col)
    return _read_netcdf_leaf(
        path,
        variables=variables,
        region_dim=data_cfg.region_dim,
        region_col=region_col,
        region_labels=data_cfg.region_labels,
        kind=data_cfg.kind,
        level_coords={
            coord: (level, (labels or {}).get(level))
            for level, coord in (data_cfg.level_coords or {}).items()
        },
        axis_values=data_cfg.axis_values,
        time_dim=time_col,
        dropped_labels=data_cfg.dropped_labels,
    )


def _subtract_leaf(
    frame: pd.DataFrame,
    path: Path,
    data_cfg: DataConfig,
    artifact: "WeightsArtifact",
    joined: frozenset[str] = frozenset(),
    prepare: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    labels: Optional[dict] = None,
    time_col: Optional[str] = None,
    units: Optional[dict] = None,
    leaf_path: Optional[Path] = None,
) -> pd.DataFrame:
    """``frame`` with the values of the file at ``path`` taken off, row
    for row, in a float64 value column. ``prepare`` takes the file
    through what the leaf went through before the difference. In the
    projection trees this is the scenario file minus its histclim
    sibling, before any weighting. ``units`` are those the leaf's own
    file at ``leaf_path`` states, and the run is refused at the leaf,
    by `_Refused`, where this file states another unit of the value,
    none against one included. Raises if the two files differ in
    columns, if a key repeats in either, or if a row of either has no
    match in the other. They are one projection under two climates, so
    a row in one alone means the other is incomplete.
    """
    other, other_units = _read_leaf(path, data_cfg, artifact, joined, labels, time_col)
    value = data_cfg.value_col
    if units is not None and other_units is not None:
        if units[value] != other_units[value]:
            raise _Refused(
                {
                    "leaf": list((labels or {}).values()),
                    "refusal": 34,
                    "variable": value,
                    "file": str(leaf_path),
                    "units": units[value],
                    "subtract_file": str(path),
                    "subtract_units": other_units[value],
                }
            )
    if prepare is not None:
        other = prepare(other)
    return _subtract_frames(frame, other, data_cfg, f"subtract file {path}")


def _subtract_frames(
    frame: pd.DataFrame, other: pd.DataFrame, data_cfg: DataConfig, source: str
) -> pd.DataFrame:
    """``frame`` with the values of ``other`` taken off, row for row, in
    a float64 value column. ``source`` names ``other`` in a refusal.
    Raises if the two differ in columns, if a key repeats in either, or
    if a row of either has no match in the other."""
    keys = [c for c in frame.columns if c != data_cfg.value_col]
    if sorted(other.columns) != sorted(frame.columns):
        raise ValueError(
            f"{source} has columns {sorted(other.columns)}; "
            f"expected {sorted(frame.columns)}"
        )
    merged = frame.merge(
        other, on=keys, suffixes=("", "_subtract"), validate="one_to_one"
    )
    if len(merged) != len(frame):
        raise ValueError(
            f"{source} covers {len(merged)} of {len(frame)} "
            f"rows; the two files must cover the same regions and years"
        )
    if len(other) != len(merged):
        # each row of the file matched at most one row of frame
        flagged = other[keys].merge(frame[keys], on=keys, how="left", indicator=True)
        alone = flagged.loc[flagged["_merge"] == "left_only", keys]
        first = {
            k: v.item() if hasattr(v, "item") else v for k, v in alone.iloc[0].items()
        }
        only = []
        for key in keys:
            values = sorted(set(alone[key]) - set(frame[key]), key=str)
            if values:
                shown = ", ".join(str(v) for v in values[:3])
                more = f" and {len(values) - 3} more" if len(values) > 3 else ""
                only.append(f"{key} {shown}{more}")
        where = f" The subtract file alone has {'; '.join(only)}." if only else ""
        raise ValueError(
            f"{source} has {len(alone)} "
            f"{'row' if len(alone) == 1 else 'rows'} the leaf does not "
            f"have (first: {first}); the two files must cover the same "
            f"regions and years.{where} They are one projection under two "
            f"climates, so a row in one alone means the other is incomplete."
        )
    merged[data_cfg.value_col] = merged[data_cfg.value_col].astype("float64") - merged[
        f"{data_cfg.value_col}_subtract"
    ].astype("float64")
    return merged.drop(columns=[f"{data_cfg.value_col}_subtract"])


def _process_leaf(task: tuple, operands: Optional[Callable] = None) -> dict:
    """The accounting of one leaf, with the weights applied unless the
    run is a passthrough, and its window means under "frame" unless
    the job stops before them. A leaf with no row for a year of a window
    has no window means. It never raises, and an error comes back as
    text under "error". A leaf file written here keeps every year,
    and only the frame handed back is reduced. The level values go on
    the reduced rows and never on the frame the weights are applied to.
    An aggregated leaf file has them in its footer and its path, and a
    passthrough one as columns. In a store run ``operands`` gives the
    store's name and the leaf's frames of its two variables, read with
    the others of its task, and nothing is read here.
    """
    # Module-level, with one tuple argument, so that a multiprocessing
    # pool can run it. An error comes back as text so that the parent can
    # report a partial run, where a worker crash would lose the traceback.
    leaf, levels, data_cfg, weight, policies, stats_cfg, job = task
    artifact = _WORKER_STATE["artifact"]
    try:
        if _WORKER_STATE["artifact_sha256"] != job["artifact_sha256"]:
            raise ValueError(
                "the weights artifact this worker loaded is not the one the "
                "run started with. Its files changed during the run."
            )
        joins = _WORKER_STATE["joins"]
        if [t.sha256 for t in joins] != job["join_sha256"]:
            raise ValueError(
                "the join tables this worker loaded are not those the run "
                "started with. Their files changed during the run."
            )
        joined = job["joined"]
        labels = leaf.labels(levels)
        file_joins = [t for t in joins if t.config.at == "file"]
        source_joins = [t for t in joins if t.config.at == "source"]
        file_steps = [(i, st) for i, st in job["steps"] if st.at == "file"]
        source_steps = [(i, st) for i, st in job["steps"] if st.at == "source"]
        missing: dict[str, int] = {}
        bounded: dict[int, int] = {}

        def at_file(frame: pd.DataFrame, path: Path | str) -> pd.DataFrame:
            # each file on its own, before the difference, so a level is
            # transformed before it is differenced. In a store run each
            # variable is such a file, and ``path`` names it.
            if file_joins:
                frame, lacks = join_leaf(frame, labels, file_joins, str(path))
                _add_counts(missing, lacks)
            if file_steps:
                frame, took = apply_steps(
                    frame,
                    file_steps,
                    data_cfg.value_col,
                    stats_cfg.time_col,
                    joined,
                    str(path),
                )
                _add_counts(bounded, took)
            return frame.drop(columns=[t.config.name for t in file_joins])

        units = None
        if operands is not None:
            frame = _store_leaf(
                *operands(), data_cfg, at_file, leaf.values, stats_cfg.time_col
            )
        else:
            frame, units = _read_leaf(
                leaf.path, data_cfg, artifact, joined, labels, stats_cfg.time_col
            )
            frame = at_file(frame, leaf.path)
        # the units the leaf's two files both state, where they were compared
        compared = None
        if leaf.subtract_path is not None:
            frame = _subtract_leaf(
                frame,
                leaf.subtract_path,
                data_cfg,
                artifact,
                joined,
                prepare=lambda other: at_file(other, leaf.subtract_path),
                labels=labels,
                time_col=stats_cfg.time_col,
                units=units,
                leaf_path=leaf.path,
            )
            if units is not None:
                compared = {data_cfg.value_col: units[data_cfg.value_col]}
        for name in labels:
            if name in frame.columns:
                raise ValueError(
                    f"leaf already has a column named {name!r}; tree level "
                    f"names must not collide with leaf columns"
                    + (
                        ". A NetCDF coordinate that holds a tree level is "
                        "declared in [data] level_coords, which checks it "
                        "against the leaf and leaves it out"
                        if data_cfg.format == "netcdf"
                        else ""
                    )
                )
        if source_joins:
            # after the difference, so a joined denominator is not
            # differenced, and at source regions and years, so a ratio is
            # one of totals
            frame, lacks = join_leaf(frame, labels, source_joins, str(leaf.path))
            _add_counts(missing, lacks)
        if source_steps:
            frame, took = apply_steps(
                frame,
                source_steps,
                data_cfg.value_col,
                stats_cfg.time_col,
                joined,
                str(leaf.path),
            )
            _add_counts(bounded, took)
        if source_joins:
            # what no step after this one reads would be a dimension
            frame = frame.drop(
                columns=[
                    t.config.name
                    for t in source_joins
                    if t.config.name != data_cfg.denominator_col
                ]
            )
        join_missing = missing if joins else None
        cells_bounded = {
            str(i): bounded.get(i, 0) for i, st in job["steps"] if st.op == "min"
        } or None
        groups_skipped = {
            str(i): bounded.get(i, 0)
            for i, st in job["steps"]
            if st.op == "recentre" and st.skip_zero is not None
        } or None

        leaf_frame = None
        if artifact is None:
            # passthrough: the leaf's own regions are the product rows,
            # and there is no coverage or mass accounting because no
            # weights were applied
            out_frame = frame
            coverage = None
            targets = None
            said = []
            rel_error = None
        else:
            # the parent says what the weights skip and leave out once
            # for the run
            with _holding_lines() as held:
                applied = apply_weights(
                    artifact,
                    frame,
                    kind=data_cfg.kind,
                    weight=weight,
                    data_version=data_cfg.version,
                    value_col=data_cfg.value_col,
                    denominator_col=data_cfg.denominator_col,
                    policies=policies,
                    group_col=data_cfg.group_col,
                    allow_partial_coverage=job["allow_partial_coverage"],
                )
            id_fields = list(artifact.schema.id_fields)
            # a leaf says the targets it leaves out and those with no
            # basis in any of its years, and no share, since a share is
            # taken over the years of a window, which the leaf does not
            # know
            without_basis = _without_basis(applied.frame, id_fields)
            said = [(kind, line) for kind, line in held if kind != "targets"]
            line = targets_line(
                applied.targets,
                len(artifact.frame[id_fields].drop_duplicates()),
                without_basis=without_basis,
            )
            if line is not None:
                said.append(("targets", line))
            # The share stays on every row, so the window means and the
            # statistics take theirs from the rows they are taken over.
            out_frame = applied.frame
            # a ratio's leaf keeps both sums, for a coarser ratio to be
            # summed from
            if applied.parts is not None:
                leaf_frame = applied.parts
            targets = _leaf_targets(applied.targets, without_basis)
            coverage = applied.coverage.counts
            balance = applied.mass_balance
            rel_error = balance.rel_error if balance is not None else None
        if leaf_frame is None:
            leaf_frame = out_frame
        written = None
        output_file = None
        # a dry run lays its leaf out and writes nothing
        lay_out_only = job.get("lay_out_only", False)
        if leaf.output_path is not None and artifact is None:
            if not lay_out_only:
                # the labels follow the leaf's own columns in the file
                leaf.output_path.parent.mkdir(parents=True, exist_ok=True)
                _labelled(out_frame, labels).to_parquet(leaf.output_path, index=False)
                output_file = {
                    "size": leaf.output_path.stat().st_size,
                    "sha256": leaf_format.file_sha256(leaf.output_path),
                }
        elif leaf.output_path is not None:
            leaf_args = dict(
                targets=_worker_targets(artifact, job["leaf_file"]),
                value_col=data_cfg.value_col,
                # Spelled out as well as digested. A footer cannot be
                # added to later, and a leaf has to say what made it
                # when its manifest is gone.
                identity={
                    "aggregation": job["leaf_file"]["aggregation"],
                    "aggregation_digest": job["leaf_file"]["aggregation_digest"],
                    "levels": labels,
                    # by a root's name and the part below it, so that a
                    # leaf's bytes say nothing of the machine
                    "sources": [
                        rooted(str(source), job["leaf_file"]["roots"])
                        for source in (leaf.path, leaf.subtract_path)
                        if source
                    ],
                },
                targets_per_group=job["leaf_file"]["targets_per_group"],
            )
            written = (
                leaf_format.lay_out_leaf(leaf_frame, **leaf_args).record()
                if lay_out_only
                else leaf_format.write_leaf(
                    leaf_frame, leaf.output_path, **leaf_args
                ).as_dict()
            )
        if not job["reduce"]:
            return {
                "leaf": list(leaf.values),
                "path": str(leaf.path),
                "rows_in": int(len(frame)),
                "rows_out": int(len(out_frame)),
                "rows_zero_denominator": int(len(leaf_frame) - len(out_frame)),
                "rows_reduced": None,
                "coverage": coverage,
                "target_coverage": targets,
                "said": said,
                **({"join_missing": join_missing} if join_missing is not None else {}),
                **({"bounded": cells_bounded} if cells_bounded is not None else {}),
                **({"skipped": groups_skipped} if groups_skipped is not None else {}),
                **({"units": compared} if compared is not None else {}),
                "mass_balance_rel_error": rel_error,
                "output": str(leaf.output_path),
                **({"output_file": output_file} if output_file is not None else {}),
                "worker_peak_gb": round(_peak_rss_gb(), 2),
                "error": None,
                "leaf_file": written,
                "frame": None,
            }

        years = out_frame[stats_cfg.time_col].unique().tolist()
        for lo, hi in stats_cfg.windows:
            _refuse_short_window(f"leaf {'/'.join(leaf.values)}", years, lo, hi)

        # The labels are constant over a leaf. On the frame they would be
        # grouping keys of every row, in the weights and again in the
        # window means, so they go on the reduced rows. A passthrough
        # leaf of the time and the value alone has nothing else to
        # group by, and keeps its labels first.
        labels_first = all(
            c in (stats_cfg.time_col, data_cfg.value_col) for c in out_frame.columns
        )
        windowed = _labelled(out_frame, labels) if labels_first else out_frame
        # a group that covers a window in part has no value in it
        partial = partial_windows(
            windowed,
            time_col=stats_cfg.time_col,
            value_col=data_cfg.value_col,
            windows=stats_cfg.windows,
        )
        reduced = over_whole_windows(
            window_means,
            windowed,
            partial,
            stats_cfg.windows,
            time_col=stats_cfg.time_col,
            value_col=data_cfg.value_col,
            summation=stats_cfg.summation,
        )
        if not labels_first:
            reduced = _labelled(reduced, labels, "window")
        if artifact is None:
            # Dictionary-encode the two high-cardinality repeated string
            # columns before thousands of reduced leaves concatenate in
            # the parent. Categories come out sorted, so every leaf of
            # one tree shares the same dtype and concat keeps it.
            if (
                data_cfg.region_col is not None
                and data_cfg.region_col in reduced.columns
            ):
                reduced[data_cfg.region_col] = reduced[data_cfg.region_col].astype(
                    "category"
                )
            reduced["window"] = reduced["window"].astype("category")
        if _WORKER_STATE.get("model_weights") is not None:
            # one climate model per leaf, so its weight is a constant
            # column here; attaching it per leaf replaces a merge over
            # the full combined frame that dominated end-of-run memory
            value = labels[stats_cfg.model_weight_level]
            reduced["model_weight"] = _WORKER_STATE["model_weights"].weight_of(value)

        return {
            "leaf": list(leaf.values),
            "path": str(leaf.path),
            "rows_in": int(len(frame)),
            "rows_out": int(len(out_frame)),
            "rows_zero_denominator": int(len(leaf_frame) - len(out_frame)),
            "rows_reduced": int(len(reduced)),
            "partial_windows": _partial_named(leaf, partial),
            "coverage": coverage,
            "target_coverage": targets,
            "said": said,
            **({"join_missing": join_missing} if join_missing is not None else {}),
            **({"bounded": cells_bounded} if cells_bounded is not None else {}),
            **({"skipped": groups_skipped} if groups_skipped is not None else {}),
            **({"units": compared} if compared is not None else {}),
            "mass_balance_rel_error": rel_error,
            "output": str(leaf.output_path) if leaf.output_path else None,
            **({"output_file": output_file} if output_file is not None else {}),
            "worker_peak_gb": round(_peak_rss_gb(), 2),
            "error": None,
            "leaf_file": written,
            "frame": reduced,
        }
    except _Refused as refusal:
        return {
            "leaf": list(leaf.values),
            "path": str(leaf.path),
            "error": None,
            "refused": refusal.record,
            "leaf_file": None,
            "frame": None,
        }
    except Exception as e:  # noqa: BLE001 - reported, not swallowed
        return {
            "leaf": list(leaf.values),
            "path": str(leaf.path),
            "error": str(e),
            "leaf_file": None,
            "frame": None,
        }


class _Refused(Exception):
    """A leaf at which the run is refused, with the refusal's record."""

    def __init__(self, record: dict):
        super().__init__(record)
        self.record = record


def _store_leaf(
    store: str,
    frame: pd.DataFrame,
    other: Optional[pd.DataFrame],
    data_cfg: DataConfig,
    at_file: Callable,
    values: tuple[str, ...],
    time_col: str,
) -> pd.DataFrame:
    """A store leaf's frame with the subtracted variable's taken off, row
    for row, each variable taken through ``at_file`` first. The value
    holds the added variable already, where the run adds one. ``store``
    names the store in a message. Raises `_Refused` before anything is
    done with the leaf if either variable is NaN in every cell, the
    value first."""
    value = data_cfg.value_col
    # what the value's column holds, as a message names it
    held = (
        value if data_cfg.add_col is None else f"{value} with {data_cfg.add_col} added"
    )
    # what is left of a store leaf's columns is its region
    regions = frame.drop(
        columns=[c for c in (value, time_col, data_cfg.denominator_col) if c in frame]
    ).drop_duplicates()
    shape = {
        "store": store,
        "cells": int(len(frame)),
        "regions": int(len(regions)),
        "years": int(frame[time_col].nunique()),
    }
    if frame[value].isna().all():
        raise _Refused(
            {
                "leaf": list(values),
                "refusal": 18,
                "variable": held,
                "nan_cells": int(len(frame)),
                **shape,
            }
        )
    if other is not None and other[value].isna().all():
        raise _Refused(
            {
                "leaf": list(values),
                "refusal": 19,
                "variable": data_cfg.subtract_col,
                "nan_cells": int(len(other)),
                **shape,
                "value_col": held,
                "value_nan_cells": int(frame[value].isna().sum()),
            }
        )
    named = f"{held} in {store}"
    refuse_statistics(frame, source=named)
    frame = at_file(frame, named)
    if other is None:
        return frame
    named = f"{data_cfg.subtract_col} in {store}"
    refuse_statistics(other, source=named)
    return _subtract_frames(frame, at_file(other, named), data_cfg, named)


def _process_group(task: tuple) -> list[dict]:
    """The accounting of each leaf of a task of a store run, in the
    task's order, after one read of the selections of all of them. A
    read that fails gives each leaf the error as its own outcome. Each
    outcome holds how many leaves its task held."""
    from cil_regionalization import zarr_io

    group, *rest, read = task
    try:
        held = zarr_io.read_group(read)
    except Exception as e:  # noqa: BLE001 - reported for each leaf
        error = f"read of {_chunk_said(group)} of {read.name} failed: {e}"
        return [
            {
                "leaf": list(leaf.values),
                "path": str(leaf.path),
                "error": error,
                "leaf_file": None,
                "frame": None,
                "task_leaves": len(group),
            }
            for leaf in group
        ]
    outcomes = []
    for i, leaf in enumerate(group):
        frames = functools.partial(_operands, read, held, i)
        outcome = _process_leaf((leaf, *rest), operands=frames)
        outcomes.append({**outcome, "task_leaves": len(group)})
        if outcome.get("refused") is not None:
            # the run stops at this leaf, so the rest of the task is not read
            break
    return outcomes


def _operands(read, held: dict, leaf: int) -> tuple:
    """The store's name and the frames of leaf ``leaf`` of a group read."""
    from cil_regionalization import zarr_io

    return (read.name, *zarr_io.leaf_frames(read, held, leaf))


def _chunk_said(group: Sequence[Leaf]) -> str:
    """The values a task's leaves take along each coordinate they differ
    on, or its one leaf."""
    varying = []
    for place, (coord, _) in enumerate(group[0].selection):
        values = list(dict.fromkeys(leaf.selection[place][1] for leaf in group))
        if len(values) > 1:
            varying.append(f"{coord} chunk {tuple(values)}")
    return " and ".join(varying) or f"leaf {'/'.join(group[0].values)}"


def _group_name(task: tuple) -> str:
    """A task of a store run, as a message names what was in flight."""
    group = task[0]
    first = "/".join(group[0].values)
    return (
        first if len(group) == 1 else f"{first} with {len(group) - 1} more of its task"
    )


def _store_groups(
    cfg: MonteCarloPipelineConfig, plan: PipelinePlan
) -> list[tuple[Leaf, ...]]:
    """The leaves of a store run in tasks, each the leaves of one store
    whose selections fall in one chunk of ``data.value_col`` along every
    dimension they select. The tasks and their leaves are in plan order.
    The grouping comes from the chunk shape, and decides no value."""
    stores = {store.path: store for store in plan.stores}
    tasks: dict[tuple, list[Leaf]] = {}
    for leaf, positions in zip(plan.leaves, _positions(plan)):
        chunks = stores[leaf.path].chunks
        key = (
            leaf.path,
            tuple(
                (dim, i // chunks.get(dim, 1)) for dim, i in sorted(positions.items())
            ),
        )
        tasks.setdefault(key, []).append(leaf)
    return [tuple(leaves) for leaves in tasks.values()]


def _positions(plan: PipelinePlan) -> list[dict]:
    """Each leaf's index along each dimension it selects, in plan order,
    as the dry run found it in the leaf's store."""
    stores = {store.path: store for store in plan.stores}
    taken: dict[Path, int] = {}
    out = []
    for leaf in plan.leaves:
        i = taken.get(leaf.path, 0)
        taken[leaf.path] = i + 1
        out.append(stores[leaf.path].positions[i])
    return out


def _group_read(cfg: MonteCarloPipelineConfig, plan: PipelinePlan, artifact):
    """A function giving what a task of a store run reads, for its
    leaves."""
    from cil_regionalization import zarr_io

    source_keys = list(artifact.schema.source_units.key_columns)
    if len(source_keys) != 1:
        raise ValueError(
            f"a store's region dimension maps onto one source key column, and "
            f"the weights key sources by {source_keys}"
        )
    positions = dict(zip((leaf.values for leaf in plan.leaves), _positions(plan)))
    stores = {store.path: store for store in plan.stores}
    picks = _store_levels(cfg.tree.store)
    axes = tuple(cfg.data.axis_values or ())
    checked = tuple(
        coord
        for level, coord in (cfg.data.level_coords or {}).items()
        if level in picks
    )

    def read(group: tuple[Leaf, ...]) -> "zarr_io.GroupRead":
        store = stores[group[0].path]
        return zarr_io.GroupRead(
            path=str(store.path),
            name=store.name,
            value_col=cfg.data.value_col,
            subtract_col=cfg.data.subtract_col,
            add_col=cfg.data.add_col,
            other_variables=_store_denominator(cfg),
            region_dim=cfg.data.region_dim,
            region_col=source_keys[0],
            positions=tuple(
                tuple(sorted(positions[leaf.values].items())) for leaf in group
            ),
            squeezed=axes + tuple(store.held),
            # a level's coordinate of one value stays on the leaf once it
            # is selected along nothing
            dropped=axes
            + tuple(cfg.data.dropped_labels or ())
            + checked
            + tuple(_store_coords(cfg).values()),
            outside=tuple(store.record["outside_hierarchy"]),
        )

    return read


def _worker_targets(
    artifact: WeightsArtifact, leaf_file: dict
) -> leaf_format.TargetTable:
    """The target table of this worker's artifact, built once. Raises
    if it is not the table the run wrote down before the first leaf."""
    if _WORKER_STATE["targets"] is None:
        targets = leaf_format.TargetTable.from_frame(
            artifact.frame, artifact.schema.id_fields
        )
        if targets.digest != leaf_file["target_digest"]:
            raise ValueError(
                "the targets of the weights artifact this worker loaded are "
                "not those the run started with"
            )
        _WORKER_STATE["targets"] = targets
    return _WORKER_STATE["targets"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cil_regionalization.pipelines.montecarlo",
        description="Aggregate a Monte Carlo tree and summarize the samples.",
    )
    parser.add_argument("config", type=str, help="path to a pipeline TOML")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve the tree and print the plan; touch nothing",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "aggregate", "reduce"],
        default="all",
        help="aggregate writes the leaf files and stops; reduce takes the "
        "statistics from leaf files written before; all (the default) runs "
        "everything",
    )
    parser.add_argument(
        "--verify-leaves",
        action="store_true",
        help="with --stage reduce, hash every leaf file against the leaves "
        "manifest first; reads every byte of every leaf",
    )
    parser.add_argument(
        "--read-every-leaf",
        action="store_true",
        help="with --dry-run, read the structure of every leaf's sources to "
        "plan the reduce's blocks from each, which opens every leaf's files",
    )
    parser.add_argument(
        "--leaves-from",
        default=None,
        help="with --dry-run on a regroup config, the pipeline config whose "
        "aggregate writes the leaves the regroup names, to plan the regroup "
        "before they are written",
    )
    args = parser.parse_args(argv)

    from cil_regionalization.pipelines import combine, delta, regroup

    if Path(args.config).exists() and delta.is_delta_config(args.config):
        # a run over gradient leaves has its own config and its own pass
        if args.read_every_leaf or args.leaves_from is not None or args.verify_leaves:
            parser.error(
                "a delta run plans from what its files state, so it takes "
                "none of --read-every-leaf, --leaves-from and --verify-leaves"
            )
        return delta.main(args)
    if Path(args.config).exists() and delta.is_total_config(args.config):
        # so has a total over two such runs, which only reduces
        if args.read_every_leaf or args.leaves_from is not None or args.verify_leaves:
            parser.error(
                "a total over delta runs reads leaves already written, so it "
                "takes none of --read-every-leaf, --leaves-from and "
                "--verify-leaves"
            )
        return delta.main_total(args)
    if Path(args.config).exists() and combine.is_combine_config(args.config):
        # a combination of runs has its own config and only reduces
        if args.read_every_leaf or args.leaves_from is not None:
            parser.error(
                "a combine reads leaves already written, so it takes "
                "neither --read-every-leaf nor --leaves-from"
            )
        return combine.main(args)
    if Path(args.config).exists() and regroup.is_regroup_config(args.config):
        # so has a regroup of one run's targets
        return regroup.main(args)
    if args.leaves_from is not None:
        parser.error("--leaves-from goes with a regroup config")
    cfg = load_pipeline_config(args.config)
    if args.dry_run:
        plan = run_pipeline(
            cfg,
            dry_run=True,
            stage=args.stage,
            read_every_leaf=args.read_every_leaf,
        )
        print(plan.summary())
        return 1 if plan.missing or plan.refusals else 0

    if args.read_every_leaf:
        parser.error("--read-every-leaf goes with --dry-run")
    result = run_pipeline(cfg, stage=args.stage, verify_leaves=args.verify_leaves)
    done = "reduced" if args.stage == "reduce" else "aggregated"
    print(
        f"pipeline: {len(result.leaf_reports)} leaves {done}; "
        + (
            f"statistics rows={len(result.stats)}"
            if result.stats is not None
            else "no statistics at stage aggregate"
        )
    )
    for kind_, path in result.paths.items():
        print(f"  wrote {kind_}: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
