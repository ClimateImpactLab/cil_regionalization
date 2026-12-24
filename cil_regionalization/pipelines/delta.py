"""A run over delta-method leaves, the trees that hold parameter
uncertainty as gradients and not as draws.

A leaf is one combination of the tree's levels and has files in two
trees. The gradient tree holds, for each region and year, the derivative
of the impact with respect to each regression coefficient, with the
coefficients' covariance and the variance the two give. The central
tree holds the point estimate of the same run of the same model. Each
has a histclim sibling where the run takes a difference. Where the
response is linear in the coefficients the config can declare that
instead of a central tree, and the central value is the regression's
coefficients times the gradient.

The config declares both trees, the weights, the joins and steps that
value a cell, the sources it leaves out, how a target with no people is
found, and the statistics of the mixture over the climate models. A dry
run reads what every file states of itself and says, before any leaf is
aggregated, what the run would refuse.

The aggregate takes each leaf to its targets. It values every cell
before the weights, takes the mean over each window, and writes for
each target and window the central value and the gradient, so that a
variance is formed from the gradient at the target and never summed
over regions. A ratio, a valued impact over a denominator such as GDP,
is taken year by year, each target's numerators summed over its
denominators summed, and a window's share and gradient are the means
of those over its years. The central value goes through `apply_weights`, which
decides the targets, and the gradient through `aggregate_gradient`,
and a leaf is refused where the two give the central value two sums.

The reduce mixes the models. Each model of a scenario is a normal with
its leaf's central value and the variance g V g' of its gradient at the
target, and the statistics are the mean and the quantiles of the
mixture of those normals by the models' weights.

A total sums two runs, two fuels say, from the leaves each wrote. Model
by model the central values add and the variances add, which holds only
where the coefficients of the two have no covariance between them. No
leaf holds that covariance, so the total's config declares it zero and
names where the declaration comes from.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, model_validator

from cil_regionalization import leaves as leaf_format
from cil_regionalization.apply import (
    _KIND_TO_DIRECTION,
    DENOMINATOR_COLUMN,
    NUMERATOR_COLUMN,
    SHARE_COLUMN,
    ZERO_DENOMINATOR,
    _check_version_agreement,
    _load_hashed,
    WeightsArtifact,
    apply_weights,
)
from cil_regionalization.config import SourceUnitPolicies, _Strict
from cil_regionalization import gradients as gradient_functions
from cil_regionalization.gradients import (
    NEGATIVE_VARIANCE_TOLERANCE,
    GradientFile,
    NegativeVariance,
    _by_name,
    aggregate_gradient,
    window_gradient,
)
from cil_regionalization.joins import (
    JoinConfig,
    JoinTable,
    check_up_front,
    join_leaf,
    load_table,
)
from cil_regionalization.manifest import collect_package_versions, file_record
from cil_regionalization.model_weights import read_model_weights
from cil_regionalization.roots import (
    check_paths,
    check_roots,
    declare_config_root,
    places,
    under_roots,
)
from cil_regionalization.pipelines.montecarlo import (
    PipelineWeightsRef,
    RunConfig,
    WarmingLevelsConfig,
    _accepted,
    _partial_coverage_accepted,
    _read_toml,
    _resolved,
    levels_of_members,
)
from cil_regionalization.warming_levels import WarmingLevels
from cil_regionalization.resident import peak_resident_bytes
from cil_regionalization.schema import (
    method_column,
    raw_column,
    require_normalization,
    weight_column,
)
from cil_regionalization.stats import _quantile_label, _window_label, mixture_quantile
from cil_regionalization.validate import SourceCoverageReport, check_source_coverage
from cil_regionalization.steps import StepConfig
from cil_regionalization.workers import StopAfterInFlight, run_in_waves

# What a file states of its units is a text, or False where it states
# none. A silence the run relies on is declared like a statement.
UnitsStated = Union[Literal[False], str]


class DeltaNames(_Strict):
    """What only a gradient file has, by the names its variables go
    under. ``gradient_col`` holds the gradients, coefficient by year by
    region, ``covariance_col`` the coefficients' covariance, and
    ``stored_variance_col`` the variance the file itself formed from the
    two, which a run only checks against. ``gradient_units_stated`` is
    what ``gradient_col`` states of its units, False where it states
    none, and a file that states anything else is refused."""

    gradient_col: str = Field(min_length=1)
    coefficient_dim: str = Field(min_length=1)
    covariance_col: str = Field(min_length=1)
    stored_variance_col: str = Field(min_length=1)
    gradient_units_stated: UnitsStated


class TreeFiles(_Strict):
    """Where one of a delta run's two trees is. A leaf's file is at
    ``root/<v1>/.../<vN>/filename``, and ``subtract_filename`` names the
    sibling whose values are taken off it."""

    root: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    subtract_filename: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _two_files(self) -> "TreeFiles":
        if self.subtract_filename == self.filename:
            raise ValueError(
                "subtract_filename equals filename. Subtracting a file from "
                "itself gives zero everywhere."
            )
        return self


class CentralFromCoefficients(_Strict):
    """The central value of each region and year taken from the
    gradient tree alone, as the regression's coefficients times the
    gradient, where no tree of point estimates is read. That holds only
    where the response is linear in the coefficients, each coefficient
    times a term in which no coefficient enters, which is a property of
    the model and not of the files: ``response = "linear"`` declares it,
    and ``response_source`` says in words where the declaration comes
    from. ``csvv`` is the regression's file. Its ``gamma`` line is the
    coefficients, and every gradient file has to hold its ``gammavcv`` as
    float32 for its covariance, or the leaf is refused. Its sha256 is
    recorded."""

    csvv: str = Field(min_length=1)
    response: Literal["linear"]
    response_source: str = Field(min_length=1)


class DeltaTreeConfig(_Strict):
    """The two trees of a delta run. ``levels`` and ``expect`` are
    declared once and read by both, so the two cannot be declared apart,
    and the leaves are every combination of the values. ``gradient`` is
    the delta-method tree and ``central`` the tree of point estimates.
    ``central_from_coefficients`` takes the central value from the
    gradient tree and the regression's coefficients in place of
    ``central``, and a config declares one of the two."""

    levels: list[str] = Field(min_length=1)
    expect: dict[str, list[str]]
    gradient: TreeFiles
    central: Optional[TreeFiles] = None
    central_from_coefficients: Optional[CentralFromCoefficients] = None

    @model_validator(mode="after")
    def _coherent(self) -> "DeltaTreeConfig":
        if set(self.expect) != set(self.levels):
            raise ValueError(
                f"tree.expect keys {sorted(self.expect)} must match "
                f"tree.levels {self.levels} exactly"
            )
        for level, values in self.expect.items():
            if not values:
                raise ValueError(f"tree.expect.{level} must list at least one value")
            if len(set(values)) != len(values):
                raise ValueError(f"tree.expect.{level} lists a value twice")
        if (self.central is None) == (self.central_from_coefficients is None):
            raise ValueError(
                "tree declares both central and central_from_coefficients, or "
                "neither. A run takes its central value from a tree of point "
                "estimates or from the coefficients, and from one of the two."
            )
        if self.central is None:
            return self
        one = self.gradient.subtract_filename is None
        other = self.central.subtract_filename is None
        if one != other:
            raise ValueError(
                "tree.gradient and tree.central have to both name a "
                "subtract_filename or both name none. A gradient of a "
                "difference beside a central value of a level is of no run."
            )
        return self


class DeltaDataConfig(_Strict):
    """What the files of the two trees hold. ``format``, ``region_dim``
    and ``region_labels`` are of both trees. ``value_col`` is the point
    estimate in the central tree's files. ``kind`` is "extensive" for a
    total and "intensive" for a rate, and ``version`` the version of the
    sources. ``kind = "ratio"`` divides a total by a total, both summed
    to the target with the same weights, year by year: ``denominator_col``
    names the [[join]] that holds each region's denominator, and the
    leaf holds the mean over a window of each year's ratio, with the mean
    of the target's denominator beside it. A window with a year whose
    denominator sums to zero has no ratio there, and is left out for that
    target. ``units_stated`` is what ``value_col`` states of its units,
    False where it states none, and a file that states anything else is
    refused. ``value_col`` and ``units_stated`` are of a central tree,
    and a run that takes its central value from the coefficients reads
    no such file and declares neither. ``units`` is what the values are.
    It is recorded, and nothing is converted by it."""

    format: Literal["netcdf"]
    region_dim: str = Field(min_length=1)
    region_labels: str = Field(min_length=1)
    value_col: Optional[str] = Field(default=None, min_length=1)
    kind: Literal["extensive", "intensive", "ratio"]
    denominator_col: Optional[str] = Field(default=None, min_length=1)
    version: str = Field(min_length=1)
    units_stated: Optional[UnitsStated] = None
    units: str = Field(min_length=1)

    @model_validator(mode="after")
    def _denominator(self) -> "DeltaDataConfig":
        if self.kind == "ratio" and self.denominator_col is None:
            raise ValueError(
                "data.kind = 'ratio' names its denominator in "
                "data.denominator_col, the [[join]] whose value each region's "
                "numerator is set over, both summed to the target alike."
            )
        if self.kind != "ratio" and self.denominator_col is not None:
            raise ValueError(
                f"data.denominator_col is a ratio's, and data.kind is {self.kind!r}."
            )
        return self


class SourceLeftOut(_Strict):
    """A source the run leaves out, by its id, and the reason."""

    id: str = Field(min_length=1)
    why: str = Field(min_length=1)


class SourcesConfig(_Strict):
    """The sources a run leaves out. Each is named, with its reason, and
    a source with no value in a join that is not named here is
    refused."""

    left_out: list[SourceLeftOut] = Field(default_factory=list)

    @model_validator(mode="after")
    def _named_once(self) -> "SourcesConfig":
        ids = [s.id for s in self.left_out]
        twice = sorted({i for i in ids if ids.count(i) > 1})
        if twice:
            raise ValueError(f"sources.left_out names {twice} twice")
        return self


class TargetsConfig(_Strict):
    """How a target with no people is found and what happens to it.
    ``people`` names the join that counts a target's people over the
    run's years. ``no_people`` is the policy, and "leave out" is the one
    there is. ``no_people_by`` is the measure that decides. "weights"
    is the weights table's own count behind the run's weight, its raw
    column, summed over a target's rows, and "join" is the join named
    in ``people``, summed over the run's years and taken to the target
    by the weights. The two measures can disagree, and the manifest
    holds what each finds whichever decides."""

    people: str = Field(min_length=1)
    no_people: Literal["leave out"]
    no_people_by: Literal["weights", "join"]


def _warming_coherent(stats) -> None:
    """Raise where the statistics of ``stats``, a run's or a total's,
    weigh their members or name no models under
    ``[stats.warming_levels]``, or name models or no weights without
    it."""
    warming = stats.warming_levels
    if warming is None:
        missing = [
            name
            for name in ("model_weights", "model_weight_level")
            if getattr(stats, name) is None
        ]
        if missing:
            raise ValueError(
                f"stats declares no {' or '.join(missing)}, which statistics "
                f"over calendar windows have, or [stats.warming_levels] in "
                f"their place"
            )
        if stats.model_dims is not None:
            raise ValueError(
                "stats.model_dims names the models counted at a warming "
                "level, and the statistics are over calendar windows"
            )
        return
    weighted = [
        name
        for name in ("model_weights", "model_weight_level", "model_weight_names")
        if getattr(stats, name)
    ]
    if weighted:
        raise ValueError(
            f"stats.{', stats.'.join(weighted)} weigh the members, and at a "
            f"warming level the members count alike, as in a montecarlo run"
        )
    if stats.model_dims is None or any(
        name not in warming.member for name in stats.model_dims
    ):
        raise ValueError(
            f"stats.model_dims {stats.model_dims} names the columns of "
            f"stats.warming_levels.member {warming.member} that make a "
            f"model, counted beside the members at a level"
        )
    spans = [tuple(period.impact_span) for period in warming.periods]
    if len(set(spans)) != len(spans):
        raise ValueError(
            "two periods of stats.warming_levels have one impact span. A "
            "period's impact span is a window of the run, and each window "
            "has its rows once."
        )


class DeltaStatsConfig(_Strict):
    """The statistics of the mixture over the climate models.
    ``sample_dims`` is the one level whose members are mixed, and it is
    ``model_weight_level``. The weights of the members mixed in a target
    and window are rescaled to sum to one. ``windows`` are whole years,
    both ends included, and every leaf has to hold every year of each.

    ``[stats.warming_levels]`` takes warming levels in place of calendar
    windows, with the settings and code of the montecarlo pipeline's
    (`WarmingLevelsConfig`): in each period a member, one series of the
    temperature table, is at the level whose band holds its mean, and
    the period's windows are its impact span for every member. The run's
    windows are then the periods' impact spans, and ``stats.windows`` is
    refused. ``sample_dims`` is the member, ``warming_levels.member``,
    each column of it a tree level. At each level and period the
    members there are mixed counting alike, so model weights are
    refused, as in a montecarlo run. ``model_dims`` names the member's
    columns that make a model: the statistics give ``n_members``, the
    members mixed, and ``n_models``, the distinct models among them."""

    sample_dims: list[str] = Field(min_length=1)
    time_col: str = Field(min_length=1)
    windows: Optional[list[tuple[int, int]]] = Field(default=None, min_length=1)
    include_mean: bool
    quantiles: list[float] = Field(min_length=1)
    model_weights: Optional[str] = Field(default=None, min_length=1)
    model_weight_level: Optional[str] = Field(default=None, min_length=1)
    model_weight_names: dict[str, str] = Field(default_factory=dict)
    model_dims: Optional[list[str]] = Field(default=None, min_length=1)
    warming_levels: Optional[WarmingLevelsConfig] = None

    @property
    def run_windows(self) -> list[tuple[int, int]]:
        """The windows the leaves are of: ``windows``, or under warming
        levels each period's impact span, in the order of the periods."""
        if self.warming_levels is None:
            return [tuple(window) for window in self.windows]
        return [tuple(period.impact_span) for period in self.warming_levels.periods]

    @model_validator(mode="after")
    def _coherent(self) -> "DeltaStatsConfig":
        _warming_coherent(self)
        if self.warming_levels is None:
            if self.windows is None:
                raise ValueError(
                    "stats declares no windows, which statistics over calendar "
                    "windows have, or [stats.warming_levels] in their place"
                )
            if self.sample_dims != [self.model_weight_level]:
                raise ValueError(
                    f"stats.sample_dims {self.sample_dims} is not "
                    f"[stats.model_weight_level] ({self.model_weight_level!r}). A "
                    f"mixture is over the members the weights are of."
                )
        else:
            if self.windows is not None:
                raise ValueError(
                    "stats.windows and [stats.warming_levels] are given together. "
                    "Under warming levels the windows are the periods' impact "
                    "spans."
                )
            if self.sample_dims != list(self.warming_levels.member):
                raise ValueError(
                    f"stats.sample_dims {self.sample_dims} is not "
                    f"stats.warming_levels.member {self.warming_levels.member}. "
                    f"The members mixed at a level are the temperature table's "
                    f"series."
                )
        for lo, hi in self.run_windows:
            if lo > hi:
                raise ValueError(f"stats.windows: {[lo, hi]} starts after it ends")
        if len(set(self.run_windows)) != len(self.run_windows):
            raise ValueError("stats.windows lists a window twice")
        bad = [q for q in self.quantiles if not 0 < q < 1]
        if bad:
            raise ValueError(f"stats.quantiles {bad} are not between 0 and 1")
        if len(set(self.quantiles)) != len(self.quantiles):
            raise ValueError("stats.quantiles lists a quantile twice")
        return self


class DeltaPolicies(_Strict):
    """What a delta run does with a source that cannot take part in the
    weights. Each key is "error" or "skip". "error" refuses the run in
    its plan, naming the sources, and "skip" leaves them out and lists
    them in the manifest. ``on_unmatched`` is for a region of the leaves
    that is no source of the weights, whose value reaches no target.
    ``on_absent_from_data`` is for a source of the weights that the
    leaves do not hold, whose targets lose what the weights gave them.

    A source whose weights are all zero or NaN has no key here. In a
    rate it has no say, as a region with no people has none in a mean
    over people, and the manifest lists it. In a total its value
    reaches no target, so the plan refuses it until the config names it
    in ``[[sources.left_out]]`` with its reason."""

    on_unmatched: Literal["error", "skip"] = "error"
    on_absent_from_data: Literal["error", "skip"] = "error"

    @model_validator(mode="before")
    @classmethod
    def _no_key_for_no_weight(cls, given):
        if isinstance(given, dict) and "on_zero_weight" in given:
            raise ValueError(
                "policies.on_zero_weight is not a key of a delta run. A source "
                "with no weight in any row has no say in a rate, and is listed "
                "in the manifest. In a total its value reaches no target, and "
                "the run names it in [[sources.left_out]] with its reason."
            )
        return given


class DeltaOutputConfig(_Strict):
    """Where a delta run or a total writes, and the name its files
    take."""

    dir: str = Field(min_length=1)
    stem: str = Field(min_length=1)


class DeltaWeightsRef(PipelineWeightsRef):
    """The weights of a delta run, the montecarlo pipeline's.

    A table built against targets that do not hold every source unit
    whole records the units they hold in part, by the share of each
    unit's own area that lies in the targets. Such a unit's weights sum
    to one over that part, so its whole value goes to the targets it
    meets. A run is refused on a table that records any, unless
    ``partial_coverage`` declares how many it accepts and how small a
    share, and the table holds no more and none smaller.

    ``group_by`` names leading id fields of the table that its targets
    are grouped by. A source's weight in a group is the sum of its weights
    in the group's targets, and so is its raw weight, and the run
    aggregates each source straight into the group: an ADM1 table
    grouped by ``["GID_0"]`` gives countries. That is a montecarlo
    regroup in another order, which sums a group's targets year by year
    and a ratio's two sides apart: the targets' weighted sums add to the
    weighted sum under the summed weights, for a value and for each
    coefficient of a gradient alike. A delta leaf keeps no year, so a
    group of a ratio cannot be formed from leaves. Only a per_source
    table is grouped, whose weights sum to one over a source's targets
    and still do over its groups, and the partial coverage it records
    holds unchanged, since a source's share in all its targets together
    is its share in all its groups."""

    group_by: Optional[list[str]] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _each_field_once(self) -> "DeltaWeightsRef":
        by = self.group_by or []
        if any(not name for name in by) or len(set(by)) != len(by):
            raise ValueError(
                f"weights.group_by names id fields of the table, each once: {by}"
            )
        return self


class DeltaPipelineConfig(_Strict):
    """The config of a delta run, read by `cilreg pipeline` when it has
    a ``[delta]`` table. One run takes one pair of trees and one weights
    table.

    ``[weights]`` is the montecarlo pipeline's, with the partial
    coverage it accepts of its table under ``[weights.partial_coverage]``,
    and is judged by the same code before any leaf is read. Its
    ``group_by`` groups the table's targets, as `DeltaWeightsRef` says.
    ``[[join]]`` and ``[[step]]`` are the montecarlo pipeline's, and
    value each cell before the weights. A gradient passes only through a
    step that scales every cell by a number that does not depend on the
    cell, so a step has to multiply, or divide by a constant, at
    "source". A join is made at "source" and has to hold a value for
    every source and year the run takes, since a cell with no factor
    has no value. A source the tables cannot value is named in
    ``[[sources.left_out]]`` with its reason."""

    delta: DeltaNames
    tree: DeltaTreeConfig
    data: DeltaDataConfig
    weights: DeltaWeightsRef
    join: list[JoinConfig] = Field(default_factory=list)
    step: list[StepConfig] = Field(default_factory=list)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    targets: TargetsConfig
    stats: DeltaStatsConfig
    policies: DeltaPolicies = Field(default_factory=DeltaPolicies)
    output: DeltaOutputConfig
    run: RunConfig = Field(default_factory=RunConfig)
    # where this machine keeps what the run reads, each a name and an
    # absolute path, and in no identity
    roots: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _paths_under_roots(self) -> "DeltaPipelineConfig":
        check_roots(self.roots)
        check_paths(self.roots, self.read_paths())
        return self

    def read_paths(self) -> dict[str, Optional[str]]:
        """Every path the run reads, by the setting that names it. Each
        rooted one has to lie under a declared root."""
        central = self.tree.central
        coefficients = self.tree.central_from_coefficients
        return {
            "weights.dir": self.weights.dir,
            "tree.gradient.root": self.tree.gradient.root,
            **({"tree.central.root": central.root} if central is not None else {}),
            **(
                {"tree.central_from_coefficients.csvv": coefficients.csvv}
                if coefficients is not None
                else {}
            ),
            **(
                {"stats.model_weights": self.stats.model_weights}
                if self.stats.model_weights is not None
                else {}
            ),
            **(
                {"stats.warming_levels.gmst": self.stats.warming_levels.gmst}
                if self.stats.warming_levels is not None
                else {}
            ),
            **{f"the path of join {j.name!r}": j.path for j in self.join},
        }

    @model_validator(mode="after")
    def _coherent(self) -> "DeltaPipelineConfig":
        declared = [
            key
            for key in ("value_col", "units_stated")
            if getattr(self.data, key) is not None
        ]
        if self.tree.central is not None and len(declared) < 2:
            raise ValueError(
                "data.value_col and data.units_stated name the point estimate "
                "in the central tree's files and what it states of its units, "
                "and a run that reads tree.central declares both."
            )
        if self.tree.central is None and declared:
            raise ValueError(
                f"data declares {' and '.join(declared)}, which are of the "
                f"files of a central tree, and the run takes its central value "
                f"from tree.central_from_coefficients and reads no such file."
            )
        if self.delta.gradient_col == self.data.value_col:
            raise ValueError(
                f"delta.gradient_col and data.value_col are both "
                f"{self.data.value_col!r}. A delta run tells a gradient file "
                f"from a file of point estimates by the name of the gradient, "
                f"so the point estimate cannot go under it."
            )
        if self.stats.warming_levels is None:
            level = self.stats.model_weight_level
            if level not in self.tree.levels:
                raise ValueError(
                    f"stats.model_weight_level {level!r} is not one of tree.levels "
                    f"({self.tree.levels})"
                )
        else:
            stray = [
                name
                for name in self.stats.warming_levels.member
                if name not in self.tree.levels
            ]
            if stray:
                raise ValueError(
                    f"stats.warming_levels.member {stray} are not tree.levels "
                    f"({self.tree.levels}). A leaf's member is read off its "
                    f"levels."
                )
        names = [j.name for j in self.join]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"join names {twice} are used twice")
        for join in self.join:
            if join.at != "source":
                raise ValueError(
                    f"join {join.name!r} is made at {join.at!r}. A delta run "
                    f"joins at 'source', on the difference of a leaf's files."
                )
            if join.on_missing != "error":
                raise ValueError(
                    f"join {join.name!r} declares on_missing = "
                    f"{join.on_missing!r}. A cell with no factor has no value, "
                    f"so a delta run takes none. Name each source the table "
                    f"cannot value in [[sources.left_out]], with its reason."
                )
        for place, step in enumerate(self.step, 1):
            scales = step.op == "multiply" or (
                step.op == "divide" and step.constant is not None
            )
            if not scales or step.at != "source":
                raise ValueError(
                    f"step {place} ({step.op} at {step.at}) is not one a "
                    f"gradient passes through. A gradient passes only through "
                    f"a step that scales every cell by a number that does not "
                    f"depend on the cell. Multiply by a joined column or a "
                    f"constant, or divide by a constant, at 'source'."
                )
            if step.by is not None and step.by not in names:
                raise ValueError(
                    f"step {place} ({step.op} at {step.at}) reads {step.by!r}, "
                    f"which is not a join. A step reads a column a [[join]] adds."
                )
        if self.targets.people not in names:
            raise ValueError(
                f"targets.people {self.targets.people!r} is not a join. It "
                f"names the [[join]] that counts a target's people."
            )
        denominator = self.data.denominator_col
        if denominator is not None and denominator not in names:
            raise ValueError(
                f"data.denominator_col {denominator!r} is not a join. It names "
                f"the [[join]] that holds each region's denominator."
            )
        return self


class TotalRuns(_Strict):
    """The runs a total sums, each by the path of its leaves manifest,
    and what the sum rests on. ``cross_covariance`` is the covariance
    between the two runs' coefficients, and "zero" is the one value
    there is, since the variances of the two add only then. No leaf
    holds that covariance, so it is declared and not read, and
    ``cross_covariance_source`` says in words where the declaration
    comes from. Both are recorded."""

    runs: list[str]
    cross_covariance: Literal["zero"]
    cross_covariance_source: str = Field(min_length=1)

    @model_validator(mode="after")
    def _two(self) -> "TotalRuns":
        if len(self.runs) != 2:
            raise ValueError(
                f"total.runs names {len(self.runs)} runs. A total is over two."
            )
        return self


class TotalStatsConfig(_Strict):
    """The statistics of a total's mixture over the climate models,
    with the keys a delta run's ``[stats]`` has for its reduce, and
    ``[stats.warming_levels]`` and ``model_dims`` as a run's, the
    windows of the two runs being the periods' impact spans."""

    include_mean: bool
    quantiles: list[float] = Field(min_length=1)
    model_weights: Optional[str] = Field(default=None, min_length=1)
    model_weight_level: Optional[str] = Field(default=None, min_length=1)
    model_weight_names: dict[str, str] = Field(default_factory=dict)
    model_dims: Optional[list[str]] = Field(default=None, min_length=1)
    warming_levels: Optional[WarmingLevelsConfig] = None

    @model_validator(mode="after")
    def _coherent(self) -> "TotalStatsConfig":
        _warming_coherent(self)
        bad = [q for q in self.quantiles if not 0 < q < 1]
        if bad:
            raise ValueError(f"stats.quantiles {bad} are not between 0 and 1")
        if len(set(self.quantiles)) != len(self.quantiles):
            raise ValueError("stats.quantiles lists a quantile twice")
        return self


class DeltaTotalConfig(_Strict):
    """The config of a total over two delta runs, read by `cilreg
    pipeline` when it has a ``[total]`` table. A total aggregates
    nothing. It reads the leaves the two runs wrote and is refused
    where the runs differ in their levels, their models and scenarios,
    their windows, their kind of value or their weights table, or where
    a model's two leaves keep other targets."""

    total: TotalRuns
    stats: TotalStatsConfig
    output: DeltaOutputConfig
    # where this machine keeps what the run reads, each a name and an
    # absolute path, and in no identity
    roots: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _paths_under_roots(self) -> "DeltaTotalConfig":
        check_roots(self.roots)
        check_paths(self.roots, self.read_paths())
        return self

    def read_paths(self) -> dict[str, Optional[str]]:
        """Every path the run reads, by the setting that names it. Each
        rooted one has to lie under a declared root."""
        return {
            **{f"total.runs[{i}]": run for i, run in enumerate(self.total.runs)},
            **(
                {"stats.model_weights": self.stats.model_weights}
                if self.stats.model_weights is not None
                else {}
            ),
            **(
                {"stats.warming_levels.gmst": self.stats.warming_levels.gmst}
                if self.stats.warming_levels is not None
                else {}
            ),
        }


def is_total_config(path: str | Path) -> bool:
    """Whether the TOML at ``path`` is the config of a total over delta
    runs, by its ``[total]`` table."""
    return "total" in _read_toml(Path(path))


def load_total_config(path: str | Path) -> DeltaTotalConfig:
    """The validated config of a total's TOML. A relative path in it
    resolves against the config file's folder. Raises if the file does
    not exist."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"total config not found: {p}")
    data = _read_toml(p)
    relative: list[str] = []
    total = data.get("total")
    if isinstance(total, dict) and isinstance(total.get("runs"), list):
        total["runs"] = [
            _resolved(run, p.parent, relative) if isinstance(run, str) else run
            for run in total["runs"]
        ]
    for section, key in (("stats", "model_weights"), ("output", "dir")):
        block = data.get(section)
        if isinstance(block, dict) and isinstance(block.get(key), str):
            block[key] = _resolved(
                block[key], p.parent, None if section == "output" else relative
            )
    warming = _warming_block(data)
    if isinstance(warming.get("gmst"), str):
        warming["gmst"] = _resolved(warming["gmst"], p.parent, relative)
    declare_config_root(data, p.parent, relative)
    return DeltaTotalConfig.model_validate(data)


def _warming_block(data: dict) -> dict:
    """The ``[stats.warming_levels]`` table of a config read, or an empty
    one."""
    stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
    warming = stats.get("warming_levels")
    return warming if isinstance(warming, dict) else {}


def is_delta_config(path: str | Path) -> bool:
    """Whether the TOML at ``path`` is a delta config, by its ``[delta]``
    table."""
    return "delta" in _read_toml(Path(path))


def load_delta_config(path: str | Path) -> DeltaPipelineConfig:
    """The validated config of a delta TOML. A relative path in it
    resolves against the config file's folder, as in a pipeline config.
    Raises if the file does not exist."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"delta config not found: {p}")
    data = _read_toml(p)
    relative: list[str] = []

    def resolve(block, key: str, read: bool = True) -> None:
        if isinstance(block, dict) and isinstance(block.get(key), str):
            block[key] = _resolved(block[key], p.parent, relative if read else None)

    tree = data.get("tree") if isinstance(data.get("tree"), dict) else {}
    for block, key in (
        (data.get("weights"), "dir"),
        (tree.get("gradient"), "root"),
        (tree.get("central"), "root"),
        (tree.get("central_from_coefficients"), "csvv"),
        (data.get("stats"), "model_weights"),
        (_warming_block(data), "gmst"),
    ):
        resolve(block, key)
    resolve(data.get("output"), "dir", read=False)
    for entry in data.get("join") or []:
        resolve(entry, "path")
    declare_config_root(data, p.parent, relative)
    return DeltaPipelineConfig.model_validate(data)


@dataclass(frozen=True)
class DeltaLeaf:
    """One combination of the levels, with its files in the two trees.
    The histclim siblings are None where the run takes no difference,
    and the central tree's files are None where the run takes its
    central value from the coefficients."""

    values: tuple[str, ...]
    gradient: Path
    gradient_subtract: Optional[Path]
    central: Optional[Path]
    central_subtract: Optional[Path]

    @property
    def name(self) -> str:
        return "/".join(self.values)

    def files(self) -> dict[str, Path]:
        """The leaf's files by what each is, in the order they are read."""
        found = {
            "the gradient tree's file": self.gradient,
            "the gradient tree's histclim file": self.gradient_subtract,
            "the central tree's file": self.central,
            "the central tree's histclim file": self.central_subtract,
        }
        return {what: path for what, path in found.items() if path is not None}


@dataclass
class DeltaPlan:
    """What a delta run would read and do. ``refusals`` holds every
    reason the run would be refused for, each naming its leaf or its
    key, and a plan with one is not run. ``kept`` is the regions of the
    leaves less the sources the config leaves out, once `plan_delta`
    has read them."""

    leaves: list[DeltaLeaf]
    years: list[int]
    notes: list[str] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{len(self.leaves)} leaves, {len(self.years)} years"]
        lines += self.notes
        lines += [f"REFUSED: {reason}" for reason in self.refusals]
        return "\n".join(lines)


def resolve_delta_plan(cfg: DeltaPipelineConfig) -> DeltaPlan:
    """The leaves of ``cfg`` and the years its windows take, with no file
    opened."""
    tree = cfg.tree
    leaves = []
    for values in itertools.product(*(tree.expect[level] for level in tree.levels)):

        def at(files: Optional[TreeFiles], name: Optional[str]) -> Optional[Path]:
            if files is None or name is None:
                return None
            return Path(files.root).joinpath(*values, name)

        central = tree.central
        leaves.append(
            DeltaLeaf(
                values=tuple(values),
                gradient=at(tree.gradient, tree.gradient.filename),
                gradient_subtract=at(tree.gradient, tree.gradient.subtract_filename),
                central=at(central, central and central.filename),
                central_subtract=at(central, central and central.subtract_filename),
            )
        )
    years = sorted({y for lo, hi in cfg.stats.run_windows for y in range(lo, hi + 1)})
    return DeltaPlan(leaves=leaves, years=years)


def _stated(variable) -> UnitsStated:
    """What a NetCDF variable states of its units, False where it has no
    such attribute."""
    return str(variable.getncattr("units")) if "units" in variable.ncattrs() else False


def _said(stated: UnitsStated) -> str:
    return "no units" if stated is False else repr(stated)


# The files one reader takes before new readers are started.
_FILES_PER_READER = 64


def _no_setup() -> None:
    """A reader of a plan needs nothing set up."""


def _covariance_sha256(matrix: np.ndarray) -> str:
    """The hash of a covariance as a file stores it, by its type and
    its bytes."""
    return hashlib.sha256(
        str(matrix.dtype).encode() + np.ascontiguousarray(matrix).tobytes()
    ).hexdigest()


def _describe(task: tuple) -> dict:
    """What one file states of itself, which is its years, its regions,
    and for each variable asked of it its dimensions and the units it
    states. A gradient file adds its coefficients and the hash of its
    covariance. No value of the gradient is read. A file that is refused
    gives under "refused" what a refusal says after the file's name, and
    does not raise. A file of the other tree is refused before anything
    else is asked of it."""
    path, names = task
    try:
        import netCDF4
    except ImportError as error:
        raise ImportError(
            "a delta run reads NetCDF leaves with netCDF4, which the [netcdf] "
            "extra installs. Install cil_regionalization[netcdf] before the run."
        ) from error
    found: dict = {"path": str(path), "what": names["what"]}
    try:
        with netCDF4.Dataset(path) as ds:
            if (names["gradient"] in ds.variables) != names["gradient_tree"]:
                found["refused"] = names["of_the_other_tree"]
                return found
            covariance = names.get("covariance")
            asked = [names["time"], names["region_labels"], *names["variables"]]
            asked += [] if covariance is None else [covariance]
            absent = [n for n in asked if n not in ds.variables]
            if absent:
                found["refused"] = f"is refused, since it has no variable {absent}."
                return found
            coefficient = names.get("coefficient")
            if coefficient is not None and coefficient not in ds.dimensions:
                found["refused"] = (
                    f"is refused, since it has no dimension {coefficient!r}."
                )
                return found
            held = ds.variables[names["time"]][:]
            if np.ma.is_masked(held):
                found["refused"] = (
                    f"is refused, since its {names['time']} has a missing value."
                )
                return found
            found["years"] = [int(y) for y in np.ma.getdata(held)]
            found["regions"] = [str(r) for r in ds.variables[names["region_labels"]][:]]
            found["variables"] = {
                n: {
                    "dims": list(ds.variables[n].dimensions),
                    "units": _stated(ds.variables[n]),
                }
                for n in names["variables"]
            }
            if covariance is not None:
                matrix = np.asarray(ds.variables[covariance][:])
                found["covariance_shape"] = list(matrix.shape)
                found["covariance_sha256"] = _covariance_sha256(matrix)
                found["coefficients"] = int(len(ds.dimensions[coefficient]))
    except OSError as error:
        found["refused"] = f"is refused, since it cannot be read ({error})."
    return found


def _of_the_other_tree(cfg: DeltaPipelineConfig, gradient_tree: bool) -> str:
    """What a refusal says of a file that is of the other tree than the
    one the config names it in. Only a gradient file holds the gradient,
    so the gradient tells the two apart where the point estimate and the
    stored variance go under one name. A file that holds the gradient
    and a point estimate too is a gradient file, and no key says
    otherwise."""
    name = cfg.delta.gradient_col
    if gradient_tree:
        return (
            f"holds no variable {name}, which delta.gradient_col names as the "
            f"gradient. Either tree.gradient names files that are not gradient "
            f"files, or the gradient goes under another name in them."
        )
    said = (
        f"holds {name}, which delta.gradient_col names as the gradient, so it "
        f"is a gradient file."
    )
    if cfg.data.value_col == cfg.delta.stored_variance_col:
        said += (
            f" delta.stored_variance_col says the {cfg.data.value_col} of a "
            f"gradient file is the variance it stores, and not a point estimate."
        )
    return said + (
        " No setting reads a file that holds the gradient as a file of point "
        "estimates, whatever else it holds. tree.central has to name files of "
        "point estimates that do not hold it."
    )


def _file_names(cfg: DeltaPipelineConfig, what: str) -> dict:
    """The names `_describe` reads from a file of the gradient tree or of
    the central tree, with what the file is in its leaf."""
    gradient_tree = what.startswith("the gradient")
    base = {
        "what": what,
        "gradient_tree": gradient_tree,
        "time": cfg.stats.time_col,
        "region_labels": cfg.data.region_labels,
        "gradient": cfg.delta.gradient_col,
        "of_the_other_tree": _of_the_other_tree(cfg, gradient_tree),
    }
    if gradient_tree:
        return {
            **base,
            "variables": [cfg.delta.gradient_col, cfg.delta.stored_variance_col],
            "covariance": cfg.delta.covariance_col,
            "coefficient": cfg.delta.coefficient_dim,
        }
    return {**base, "variables": [cfg.data.value_col]}


def _described_as(path, what: str) -> tuple[str, str]:
    """What a file's description is kept under, which is its path and
    what the file is in its leaf. A config can name one path in both
    trees, and the path alone would keep one description for the two."""
    return str(path), what


def _years_said(years: list[int]) -> str:
    return f"{min(years)} to {max(years)}" if years else "none"


def _leaf_refusals(
    cfg: DeltaPipelineConfig, leaf: DeltaLeaf, facts: dict[str, dict], years: list[int]
) -> list[str]:
    """Why ``leaf`` would be refused, from what its files state."""
    time, region = cfg.stats.time_col, cfg.data.region_dim
    refused = []
    for what, fact in facts.items():
        where = f"leaf {leaf.name}: {what}, {fact['path']},"
        if "refused" in fact:
            refused.append(f"{where} {fact['refused']}")
            continue
        held = fact["years"]
        if len(set(held)) != len(held):
            refused.append(f"{where} holds a year twice.")
        lacking = [y for y in years if y not in set(held)]
        if lacking:
            refused.append(
                f"{where} lacks the years {lacking} that the windows take. Its "
                f"years run {_years_said(held)}. A window mean over fewer years "
                f"is another window, so the leaf is refused and not averaged."
            )
        gradient = what.startswith("the gradient")
        value = cfg.delta.gradient_col if gradient else cfg.data.value_col
        stated = fact["variables"][value]["units"]
        key = "delta.gradient_units_stated" if gradient else "data.units_stated"
        declared = (
            cfg.delta.gradient_units_stated if gradient else cfg.data.units_stated
        )
        if stated != declared:
            refused.append(
                f"{where} states {_said(stated)} for {value}, and {key} declares "
                f"{_said(declared)}. What a file states is declared so that a "
                f"change in it is seen. Read what the values now are, and declare "
                f"what the file states."
            )
        dims = fact["variables"][value]["dims"]
        wanted = {time, region} | ({cfg.delta.coefficient_dim} if gradient else set())
        if set(dims) != wanted:
            refused.append(
                f"{where} holds {value} over {dims}, not over {sorted(wanted)}."
            )
        if gradient:
            n = fact["coefficients"]
            if fact["covariance_shape"] != [n, n]:
                refused.append(
                    f"{where} holds a covariance of shape "
                    f"{fact['covariance_shape']} for {n} coefficients."
                )
            stored = cfg.delta.stored_variance_col
            if set(fact["variables"][stored]["dims"]) != {time, region}:
                refused.append(
                    f"{where} holds {stored} over "
                    f"{fact['variables'][stored]['dims']}, not over "
                    f"{sorted({time, region})}."
                )
    read = {what: fact for what, fact in facts.items() if "refused" not in fact}
    first = next(iter(read), None)
    for what, fact in read.items():
        if fact["regions"] != read[first]["regions"]:
            refused.append(
                f"leaf {leaf.name}: {what} holds other regions, or the same in "
                f"another order, than {first}. The four files of a leaf are "
                f"taken region for region."
            )
    pair = [f for what, f in read.items() if what.startswith("the gradient")]
    if len(pair) == 2 and pair[0]["covariance_sha256"] != pair[1]["covariance_sha256"]:
        refused.append(
            f"leaf {leaf.name}: its two gradient files hold different "
            f"covariances. A difference of two gradients has one variance only "
            f"under one covariance."
        )
    return refused


@dataclass(frozen=True)
class _Coefficients:
    """The regression a run takes its central value from: the
    coefficients, the hash its covariance has as float32 in a gradient
    file, and the hash of the csvv's bytes."""

    gamma: np.ndarray
    covariance_sha256: str
    sha256: str


def _read_csvv(path: str) -> _Coefficients:
    """The coefficients of the csvv at ``path``, from the line after
    ``gamma``, and the hash of its ``gammavcv``, the lines after it, as
    float32. Raises where the file has no such lines, where a value is
    not a number, where the covariance is not square over the
    coefficients, or where a coefficient is not finite."""
    raw = Path(path).read_bytes()
    lines = [line.strip() for line in raw.decode().splitlines()]

    def after(name: str) -> int:
        at = [i for i, line in enumerate(lines) if line == name]
        if len(at) != 1:
            raise ValueError(f"it has {len(at)} lines {name!r} and not one")
        return at[0] + 1

    def numbers(i: int) -> list[float]:
        if i >= len(lines):
            raise ValueError(f"it ends before line {i + 1}")
        try:
            return [float(x) for x in lines[i].split(",") if x.strip()]
        except ValueError:
            raise ValueError(
                f"its line {i + 1} holds a value that is not a number"
            ) from None

    gamma = np.asarray(numbers(after("gamma")), dtype="float64")
    start = after("gammavcv")
    covariance = np.asarray(
        [numbers(start + k) for k in range(len(gamma))], dtype="float64"
    )
    if not len(gamma) or covariance.shape != (len(gamma), len(gamma)):
        raise ValueError(
            f"its gammavcv is not square over the {len(gamma)} coefficients of its gamma"
        )
    bad = np.flatnonzero(~np.isfinite(gamma))
    if bad.size:
        raise ValueError(
            f"its gamma is not finite in {bad.size} of its {len(gamma)} "
            f"coefficients (first: the coefficient at {int(bad[0])})"
        )
    return _Coefficients(
        gamma=gamma,
        covariance_sha256=_covariance_sha256(covariance.astype("float32")),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _coefficients_of(cfg: DeltaPipelineConfig) -> Optional[_Coefficients]:
    """The regression of ``cfg``'s central value, or None where it reads
    a central tree."""
    declared = cfg.tree.central_from_coefficients
    return None if declared is None else _read_csvv(declared.csvv)


def _coefficient_refusals(
    leaf: DeltaLeaf, facts: dict[str, dict], coefficients: _Coefficients
) -> list[str]:
    """Why ``leaf`` would be refused for a central value taken from
    ``coefficients``, from what its gradient files state."""
    refused = []
    for what, fact in facts.items():
        if "refused" in fact:
            continue
        where = f"leaf {leaf.name}: {what}, {fact['path']},"
        n = len(coefficients.gamma)
        if fact["coefficients"] != n:
            refused.append(
                f"{where} holds {fact['coefficients']} coefficients, and the "
                f"csvv's gamma has {n}. The central value is the coefficients "
                f"times the gradient, coefficient for coefficient."
            )
        elif fact["covariance_sha256"] != coefficients.covariance_sha256:
            refused.append(
                f"{where} holds a covariance that is not the csvv's gammavcv as "
                f"float32. A gradient is of the regression whose covariance it "
                f"holds, and its central value is taken from that regression's "
                f"coefficients alone."
            )
    return refused


def plan_delta(cfg: DeltaPipelineConfig) -> DeltaPlan:
    """The plan of ``cfg`` with what a run would be refused for, read from
    what every file states of itself and from the tables. No gradient is
    read and nothing is written."""
    plan = resolve_delta_plan(cfg)
    regression = None
    if cfg.tree.central_from_coefficients is not None:
        try:
            regression = _coefficients_of(cfg)
        except (ValueError, OSError, UnicodeDecodeError) as error:
            plan.refusals.append(
                f"tree.central_from_coefficients.csvv, "
                f"{cfg.tree.central_from_coefficients.csvv}, is refused, since "
                f"{error}."
            )
    present: list[tuple[DeltaLeaf, dict[str, Path]]] = []
    for leaf in plan.leaves:
        files = leaf.files()
        missing = {what: path for what, path in files.items() if not path.is_file()}
        for what, path in missing.items():
            tree = "gradient" if what.startswith("the gradient") else "central"
            plan.refusals.append(
                f"leaf {leaf.name}: {what} is not at {path}. Every leaf "
                f"tree.expect declares has to be in the {tree} tree."
            )
        if not missing:
            present.append((leaf, files))
    tasks = [
        (path, _file_names(cfg, what))
        for _, files in present
        for what, path in files.items()
    ]
    described: dict[tuple[str, str], dict] = {}

    def take(found: dict) -> None:
        described[_described_as(found["path"], found["what"])] = found

    if cfg.run.n_workers > 1 and len(tasks) > 1:
        run_in_waves(
            _describe,
            tasks,
            n_workers=cfg.run.n_workers,
            per_worker=_FILES_PER_READER,
            initializer=_no_setup,
            initargs=(),
            on_result=take,
            name=lambda task: str(task[0]),
            what="the plan of a delta run",
        )
    else:
        for task in tasks:
            take(_describe(task))
    regions: Optional[list[str]] = None
    coefficients: set[int] = set()
    covariances: set[str] = set()
    for leaf, files in present:
        facts = {
            what: described[_described_as(path, what)] for what, path in files.items()
        }
        plan.refusals += _leaf_refusals(cfg, leaf, facts, plan.years)
        if regression is not None:
            plan.refusals += _coefficient_refusals(leaf, facts, regression)
        read = [f for f in facts.values() if "refused" not in f]
        coefficients |= {f["coefficients"] for f in read if "coefficients" in f}
        covariances |= {
            f["covariance_sha256"] for f in read if "covariance_sha256" in f
        }
        if read and regions is None:
            regions, first = read[0]["regions"], leaf
        elif read and set(read[0]["regions"]) != set(regions):
            plan.refusals.append(
                f"leaf {leaf.name} holds other regions than leaf {first.name}. "
                f"The joins and the sources left out are checked against one "
                f"set of regions."
            )
    declared = cfg.tree.central_from_coefficients
    plan.notes.append(
        f"gradient tree {cfg.tree.gradient.root}, central tree {cfg.tree.central.root}"
        if declared is None
        else f"gradient tree {cfg.tree.gradient.root}, the central value the "
        f"coefficients of {declared.csvv} times the gradient, the response "
        f"declared {declared.response}"
    )
    if regions is None:
        return plan
    plan.notes.append(
        f"{len(regions)} regions, coefficients {sorted(coefficients)}, "
        f"{len(covariances)} covariance over the gradient files"
        if len(covariances) == 1
        else f"{len(regions)} regions, coefficients {sorted(coefficients)}, "
        f"{len(covariances)} covariances over the gradient files"
    )
    left_out = [s.id for s in cfg.sources.left_out]
    unknown = [s for s in left_out if s not in set(regions)]
    if unknown:
        plan.refusals.append(
            f"sources.left_out names {unknown}, which the leaves do not hold. A "
            f"source is left out by the id the leaves give it."
        )
    kept = [r for r in regions if r not in set(left_out)]
    if not kept:
        plan.refusals.append(
            "sources.left_out names every region the leaves hold, which leaves "
            "the run no source."
        )
        return plan
    plan.kept = kept
    for source in cfg.sources.left_out:
        plan.notes.append(f"source {source.id} is left out: {source.why}")
    artifact = _plan_weights(cfg, plan)
    if artifact is not None:
        _plan_sources(cfg, plan, kept, artifact)
        _plan_joins(cfg, plan, kept, artifact)
    if cfg.stats.warming_levels is None:
        _plan_model_weights(cfg, plan)
    else:
        _plan_warming_levels(cfg, plan)
    return plan


def _source_coverage(
    cfg: DeltaPipelineConfig, kept: list[str], artifact: WeightsArtifact
) -> SourceCoverageReport:
    """The sources the leaves keep against the sources of the weights,
    with the sources the config leaves out asked of neither side."""
    (source_key,) = artifact.schema.source_units.key_columns
    left_out = {s.id for s in cfg.sources.left_out}
    return check_source_coverage(
        artifact.frame[~artifact.frame[source_key].isin(left_out)],
        artifact.schema,
        cfg.weights.weight,
        [(region,) for region in kept],
    )


def _plan_sources(
    cfg: DeltaPipelineConfig,
    plan: DeltaPlan,
    kept: list[str],
    artifact: WeightsArtifact,
) -> None:
    """Add to ``plan`` how the sources the leaves keep meet the weights,
    and a refusal where a leaf would be stopped by a policy of
    `apply_weights`, or by a source of a total that has no weight."""
    coverage = _source_coverage(cfg, kept, artifact)
    at = f"the sources of the leaves against the weights at {cfg.weights.dir}"
    cases = (
        (
            "on_unmatched",
            coverage.unmatched,
            "of the leaves' regions are not sources of the weights, so their "
            "values reach no target",
        ),
        (
            "on_absent_from_data",
            coverage.absent_from_data,
            "of the weights' sources are not regions of the leaves, so their "
            "targets lose what the weights gave them",
        ),
    )
    for key, ids, what in cases:
        if ids and getattr(cfg.policies, key) == "error":
            first = [i[0] for i in sorted(ids)[:3]]
            plan.refusals.append(
                f"{at}: {len(ids)} {what} (first: {first}). "
                f'Declare {key} = "skip" in [policies] to leave them out, '
                f"listed in the manifest."
            )
    # In a rate a source with no weight has no say, as it should have
    # none. In a total its value is in no target's sum.
    if coverage.zero_weight and cfg.data.kind in ("extensive", "ratio"):
        first = [i[0] for i in sorted(coverage.zero_weight)[:3]]
        plan.refusals.append(
            f"{at}: {len(coverage.zero_weight)} of the weights' sources have no "
            f"weight in any of their rows, so their values reach no target and "
            f"a total lacks them (first: {first}). Name each in "
            f"[[sources.left_out]] with its reason."
        )
    plan.notes.append(
        f"sources: {len(kept)} kept, {len(coverage.unmatched)} the weights "
        f"lack, {len(coverage.zero_weight)} with no weight, "
        f"{len(coverage.absent_from_data)} the leaves lack"
    )


def _policies(cfg: DeltaPipelineConfig) -> SourceUnitPolicies:
    """The policies `apply_weights` takes for a leaf of ``cfg``, which
    are the plan's. A source with no weight stops a total and not a
    rate."""
    return SourceUnitPolicies(
        on_unmatched=cfg.policies.on_unmatched,
        on_zero_weight="error" if cfg.data.kind in ("extensive", "ratio") else "skip",
        on_absent_from_data=cfg.policies.on_absent_from_data,
    )


def _group_methods(methods: pd.Series) -> str:
    """The methods a source was weighted by in a group's targets, each
    once, sorted and joined by "+"."""
    return "+".join(sorted({str(m) for m in methods.dropna()}))


def _grouped(artifact: WeightsArtifact, by: Optional[list[str]]) -> WeightsArtifact:
    """``artifact`` with its targets grouped by the leading id fields
    ``by``, or ``artifact`` itself where ``by`` is None. A source has one
    row in each group it meets, with the sum of its weights there and of
    its raw weights, a raw weight that no row holds staying missing, and
    the methods its rows were weighted by. Raises where ``by`` is not a
    leading run of the table's id fields shorter than them, or the table
    is not per_source."""
    if by is None:
        return artifact
    ids = list(artifact.schema.id_fields)
    if len(by) >= len(ids) or list(by) != ids[: len(by)]:
        raise ValueError(
            f"weights.group_by {list(by)} has to be a leading run of the "
            f"table's id fields {ids}, and fewer of them"
        )
    if artifact.normalization != "per_source":
        raise ValueError(
            f"weights.group_by groups a per_source table, whose weights sum to "
            f"one over a source's targets and so over its groups, and this "
            f"table is {artifact.normalization}"
        )
    keys = list(by) + list(artifact.schema.source_units.columns)
    names = list(artifact.schema.weight_names)
    how = {}
    for name in names:
        how[weight_column(name)] = lambda column: column.sum(min_count=1)
        how[raw_column(name)] = lambda column: column.sum(min_count=1)
        how[method_column(name)] = _group_methods
    frame = artifact.frame.groupby(keys, sort=True, dropna=False).agg(how).reset_index()
    schema = dataclasses.replace(artifact.schema, id_fields=tuple(by))
    frame = frame[list(schema.columns)].astype(
        {column: artifact.frame[column].dtype for column in schema.columns}
    )
    return dataclasses.replace(artifact, frame=frame, schema=schema)


def _plan_weights(
    cfg: DeltaPipelineConfig, plan: DeltaPlan
) -> Optional[WeightsArtifact]:
    """The weights table, with its line added to ``plan``, or None with
    the reason it is refused for."""
    try:
        artifact, _ = _load_hashed(WeightsArtifact, cfg.weights.dir, cfg.weights.stem)
        require_normalization(artifact.normalization, _KIND_TO_DIRECTION[cfg.data.kind])
        _check_version_agreement(artifact, cfg.data.version)
        if cfg.weights.weight not in artifact.schema.weight_names:
            raise ValueError(
                f"weight {cfg.weights.weight!r} is not in the weights at "
                f"{cfg.weights.dir} (it has {list(artifact.schema.weight_names)})"
            )
        keys = list(artifact.schema.source_units.key_columns)
        if len(keys) != 1:
            raise ValueError(
                f"a region of a leaf is one value of the weights' source key, "
                f"and the source key of {cfg.weights.dir} is {keys}"
            )
        raw = raw_column(cfg.weights.weight)
        if cfg.targets.no_people_by == "weights" and raw not in artifact.frame:
            raise ValueError(
                f"targets.no_people_by = 'weights' counts a target's people by "
                f"the table's own {raw}, which it does not have. Declare "
                f"no_people_by = 'join'."
            )
        ungrouped = artifact
        artifact = _grouped(artifact, cfg.weights.group_by)
    except (ValueError, OSError) as error:
        plan.refusals.append(f"the weights at {cfg.weights.dir}: {error}")
        return None
    ids = list(artifact.schema.id_fields)
    if cfg.weights.group_by is not None:
        before = list(ungrouped.schema.id_fields)
        plan.notes.append(
            f"weights {cfg.weights.dir}: its "
            f"{len(ungrouped.frame[before].drop_duplicates())} targets grouped "
            f"by {ids}"
        )
    plan.notes.append(
        f"weights {cfg.weights.dir}: {artifact.normalization}, "
        f"{len(artifact.frame[ids].drop_duplicates())} targets, source key {keys[0]}"
    )
    # a table whose targets hold some source units in part is taken only
    # as the config declares, and the plan says so before a leaf is read
    try:
        if _partial_coverage_accepted(cfg.weights, artifact.partial_coverage):
            declared = cfg.weights.partial_coverage
            plan.notes.append(
                f"weights {cfg.weights.dir}: "
                f"{artifact.partial_coverage['count']} source units held in part "
                f"by the targets, accepted as weights.partial_coverage declares "
                f"(count = {declared.count}, smallest = {declared.smallest:g})"
            )
    except ValueError as error:
        plan.refusals.append(f"the weights at {cfg.weights.dir}: {error}")
    return artifact


def _plan_joins(
    cfg: DeltaPipelineConfig,
    plan: DeltaPlan,
    kept: list[str],
    artifact: WeightsArtifact,
) -> None:
    """Add to ``plan`` each join's line, and a refusal for each row the
    run needs that a table has no value for. The joins key on the
    sources of ``artifact``."""
    (source_key,) = artifact.schema.source_units.key_columns
    computing = _computing(cfg)
    level_rows = pd.DataFrame(
        [leaf.values for leaf in plan.leaves], columns=cfg.tree.levels
    )
    for join in cfg.join:
        try:
            table = load_table(join, numeric=join.name in computing)
            # counted, not raised, so that the refusal names what a delta
            # run can do about it
            counted = dataclasses.replace(
                table, config=join.model_copy(update={"on_missing": "nan"})
            )
            (record,) = check_up_front(
                [counted],
                {source_key: pd.Series(kept)},
                cfg.stats.time_col,
                plan.years,
                level_rows,
            )
        except ValueError as error:
            plan.refusals.append(str(error))
            continue
        except OSError as error:
            plan.refusals.append(f"join {join.name!r}: {error}")
            continue
        lacking = record["lacking"]
        if lacking is None:
            plan.refusals.append(
                f"join {join.name!r}: its keys {dict(join.keys)} name a dimension "
                f"the run does not know before a leaf is read. A delta run's "
                f"joins key on the source, the year and tree levels."
            )
        elif lacking["count"]:
            plan.refusals.append(
                f"join {join.name!r}: {join.path} has no value for "
                f"{lacking['count']} rows the run takes (first: "
                f"{lacking['first'][0]}). Add them to the table, or name the "
                f"source in [[sources.left_out]] with its reason."
            )
        plan.notes.append(
            f"join {join.name}: {record['rows']} rows of {join.path}, rows the "
            f"run takes and the table lacks: "
            f"{'not counted' if lacking is None else lacking['count']}"
        )


def _members(expect: dict, warming: WarmingLevelsConfig) -> list[tuple[str, ...]]:
    """The members of a tree's leaves: every combination of the values of
    the member's levels, in the order ``warming.member`` names them."""
    return list(itertools.product(*(expect[name] for name in warming.member)))


def _leaf_values(
    levels: list[str], member_cols: list[str], member, others: list[str], scenario
) -> list[str]:
    """The level values of the leaf of ``member`` in ``scenario``, in the
    order of ``levels``."""
    of = {**dict(zip(member_cols, member)), **dict(zip(others, scenario))}
    return [of[name] for name in levels]


def _levels_of(warming: WarmingLevelsConfig, members) -> WarmingLevels:
    """The levels of ``members``, from the temperature table, as a
    montecarlo run takes them. Raises `DeltaRefused` where a member has no
    row in it, none is at any level, or the table cannot be read."""
    try:
        return levels_of_members(warming, members)
    except (ValueError, OSError) as error:
        raise DeltaRefused(f"the warming levels by {warming.gmst}: {error}") from None


def _level_counts(
    warming: WarmingLevelsConfig, members, levels: WarmingLevels
) -> list[str]:
    """A line a period: how many of ``members`` are at each of its levels,
    and how many at none."""
    lines = []
    for period in warming.periods:
        label = _window_label(*period.impact_span)
        at = [
            window.level
            for member in members
            for window in levels.windows_of(member)
            if window.window == label
        ]
        counts = ", ".join(
            f"{at.count(level)} at {level:g}" for level in sorted(period.levels)
        )
        lines.append(
            f"warming levels {label}, of {len(members)} members: {counts}, "
            f"{len(members) - len(at)} at none"
        )
    return lines


def _plan_warming_levels(cfg: DeltaPipelineConfig, plan: DeltaPlan) -> None:
    """Add to ``plan`` the level of each member in each period, read from
    the temperature table before any leaf is read, or the reason the run
    is refused for."""
    warming = cfg.stats.warming_levels
    members = _members(cfg.tree.expect, warming)
    try:
        levels = _levels_of(warming, members)
    except DeltaRefused as refusal:
        plan.refusals.append(str(refusal))
        return
    plan.notes.extend(_level_counts(warming, members, levels))


def _plan_model_weights(cfg: DeltaPipelineConfig, plan: DeltaPlan) -> None:
    """Add to ``plan`` the weights of the models, or why they are
    refused."""
    members = cfg.tree.expect[cfg.stats.model_weight_level]
    try:
        weights = read_model_weights(
            cfg.stats.model_weights, table_names=cfg.stats.model_weight_names
        )
        weights.check_whole(members)
    except (ValueError, OSError) as error:
        plan.refusals.append(f"the model weights at {cfg.stats.model_weights}: {error}")
        return
    plan.notes.append(
        f"model weights {cfg.stats.model_weights}: {len(members)} members of "
        f"{cfg.stats.model_weight_level}, rescaled to sum to one in each target "
        f"and window"
    )


# A leaf's check of its own variance: G V G' against the variance the
# file stores. A file holds its gradient, its covariance and its
# variance each rounded to float32, and the variance was formed before
# the rounding. A term of the form holds the gradient twice and the
# covariance once, so rounding them moves the form by three roundings of
# |g| |V| |g| at the most, the form with every term taken as positive,
# and the stored variance is within one rounding of itself, which is no
# more. The difference is set against those four. It is not set against
# the variance: where the terms cancel the variance is a small share of
# |g| |V| |g|, and a rounding is then many times the variance. Both
# sides sum in float64, which adds a part of one rounding too small to
# count. A stored variance of zero has no rule of its own: over a
# gradient of zero the four roundings are of nothing and the form is
# zero too, and elsewhere a zero is as far from G V G' as G V G' is
# from zero.
FLOAT32_ROUNDING = 2.0**-24
VARIANCE_ROUNDINGS = 4
# The central value by `aggregate_gradient` against `apply_weights`.
TWO_AGGREGATIONS_TOLERANCE = 1e-10
LEAVES_KIND = "delta leaves"
# The layout of a leaf file, which its footer states.
LEAF_FORMAT = 1
# What the leaves manifest holds, under "format".
# 2: under "roots", the roots the manifest names, and every path the run
# read by a root's name and the part below it
LEAVES_FORMAT = 2
# A reduce and a total read leaves by a manifest of either format, since
# the leaf files are the same.
READ_LEAVES_FORMATS = (1, 2)
LEAF_KEY = b"cil_regionalization.delta_leaf"
COVARIANCE_KEY = b"cil_regionalization.delta_covariance"
EVERY_SOURCE_LEFT_OUT = "every source left out"
NO_PEOPLE = "no people"
# The leaves a worker takes before new workers are started.
_LEAVES_PER_WORKER = 4


class DeltaRefused(ValueError):
    """A delta run that was refused, with the reason."""


class _LeafRefused(Exception):
    """Why one leaf is refused, without the leaf's name."""


@dataclass(frozen=True)
class DeltaLeafTable:
    """An aggregated delta leaf. ``frame`` has a row for each target
    and window, with the central value and its ``weight_share``, and
    ``gradient`` the same rows by coefficient. ``record`` is what the
    file's footer says of it."""

    frame: pd.DataFrame
    gradient: np.ndarray
    record: dict


@dataclass
class DeltaResult:
    """What a run wrote, which is the leaves manifest, as a path and as
    the document, and each leaf's file by the leaf's name. After a
    reduce it has the statistics' path and their manifest as well."""

    leaves_manifest_path: Path
    leaf_paths: dict[str, Path]
    manifest: dict
    stats_path: Optional[Path] = None
    stats_manifest: Optional[dict] = None


@dataclass
class _Run:
    """What every leaf of a run is aggregated with, loaded once in each
    worker."""

    cfg: DeltaPipelineConfig
    years: list[int]
    folder: Path
    artifact: WeightsArtifact
    tables: list[JoinTable]
    # whether the table's partial coverage is taken, as the plan judged it
    allow_partial_coverage: bool = False
    # the regression the central value is taken from, without a central tree
    coefficients: Optional[_Coefficients] = None
    factors: dict = field(default_factory=dict)


_RUN: Optional[_Run] = None


def _leaves_dir(cfg: DeltaPipelineConfig) -> Path:
    return Path(cfg.output.dir) / "leaves"


def _leaves_manifest_path(cfg: DeltaPipelineConfig) -> Path:
    return _leaves_dir(cfg) / f"{cfg.output.stem}.leaves.manifest.json"


def _computing(cfg: DeltaPipelineConfig) -> set[str]:
    """The joins whose value the run computes with."""
    denominator = cfg.data.denominator_col
    return (
        {step.by for step in cfg.step if step.by is not None}
        | {cfg.targets.people}
        | ({denominator} if denominator is not None else set())
    )


def _set_up(cfg: DeltaPipelineConfig, years: list[int]) -> None:
    """Load what the leaves of ``cfg`` are aggregated with into this
    process."""
    global _RUN
    artifact, _ = _load_hashed(WeightsArtifact, cfg.weights.dir, cfg.weights.stem)
    artifact = _grouped(artifact, cfg.weights.group_by)
    tables = [
        dataclasses.replace(
            load_table(join, numeric=join.name in _computing(cfg)),
            # counted by the leaf, which says what a delta run can do
            config=join.model_copy(update={"on_missing": "nan"}),
        )
        for join in cfg.join
    ]
    _RUN = _Run(
        cfg=cfg,
        years=years,
        folder=_leaves_dir(cfg) / cfg.output.stem,
        artifact=artifact,
        tables=tables,
        allow_partial_coverage=_partial_coverage_accepted(
            cfg.weights, artifact.partial_coverage
        ),
        coefficients=_coefficients_of(cfg),
    )


def _check_variance(
    gradient: np.ndarray,
    covariance: np.ndarray,
    stored: np.ndarray,
    regions: list[str],
    year: int,
    worst: dict,
) -> None:
    """Refuse a year of a gradient file whose G V G' is not the variance
    it stores, and keep the largest difference met in ``worst``, in
    float32 roundings of |g| |V| |g|. A refusal names one region and
    says how many of the year it stands for."""
    ours = gradient_functions._quadratic_form(gradient.T, covariance)
    one_sided = np.isnan(ours) != np.isnan(stored)
    if one_sided.any():
        r = int(np.argmax(one_sided))
        raise _LeafRefused(
            f"in year {year} and region {regions[r]} G V G' is {ours[r]:.6g} "
            f"and the variance stored is {stored[r]:.6g}. One is a number and "
            f"the other is not. It is so in {int(one_sided.sum())} of the "
            f"{len(regions)} regions of that year, and this is the first."
        )
    compared = ~np.isnan(stored)
    if not compared.any():
        return
    scale = gradient_functions._quadratic_form(np.abs(gradient.T), np.abs(covariance))
    apart = np.where(compared, np.abs(ours - stored), 0.0)
    # in roundings of the scale. Where the gradient is zero there is no
    # scale, and a stored variance that is not zero is apart without end.
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.where(apart > 0, apart / (FLOAT32_ROUNDING * scale), 0.0)
    r = int(np.argmax(size))
    if size[r] > worst["worst_in_roundings"]:
        worst.update(worst_in_roundings=float(size[r]), year=year, region=regions[r])
    if size[r] > VARIANCE_ROUNDINGS:
        said = (
            f"They are {size[r]:.3g} float32 roundings of |g| |V| |g| apart, "
            f"and rounding a file's gradient, covariance and variance can put "
            f"them {VARIANCE_ROUNDINGS} apart at the most. |g| |V| |g| is "
            f"{scale[r]:.6g} there, the form with every term taken as positive."
            if scale[r] > 0
            else "The gradient is zero there, so no rounding gives a variance "
            "that is not."
        )
        raise _LeafRefused(
            f"in year {year} and region {regions[r]} G V G' is {ours[r]:.6g} "
            f"and the variance stored is {stored[r]:.6g}. {said} Regions of "
            f"that year more than {VARIANCE_ROUNDINGS} apart: "
            f"{int((size > VARIANCE_ROUNDINGS).sum())} of the "
            f"{int(compared.sum())} compared. This is the one furthest apart. "
            f"The gradient, the covariance and the variance of a file are of "
            f"one estimate, or the file is not read as it was written."
        )


def _not_read(years: list[int], y: int, after: list[str]) -> str:
    """What a refusal says of the rest of its leaf. A leaf stops at its
    first refusal, in the year ``years[y]`` and with the files ``after``
    still to read in that year, so the cell it names is the first met
    and not the only one looked for."""
    year, later = years[y], len(years) - y - 1
    if not after and not later:
        return (
            "That is the last file of the last year the windows take, so "
            "nothing of the leaf was left unread."
        )
    said = []
    if after:
        files = (
            after[0] if len(after) == 1 else f"{', '.join(after[:-1])} and {after[-1]}"
        )
        said.append(f"{files} in {year}")
    if later:
        span = "the one year" if later == 1 else f"the {later} years"
        said.append(f"every file of the leaf in {span} the windows take after {year}")
    elif after:
        said[-1] += ", the last year the windows take"
    return f"The leaf was read no further. Not read: {', and '.join(said)}."


def _factors(run: _Run, leaf: DeltaLeaf, source_key: str, kept: list[str]) -> dict:
    """Each join's value for the years of the run and the sources kept,
    as an array (year, source), for the level values of ``leaf``."""
    cfg = run.cfg
    labels = dict(zip(cfg.tree.levels, leaf.values))
    keyed_on = sorted(
        {dim for table in run.tables for dim in table.config.keys.values()}
        & set(labels)
    )
    cached = tuple(labels[dim] for dim in keyed_on)
    if cached not in run.factors:
        frame = pd.DataFrame(
            {
                cfg.stats.time_col: np.repeat(
                    np.asarray(run.years, dtype="int64"), len(kept)
                ),
                source_key: np.tile(np.asarray(kept, dtype=object), len(run.years)),
            }
        )
        try:
            joined, _ = join_leaf(frame, labels, run.tables, f"leaf {leaf.name}")
        except ValueError as error:
            raise _LeafRefused(str(error)) from error
        run.factors[cached] = {
            table.config.name: joined[table.config.name]
            .to_numpy(dtype="float64")
            .reshape(len(run.years), len(kept))
            for table in run.tables
        }
    factors = run.factors[cached]
    for name in sorted(_computing(cfg)):
        lacking = np.isnan(factors[name])
        if lacking.any():
            y, r = (int(i) for i in np.argwhere(lacking)[0])
            raise _LeafRefused(
                f"join {name!r} has no value for {int(lacking.sum())} of the "
                f"cells the run takes (first: {kept[r]} in {run.years[y]}). Add "
                f"them to the table, or name the source in "
                f"[[sources.left_out]] with its reason."
            )
    return factors


def _ids(frame: pd.DataFrame, id_fields: list[str]) -> list[tuple]:
    return list(frame[id_fields].itertuples(index=False, name=None))


def _listed(keys) -> list[list]:
    """Target keys as a manifest lists them, sorted."""
    return [list(key) for key in sorted(keys)]


def _window_means(
    run: _Run,
    cells: np.ndarray,
    kept: list[str],
    used: list[int],
    used_names: list[str],
    left_out: set[str],
    labels: list[str],
):
    """A leaf of a total or a rate taken to its targets: each cell's mean
    over each window, its central value by `apply_weights` and its
    gradient by `aggregate_gradient`, which have to give the central
    value one sum. Gives the central value and weight share of each
    target and window, the widest apart the two sums were, what
    `apply_weights` left out, the targets' key types, each target's
    windows of the gradient and the number of partial targets."""
    cfg, artifact = run.cfg, run.artifact
    id_fields = list(artifact.schema.id_fields)
    (source_key,) = artifact.schema.source_units.key_columns
    in_weights = set(artifact.frame[source_key])
    n_coefficients = cells.shape[1] - 1
    windowed = np.stack(
        [window_gradient(cells, run.years, window) for window in cfg.stats.run_windows]
    )
    data = pd.DataFrame(
        {
            source_key: np.tile(np.asarray(kept, dtype=object), len(labels)),
            "window": np.repeat(np.asarray(labels, dtype=object), len(kept)),
            "value": windowed[:, 0, :].reshape(-1),
        }
    )
    try:
        applied = apply_weights(
            artifact,
            data,
            kind=cfg.data.kind,
            weight=cfg.weights.weight,
            data_version=cfg.data.version,
            value_col="value",
            policies=_policies(cfg),
            restrict_to_sources=[(s,) for s in sorted(in_weights - left_out)],
            allow_partial_coverage=run.allow_partial_coverage,
        )
    except ValueError as error:
        raise _LeafRefused(str(error)) from error
    central = applied.frame

    stacked = windowed[:, :, used].reshape(-1, len(used))
    targets, aggregated = aggregate_gradient(
        artifact,
        used_names,
        stacked,
        weight=cfg.weights.weight,
        normalize=cfg.data.kind == "intensive",
    )
    by_gradient = dict(
        zip(
            _ids(targets, id_fields),
            aggregated.reshape(len(targets), len(labels), 1 + n_coefficients),
        )
    )
    by_weights: dict[tuple, dict[str, tuple[float, float]]] = {}
    for key, label, value, share in zip(
        _ids(central, id_fields),
        central["window"],
        central["value"],
        central[SHARE_COLUMN],
    ):
        by_weights.setdefault(key, {})[label] = (float(value), float(share))
    apart = sorted(set(by_gradient) ^ set(by_weights))
    if apart:
        one = "aggregate_gradient" if apart[0] in by_gradient else "apply_weights"
        raise _LeafRefused(
            f"target {apart[0]} is a target of {one} and not of the other, "
            f"one of {len(apart)} such. The gradient is aggregated by "
            f"aggregate_gradient and the central value by apply_weights, and "
            f"the two have to keep the same targets."
        )
    worst_tie = 0.0
    for key in sorted(by_weights):
        for w, label in enumerate(labels):
            ours, theirs = float(by_gradient[key][w, 0]), by_weights[key][label][0]
            size = max(abs(ours), abs(theirs))
            apart_by = abs(ours - theirs) / size if size else 0.0
            if not apart_by <= TWO_AGGREGATIONS_TOLERANCE:
                raise _LeafRefused(
                    f"target {key} in window {label}: the central value is "
                    f"{ours!r} by aggregate_gradient and {theirs!r} by "
                    f"apply_weights, a relative difference of {apart_by:.1e}, "
                    f"over the tolerance of {TWO_AGGREGATIONS_TOLERANCE:.0e}. "
                    f"The gradient is aggregated by the first and the targets "
                    f"are decided by the second, so a leaf where they differ "
                    f"is not written."
                )
            worst_tie = max(worst_tie, apart_by)

    return (
        by_weights,
        worst_tie,
        applied.targets.left_out,
        {f: central[f].dtype for f in id_fields},
        by_gradient,
        len(applied.targets.partial),
    )


@dataclass
class _RatioWindows:
    """A ratio leaf's targets and windows. ``by_weights`` holds each
    target's share and least weight share by window, ``gradients`` its
    gradient and ``denominators`` its denominator's mean, only for the
    windows whose every year has a ratio. ``short`` lists the targets and
    windows that lack one, with the years that have one."""

    by_weights: dict
    gradients: dict
    denominators: dict
    short: list
    left_out: dict
    worst: float
    id_types: dict


def _ratio_windows(
    run: _Run,
    cells: np.ndarray,
    denominator: np.ndarray,
    kept: list[str],
    used: list[int],
    sources: list[str],
    labels: list[str],
) -> _RatioWindows:
    """A ratio leaf taken to its targets, a window at a time: the window's
    years stacked, once through `apply_weights`, which gives each target's
    ratio, two sums and weight share in each year, and once through
    `aggregate_gradient`, which gives each year's summed gradient beside
    the two sums again. The two have to give each sum one value. A
    year's gradient is its summed gradient over its summed denominator,
    and a window's share and gradient are their means over its years,
    its weight share the least of its years'. ``cells`` is the valued
    cells by year, component and source, the central value first, and
    ``denominator`` each source's denominator by year."""
    cfg, artifact = run.cfg, run.artifact
    id_fields = list(artifact.schema.id_fields)
    (source_key,) = artifact.schema.source_units.key_columns
    time_col, name = cfg.stats.time_col, cfg.data.denominator_col
    n_components = cells.shape[1]
    used_names = [kept[i] for i in used]
    found = _RatioWindows({}, {}, {}, [], {}, 0.0, {})
    for (lo, hi), label in zip(cfg.stats.run_windows, labels):
        rows = [i for i, year in enumerate(run.years) if lo <= year <= hi]
        years = [run.years[i] for i in rows]
        data = pd.DataFrame(
            {
                source_key: np.tile(np.asarray(kept, dtype=object), len(rows)),
                time_col: np.repeat(np.asarray(years, dtype="int64"), len(kept)),
                "value": cells[rows, 0, :].reshape(-1),
                name: denominator[rows].reshape(-1),
            }
        )
        try:
            applied = apply_weights(
                artifact,
                data,
                kind="ratio",
                weight=cfg.weights.weight,
                data_version=cfg.data.version,
                value_col="value",
                denominator_col=name,
                policies=_policies(cfg),
                restrict_to_sources=[(s,) for s in sources],
                allow_partial_coverage=run.allow_partial_coverage,
            )
        except ValueError as error:
            raise _LeafRefused(str(error)) from error
        for reason, keys in applied.targets.left_out.items():
            # a target whose every year lacks a ratio is a short window
            if reason != ZERO_DENOMINATOR:
                found.left_out.setdefault(reason, set()).update(keys)
        parts = applied.parts
        # each year's components with its denominator after them, by source
        stacked = np.concatenate(
            [cells[rows][:, :, used], denominator[rows][:, None, used]], axis=1
        ).reshape(len(rows) * (n_components + 1), len(used))
        targets, aggregated = aggregate_gradient(
            artifact, used_names, stacked, weight=cfg.weights.weight
        )
        aggregated = aggregated.reshape(len(targets), len(rows), n_components + 1)
        keys = _ids(targets, id_fields)
        at = {key: t for t, key in enumerate(keys)}
        by_row = _ids(parts, id_fields)
        apart = sorted(set(at) ^ set(by_row))
        if apart:
            one = "aggregate_gradient" if apart[0] in at else "apply_weights"
            raise _LeafRefused(
                f"target {apart[0]} is a target of {one} and not of the other "
                f"in window {label}, one of {len(apart)} such. The gradient is "
                f"aggregated by aggregate_gradient and the ratio by "
                f"apply_weights, and the two have to keep the same targets."
            )
        t_of = np.array([at[key] for key in by_row], dtype="int64")
        y_of = pd.Index(years).get_indexer(parts[time_col].to_numpy())
        shape = (len(keys), len(rows))
        sums = {}
        for column in ("value", SHARE_COLUMN, NUMERATOR_COLUMN, DENOMINATOR_COLUMN):
            held = np.full(shape, np.nan)
            held[t_of, y_of] = parts[column].to_numpy(dtype="float64")
            sums[column] = held
        for what, ours, theirs in (
            ("numerator", aggregated[:, :, 0], sums[NUMERATOR_COLUMN]),
            ("denominator", aggregated[:, :, -1], sums[DENOMINATOR_COLUMN]),
        ):
            size = np.maximum(np.abs(ours), np.abs(theirs))
            with np.errstate(divide="ignore", invalid="ignore"):
                apart_by = np.where(size > 0, np.abs(ours - theirs) / size, 0.0)
            over = ~(apart_by <= TWO_AGGREGATIONS_TOLERANCE)
            if over.any():
                t, y = (int(i) for i in np.argwhere(over)[0])
                raise _LeafRefused(
                    f"target {keys[t]} in year {years[y]} of window {label}: "
                    f"the {what} is {float(ours[t, y])!r} by aggregate_gradient "
                    f"and {float(theirs[t, y])!r} by apply_weights, a relative "
                    f"difference of {float(apart_by[t, y]):.1e}, over the "
                    f"tolerance of {TWO_AGGREGATIONS_TOLERANCE:.0e}. The "
                    f"gradient is aggregated by the first and the ratio by the "
                    f"second, so a leaf where they differ is not written."
                )
            found.worst = max(found.worst, float(apart_by.max(initial=0.0)))
        summed = sums[DENOMINATOR_COLUMN]
        ratio_held = np.isfinite(summed) & (summed != 0)
        whole = ratio_held.all(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            gradient = (aggregated[:, :, 1:-1] / summed[:, :, None]).mean(axis=1)
        share = sums["value"].mean(axis=1)
        least = sums[SHARE_COLUMN].min(axis=1)
        mean_denominator = summed.mean(axis=1)
        for t, key in enumerate(keys):
            if not whole[t]:
                found.short.append(
                    {
                        "target": list(key),
                        "window": label,
                        "years": int(ratio_held[t].sum()),
                        "of": len(rows),
                    }
                )
                continue
            found.by_weights.setdefault(key, {})[label] = (
                float(share[t]),
                float(least[t]),
            )
            found.gradients.setdefault(key, {})[label] = gradient[t]
            found.denominators.setdefault(key, {})[label] = float(mean_denominator[t])
        found.id_types = {f: parts[f].dtype for f in id_fields}
    found.short.sort(key=lambda row: (row["target"], labels.index(row["window"])))
    return found


def _leaf_outcome(run: _Run, leaf: DeltaLeaf) -> dict:
    """Aggregate ``leaf``, write its file, and give its record. Raises
    `_LeafRefused` with the reason where the leaf is refused."""
    import netCDF4

    cfg = run.cfg
    time_col, region_dim = cfg.stats.time_col, cfg.data.region_dim
    started = time.perf_counter()
    reading = 0.0
    artifact = run.artifact
    id_fields = list(artifact.schema.id_fields)
    (source_key,) = artifact.schema.source_units.key_columns
    files = leaf.files()
    gradient_files = [what for what in files if what.startswith("the gradient")]
    sources: dict[str, dict] = {}
    worst = {
        what: {"worst_in_roundings": 0.0, "year": None, "region": None}
        for what in gradient_files
    }
    names = dict(
        variable=cfg.delta.gradient_col,
        vcv_variable=cfg.delta.covariance_col,
        value_variable=cfg.delta.stored_variance_col,
        coefficient_dim=cfg.delta.coefficient_dim,
        time=time_col,
        region_labels=cfg.data.region_labels,
    )
    with contextlib.ExitStack() as stack:
        # a gradient file is read as `read_gradient_leaf` reads it, held
        # open over the run's years
        opened: dict = {}
        for what, path in files.items():
            if what not in gradient_files:
                opened[what] = stack.enter_context(netCDF4.Dataset(path))
                if cfg.delta.gradient_col in opened[what].variables:
                    raise _LeafRefused(
                        f"{what}, {path}, {_of_the_other_tree(cfg, False)}"
                    )
                continue
            try:
                opened[what] = stack.enter_context(GradientFile(path, **names))
            except KeyError as error:
                if error.args == (cfg.delta.gradient_col,):
                    raise _LeafRefused(
                        f"{what}, {path}, {_of_the_other_tree(cfg, True)}"
                    ) from None
                raise _LeafRefused(
                    f"{what}, {path}, has no variable or dimension {error}."
                ) from None
            except ValueError as error:
                raise _LeafRefused(
                    f"{what}, {path}, is refused, since {error}."
                ) from None
            if names["value_variable"] not in opened[what].dataset.variables:
                raise _LeafRefused(
                    f"{what}, {path}, has no variable {names['value_variable']!r}, "
                    f"the variance a gradient file stores."
                )
        rows: dict[str, dict[int, int]] = {}
        regions: Optional[list[str]] = None
        covariance: Optional[np.ndarray] = None
        covariance_sha = None
        for what, held_open in opened.items():
            where = f"{what}, {files[what]},"
            of_gradients = what in gradient_files
            ds = held_open.dataset if of_gradients else held_open
            held = (
                held_open.years
                if of_gradients
                else [int(y) for y in np.ma.getdata(ds.variables[time_col][:])]
            )
            rows[what] = {year: i for i, year in enumerate(held)}
            lacking = [y for y in run.years if y not in rows[what]]
            if lacking:
                raise _LeafRefused(
                    f"{where} lacks the years {lacking} that the windows take."
                )
            labels = (
                held_open.regions
                if of_gradients
                else [str(r) for r in ds.variables[cfg.data.region_labels][:]]
            )
            if regions is None:
                regions = labels
            elif labels != regions:
                raise _LeafRefused(
                    f"{where} holds other regions, or the same in another "
                    f"order, than {next(iter(files))}."
                )
            sources[what] = {
                "path": str(files[what]),
                "version_stated": (
                    str(ds.getncattr("version")) if "version" in ds.ncattrs() else None
                ),
                "years": [min(held), max(held)],
                "regions_sha256": hashlib.sha256(
                    "\n".join(labels).encode()
                ).hexdigest(),
            }
            if of_gradients:
                sha = _covariance_sha256(held_open.covariance)
                sources[what]["covariance_sha256"] = sha
                if covariance is None:
                    covariance, covariance_sha = held_open.vcv, sha
                elif sha != covariance_sha:
                    raise _LeafRefused(
                        "its two gradient files hold different covariances."
                    )
        if run.coefficients is not None:
            n = len(run.coefficients.gamma)
            if covariance.shape[0] != n:
                raise _LeafRefused(
                    f"its gradient files hold {covariance.shape[0]} coefficients, "
                    f"and the csvv's gamma has {n}. The central value is the "
                    f"coefficients times the gradient, coefficient for coefficient."
                )
            if covariance_sha != run.coefficients.covariance_sha256:
                raise _LeafRefused(
                    "its gradient files hold a covariance that is not the csvv's "
                    "gammavcv as float32. A gradient is of the regression whose "
                    "covariance it holds, and its central value is taken from "
                    "that regression's coefficients alone."
                )
        left_out = {s.id for s in cfg.sources.left_out}
        keep = np.array([r not in left_out for r in regions])
        kept = [r for r in regions if r not in left_out]
        factors = _factors(run, leaf, source_key, kept)
        n_coefficients = covariance.shape[0]
        cells = np.empty((len(run.years), 1 + n_coefficients, len(kept)))
        order = list(opened)
        after = {what: order[i + 1 :] for i, what in enumerate(order)}
        for y, year in enumerate(run.years):
            parts: dict[str, np.ndarray] = {}
            for what, held_open in opened.items():
                at = time.perf_counter()
                if what in gradient_files:
                    one = held_open.leaf(year)
                    read, stored = one.gradient, one.stored_variance
                else:
                    read = _by_name(
                        held_open.variables[cfg.data.value_col],
                        [region_dim],
                        rows[what][year],
                        time_col,
                    )[None]
                reading += time.perf_counter() - at
                if what in gradient_files:
                    try:
                        _check_variance(
                            read, covariance, stored, regions, year, worst[what]
                        )
                    except _LeafRefused as refusal:
                        raise _LeafRefused(
                            f"{what}, {files[what]}, {refusal} "
                            f"{_not_read(run.years, y, after[what])}"
                        ) from None
                bad = ~np.isfinite(read[:, keep]).all(axis=0)
                if bad.any():
                    names = [kept[i] for i in np.flatnonzero(bad)[:3]]
                    raise _LeafRefused(
                        f"{what}, {files[what]}, is not finite in year {year} "
                        f"for {int(bad.sum())} of the sources the run keeps "
                        f"(first: {names}). A mean over a window passes over a "
                        f"NaN in silence, so the leaf is refused. A source "
                        f"with no value on purpose is named in "
                        f"[[sources.left_out]] with its reason. "
                        f"{_not_read(run.years, y, after[what])}"
                    )
                parts[what] = read[:, keep]
            central, gradient = (
                (
                    parts[f"the {tree} tree's file"]
                    - parts[f"the {tree} tree's histclim file"]
                    if f"the {tree} tree's histclim file" in parts
                    else parts[f"the {tree} tree's file"]
                )
                if f"the {tree} tree's file" in parts
                else None
                for tree in ("central", "gradient")
            )
            if run.coefficients is not None:
                # linear in the coefficients, so the central value of the
                # difference is the coefficients times its gradient
                central = (run.coefficients.gamma @ gradient)[None]
            # the central value rides as one more component, so that it
            # is valued, windowed and aggregated by the same arithmetic
            cell = np.concatenate([central, gradient])
            for step in cfg.step:
                operand = step.constant if step.by is None else factors[step.by][y]
                cell = cell * operand if step.op == "multiply" else cell / operand
            cells[y] = cell
    labels = [_window_label(lo, hi) for lo, hi in cfg.stats.run_windows]
    weighted = artifact.frame[
        artifact.frame[weight_column(cfg.weights.weight)].notna()
        & (artifact.frame[weight_column(cfg.weights.weight)] != 0)
    ]
    in_weights = set(artifact.frame[source_key])
    used = [i for i, r in enumerate(kept) if r in in_weights]
    used_names = [kept[i] for i in used]
    if cfg.data.kind == "ratio":
        ratio = _ratio_windows(
            run,
            cells,
            factors[cfg.data.denominator_col],
            kept,
            used,
            sorted(in_weights - left_out),
            labels,
        )
        del cells
        by_weights = ratio.by_weights
        worst_tie = ratio.worst
        left_by_weights = ratio.left_out
        id_types = ratio.id_types
    else:
        by_weights, worst_tie, left_by_weights, id_types, by_gradient, partial = (
            _window_means(run, cells, kept, used, used_names, left_out, labels)
        )
        del cells

    # the two measures of a target's people, over the targets kept so far
    people = factors[cfg.targets.people].sum(axis=0)[used]
    people_targets, by_target = aggregate_gradient(
        artifact, used_names, people[None], weight=cfg.weights.weight
    )
    none_by_join = {
        key
        for key, total in zip(_ids(people_targets, id_fields), by_target[:, 0])
        if total == 0 and key in by_weights
    }
    raw = raw_column(cfg.weights.weight)
    none_by_weights: set[tuple] = set()
    if raw in artifact.frame:
        own = artifact.frame.groupby(id_fields, sort=False)[raw].sum()
        none_by_weights = {
            (key if isinstance(key, tuple) else (key,))
            for key, total in own.items()
            if total == 0
        } & set(by_weights)
    decides = none_by_join if cfg.targets.no_people_by == "join" else none_by_weights
    kept_targets = sorted(set(by_weights) - decides)

    fed_by = weighted.groupby(id_fields, sort=False)[source_key].agg(set)
    emptied = [
        {
            "target": list(key if isinstance(key, tuple) else (key,)),
            "sources": sorted(fed),
        }
        for key, fed in sorted(fed_by.items())
        if fed <= left_out
    ]
    left = {
        **{reason: _listed(keys) for reason, keys in left_by_weights.items() if keys},
        **({EVERY_SOURCE_LEFT_OUT: emptied} if emptied else {}),
        **({NO_PEOPLE: _listed(decides)} if decides else {}),
    }

    if cfg.data.kind == "ratio":
        # a target and window whose window has a year without a ratio has
        # no row
        held = [
            (key, label)
            for key in kept_targets
            for label in labels
            if label in by_weights[key]
        ]
        frame = pd.DataFrame(
            [
                (*key, label, *by_weights[key][label], ratio.denominators[key][label])
                for key, label in held
            ],
            columns=id_fields + ["window", "value", SHARE_COLUMN, DENOMINATOR_COLUMN],
        ).astype(id_types)
        gradients = np.array(
            [ratio.gradients[key][label] for key, label in held]
        ).reshape(len(frame), n_coefficients)
        partial = len({key for key, label in held if by_weights[key][label][1] < 1.0})
    else:
        frame = pd.DataFrame(
            [
                (*key, label, *by_weights[key][label])
                for key in kept_targets
                for label in labels
            ],
            columns=id_fields + ["window", "value", SHARE_COLUMN],
        ).astype(id_types)
        gradients = np.array(
            [
                by_gradient[key][w, 1:]
                for key in kept_targets
                for w in range(len(labels))
            ]
        ).reshape(len(frame), n_coefficients)
    path = run.folder.joinpath(*leaf.values[:-1], f"{leaf.values[-1]}.parquet")
    record = {
        "format": LEAF_FORMAT,
        "leaf": list(leaf.values),
        "coefficients": n_coefficients,
        "covariance": covariance_sha,
    }
    _write_leaf(path, frame, gradients, record)
    done = time.perf_counter() - started
    peak = peak_resident_bytes()
    return {
        **record,
        **file_record(path, run.folder.parent),
        "rows": len(frame),
        "sources": sources,
        "variance_check": worst,
        "two_aggregations": {"worst_relative_difference": worst_tie},
        "targets": {
            "asked": int(artifact.frame.groupby(id_fields, sort=False).ngroups),
            "kept": len(kept_targets),
            "partial": partial,
            "left_out": left,
            "no_people": {
                "decided_by": cfg.targets.no_people_by,
                "by_join": _listed(none_by_join),
                "by_weights": _listed(none_by_weights),
                "by_join_only": _listed(none_by_join - none_by_weights),
                "by_weights_only": _listed(none_by_weights - none_by_join),
            },
            **({"short_windows": ratio.short} if cfg.data.kind == "ratio" else {}),
        },
        "seconds": {
            "read": round(reading, 3),
            "arithmetic": round(done - reading, 3),
        },
        "worker_peak_gb": None if peak is None else round(peak / 1e9, 2),
        "_covariance": covariance,
    }


def _write_leaf(
    path: Path, frame: pd.DataFrame, gradients: np.ndarray, record: dict
) -> None:
    """Write an aggregated leaf, its rows with the gradient as a list of
    one number a coefficient, and ``record`` in the footer."""
    table = pa.Table.from_pandas(frame, preserve_index=False).append_column(
        "gradient",
        pa.FixedSizeListArray.from_arrays(
            pa.array(gradients.reshape(-1), type=pa.float64()), gradients.shape[1]
        ),
    )
    table = table.replace_schema_metadata({LEAF_KEY: json.dumps(record).encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = leaf_format._temporary(path)
    pq.write_table(table, tmp)
    leaf_format._replace(tmp, path)


def read_delta_leaf(path: str | Path) -> DeltaLeafTable:
    """An aggregated delta leaf as `run_delta` wrote it. Raises if the
    file is not one."""
    table = pq.read_table(path)
    said = (table.schema.metadata or {}).get(LEAF_KEY)
    if said is None:
        raise ValueError(f"{path} is not an aggregated delta leaf")
    record = json.loads(said)
    gradient = (
        table.column("gradient")
        .combine_chunks()
        .flatten()
        .to_numpy()
        .reshape(table.num_rows, record["coefficients"])
    )
    return DeltaLeafTable(
        frame=table.drop_columns(["gradient"]).to_pandas(),
        gradient=gradient,
        record=record,
    )


def _write_covariance(path: Path, matrix: np.ndarray, sha: str) -> None:
    table = pa.table(
        {
            "covariance": pa.FixedSizeListArray.from_arrays(
                pa.array(matrix.reshape(-1), type=pa.float64()), matrix.shape[1]
            )
        }
    ).replace_schema_metadata({COVARIANCE_KEY: sha.encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = leaf_format._temporary(path)
    pq.write_table(table, tmp)
    leaf_format._replace(tmp, path)


def read_covariance(path: str | Path) -> np.ndarray:
    """A covariance `run_delta` wrote beside its leaves, coefficient by
    coefficient. Raises if the file is not one."""
    table = pq.read_table(path)
    if COVARIANCE_KEY not in (table.schema.metadata or {}):
        raise ValueError(f"{path} is not a covariance of a delta run")
    flat = table.column("covariance").combine_chunks().flatten().to_numpy()
    return flat.reshape(table.num_rows, -1)


def _aggregate_leaf(leaf: DeltaLeaf) -> dict:
    """The record of ``leaf`` aggregated, or the reason it is refused
    for under "refused"."""
    try:
        return _leaf_outcome(_RUN, leaf)
    except _LeafRefused as refusal:
        return {"leaf": list(leaf.values), "refused": f"leaf {leaf.name}: {refusal}"}


def _declared(cfg: DeltaPipelineConfig) -> dict:
    """What ``cfg`` declares of its leaves, as a leaves manifest holds
    it. Everything here decides what a leaf says, and nothing here is
    read from a file."""
    declared = {
        "levels": list(cfg.tree.levels),
        "expect": cfg.tree.expect,
        "trees": {
            "gradient": cfg.tree.gradient.model_dump(exclude_none=True),
            **(
                {"central": cfg.tree.central.model_dump(exclude_none=True)}
                if cfg.tree.central is not None
                else {
                    "central_from_coefficients": (
                        cfg.tree.central_from_coefficients.model_dump()
                    )
                }
            ),
        },
        "delta": cfg.delta.model_dump(),
        # a run without a central tree declares nothing of its files
        "data": cfg.data.model_dump(exclude_none=True),
        "units": {
            **(
                {"stated": cfg.data.units_stated}
                if cfg.data.units_stated is not None
                else {}
            ),
            "declared": cfg.data.units,
            "gradient_stated": cfg.delta.gradient_units_stated,
        },
        # the partial coverage accepted only where the config declares it
        "weights": cfg.weights.model_dump(exclude_none=True),
        "joins": [
            {
                "name": join.name,
                "path": join.path,
                "value": join.value,
                "keys": dict(join.keys),
                "fixed": dict(join.fixed),
            }
            for join in cfg.join
        ],
        "steps": [step.model_dump(exclude_none=True) for step in cfg.step],
        "sources": {"left_out": [s.model_dump() for s in cfg.sources.left_out]},
        "targets": cfg.targets.model_dump(),
        "policies": cfg.policies.model_dump(),
        "windows": [list(window) for window in cfg.stats.run_windows],
    }
    # as a manifest read back holds it
    return json.loads(json.dumps(declared))


def _as_declared(manifest: dict, declared: dict) -> dict:
    """The part of a leaves manifest that `_declared` gives, without
    what the aggregate read and added to it."""
    said = {key: manifest.get(key) for key in declared}
    if isinstance(said["weights"], dict):
        # a partial coverage, or a grouping, the leaves were written under
        # is declared whether or not the config declares one
        keys = [*declared["weights"]]
        for key in ("partial_coverage", "group_by"):
            if key in said["weights"] and key not in keys:
                keys.append(key)
        said["weights"] = {key: said["weights"].get(key) for key in keys}
    if isinstance(said["joins"], list) and declared["joins"]:
        said["joins"] = [
            {key: join.get(key) for key in declared["joins"][0]}
            for join in said["joins"]
        ]
    return said


def _leaves_document(
    cfg: DeltaPipelineConfig, plan: DeltaPlan, kept: list[str]
) -> dict:
    """What a leaves manifest says of the run, before its leaves.
    ``kept`` is the regions of the leaves less the sources left out."""
    artifact, hashes = _load_hashed(WeightsArtifact, cfg.weights.dir, cfg.weights.stem)
    coverage = _source_coverage(cfg, kept, artifact)
    tables = {
        j.name: load_table(j, numeric=j.name in _computing(cfg)) for j in cfg.join
    }
    declared = _declared(cfg)
    return {
        "kind": LEAVES_KIND,
        "format": LEAVES_FORMAT,
        **declared,
        "weights": {
            **declared["weights"],
            "normalization": artifact.normalization,
            "sha256": hashes,
        },
        "joins": [
            {
                **join,
                "sha256": tables[join["name"]].sha256,
                "rows": int(tables[join["name"]].file_rows),
            }
            for join in declared["joins"]
        ],
        **(
            {
                "csvv": {
                    "sha256": coefficients.sha256,
                    "coefficients": len(coefficients.gamma),
                    "gammavcv_float32_sha256": coefficients.covariance_sha256,
                }
            }
            if (coefficients := _coefficients_of(cfg)) is not None
            else {}
        ),
        "source_coverage": {
            "unmatched": _listed(coverage.unmatched),
            "zero_weight": _listed(coverage.zero_weight),
            "absent_from_data": _listed(coverage.absent_from_data),
        },
        "years": plan.years,
        "two_aggregations": {"relative_tolerance": TWO_AGGREGATIONS_TOLERANCE},
        "variance_check": {
            "float32_roundings": VARIANCE_ROUNDINGS,
            "of": "|g| |V| |g|",
        },
    }


def _versions_stated(written: list[dict]) -> dict:
    """The versions the files of each tree state of themselves, each
    with the number of files that state it, over the leaves written.
    The two trees are two runs of the projection, and a reader who sets
    one run's output beside another's needs to see how far apart each
    pair was built."""
    counts: dict[str, dict[str, int]] = {"gradient": {}, "central": {}}
    for outcome in written:
        for what, source in outcome["sources"].items():
            tree = "gradient" if what.startswith("the gradient") else "central"
            said = source["version_stated"]
            name = "none" if said is None else said
            counts[tree][name] = counts[tree].get(name, 0) + 1
    return counts


def run_delta(cfg: DeltaPipelineConfig, *, stage: str) -> DeltaResult:
    """Run ``cfg``. Stage "aggregate" takes the leaves to their targets
    and writes them with their leaves manifest. Stage "reduce" mixes
    the models of leaves written before and writes the statistics with
    their manifest. Stage "all" does both.

    Raises `DeltaRefused` with the reason where the plan is refused,
    before anything is written, where the output folder holds what the
    stage would write, or where a leaf is refused. A leaf refused stops
    the aggregate, at the first cell it is refused for. The leaves
    written before it stay, and the manifest says the run was refused,
    at which leaf and why, and names the leaves that were not started.
    The reduce is refused over leaves that are not a whole run's, that
    another declaration wrote, or whose bytes are not the ones
    recorded."""
    if stage not in ("all", "aggregate", "reduce"):
        raise ValueError(f"stage {stage!r} is not 'all', 'aggregate' or 'reduce'")
    statistics_manifest = Path(cfg.output.dir) / f"{cfg.output.stem}.manifest.json"
    if stage != "aggregate" and statistics_manifest.exists():
        raise DeltaRefused(
            f"{statistics_manifest.parent} already holds the statistics of a "
            f"run under the stem {cfg.output.stem!r}, by "
            f"{statistics_manifest.name}. Give output.stem or output.dir "
            f"another value, or remove that run."
        )
    if stage == "reduce":
        return _reduce(cfg, None)
    aggregated = _aggregate(cfg)
    return aggregated if stage == "aggregate" else _reduce(cfg, aggregated)


def _aggregate(cfg: DeltaPipelineConfig) -> DeltaResult:
    """The aggregate stage of `run_delta`."""
    manifest_path = _leaves_manifest_path(cfg)
    if manifest_path.exists():
        raise DeltaRefused(
            f"{manifest_path.parent} already holds the leaves of a run under "
            f"the stem {cfg.output.stem!r}, by {manifest_path.name}. Give "
            f"output.stem or output.dir another value, or remove that run."
        )
    plan = plan_delta(cfg)
    if plan.refusals:
        raise DeltaRefused("\n".join(plan.refusals))
    document = _leaves_document(cfg, plan, plan.kept)
    order = {leaf.values: i for i, leaf in enumerate(plan.leaves)}
    outcomes: list[dict] = []

    def take(outcome: dict) -> None:
        outcomes.append(outcome)
        if "refused" in outcome:
            raise StopAfterInFlight

    try:
        if cfg.run.n_workers > 1 and len(plan.leaves) > 1:
            run_in_waves(
                _aggregate_leaf,
                plan.leaves,
                n_workers=cfg.run.n_workers,
                per_worker=_LEAVES_PER_WORKER,
                initializer=_set_up,
                initargs=(cfg, plan.years),
                on_result=take,
                name=lambda leaf: leaf.name,
                what="the aggregate of a delta run",
            )
        else:
            _set_up(cfg, plan.years)
            for leaf in plan.leaves:
                take(_aggregate_leaf(leaf))
    except StopAfterInFlight:
        pass
    outcomes.sort(key=lambda outcome: order[tuple(outcome["leaf"])])
    refused = [
        {"leaf": outcome["leaf"], "reason": outcome["refused"]}
        for outcome in outcomes
        if "refused" in outcome
    ]
    written = [outcome for outcome in outcomes if "refused" not in outcome]
    met = {tuple(outcome["leaf"]) for outcome in outcomes}
    not_started = [list(leaf.values) for leaf in plan.leaves if leaf.values not in met]
    folder = _leaves_dir(cfg)
    covariances: dict[str, dict] = {}
    for outcome in written:
        matrix, sha = outcome.pop("_covariance"), outcome["covariance"]
        if sha not in covariances:
            path = folder / cfg.output.stem / f"covariance.{sha[:16]}.parquet"
            _write_covariance(path, matrix, sha)
            at = file_record(path, folder)
            covariances[sha] = {
                "sha256": sha,
                "file": at["file"],
                "size": at["size"],
                "file_sha256": at["sha256"],
            }
    manifest = {
        **document,
        "complete": not refused,
        **(
            {
                "refused": refused[0],
                **({"refused_too": refused[1:]} if refused[1:] else {}),
                "not_started": not_started,
            }
            if refused
            else {}
        ),
        "covariances": [covariances[sha] for sha in sorted(covariances)],
        "versions_stated": _versions_stated(written),
        "leaves": written,
        "package_versions": collect_package_versions(),
    }
    folder.mkdir(parents=True, exist_ok=True)
    # as it is on disk, which is what a result hands back
    manifest = leaf_format.write_document(manifest_path, manifest, cfg.roots)
    if refused:
        # one refusal stops the run, so it is the first met and says
        # nothing of the leaves after it
        stopped = (
            f"The run stopped at that leaf. Of its {len(plan.leaves)} leaves: "
            f"{len(written)} aggregated and written, {len(refused)} refused, "
            f"{len(not_started)} not started."
        )
        if refused[1:]:
            stopped += (
                " The other refusals are in the leaves manifest, under refused_too."
            )
        if not_started:
            stopped += (
                " Nothing was read of a leaf not started, and the leaves "
                "manifest names each under not_started."
            )
        raise DeltaRefused(f"{refused[0]['reason']} {stopped}")
    return DeltaResult(
        leaves_manifest_path=manifest_path,
        leaf_paths={
            "/".join(outcome["leaf"]): folder / outcome["file"] for outcome in written
        },
        manifest=manifest,
    )


STATISTICS_KIND = "delta statistics"
# 2: under "roots", the roots the document names, and every path the run
# read by a root's name and the part below it. A total copies of each
# run's trees what they were read as, and not where they were.
STATISTICS_FORMAT = 2
# The rows whose quantiles are solved at once.
_ROWS_AT_ONCE = 16384


def _recorded_bytes(path: Path, sha256: str, what: str) -> bytes:
    """The bytes of ``path``, read once, where their hash is ``sha256``.
    Raises `DeltaRefused` where the file is gone or is another."""
    try:
        held = path.read_bytes()
    except OSError as error:
        raise DeltaRefused(f"{what}: {path} cannot be read ({error}).") from error
    if hashlib.sha256(held).hexdigest() != sha256:
        raise DeltaRefused(
            f"{what}: {path} is not the file the leaves manifest records. Its "
            f"sha256 is another, so it was written again or changed after "
            f"the aggregate."
        )
    return held


@dataclass
class _WrittenRun:
    """The leaves of a whole run as its leaves manifest records them,
    with its covariances read."""

    manifest_path: Path
    said: dict
    covariances: dict[str, np.ndarray]

    @property
    def folder(self) -> Path:
        return self.manifest_path.parent

    def entry(self, values: list[str]) -> dict:
        """The record of the leaf of ``values``. Raises `DeltaRefused`
        where the manifest has none."""
        for entry in self.said["leaves"]:
            if entry["leaf"] == list(values):
                return entry
        raise DeltaRefused(
            f"leaf {'/'.join(values)} is not in the leaves manifest "
            f"{self.manifest_path}."
        )


def _written_run(manifest_path: Path) -> _WrittenRun:
    """The run whose leaves manifest is at ``manifest_path``. Raises
    `DeltaRefused` where there is none, where it is not a delta run's,
    where its aggregate was refused, or where a covariance is not the
    file recorded."""
    if not manifest_path.exists():
        raise DeltaRefused(
            f"{manifest_path.parent} has no leaves manifest "
            f"{manifest_path.name}. The models are mixed from leaves an "
            f"aggregate wrote. Run --stage aggregate first, or the whole run."
        )
    said = json.loads(manifest_path.read_bytes())
    if said.get("kind") != LEAVES_KIND or said.get("format") not in READ_LEAVES_FORMATS:
        raise DeltaRefused(
            f"{manifest_path} is not the leaves manifest of a delta run of "
            f"format {' or '.join(str(f) for f in READ_LEAVES_FORMATS)}."
        )
    if not said.get("complete"):
        at = said.get("refused") or {}
        raise DeltaRefused(
            f"the aggregate that wrote {manifest_path} was refused at leaf "
            f"{'/'.join(at.get('leaf', []))}, so its leaves are not a whole "
            f"run's. Its reason: {at.get('reason')}"
        )
    covariances = {}
    for record in said["covariances"]:
        held = _recorded_bytes(
            manifest_path.parent / record["file"],
            record["file_sha256"],
            "a covariance of the run",
        )
        table = pq.read_table(pa.BufferReader(held))
        flat = table.column("covariance").combine_chunks().flatten().to_numpy()
        covariances[record["sha256"]] = flat.reshape(table.num_rows, -1)
    return _WrittenRun(manifest_path=manifest_path, said=said, covariances=covariances)


@dataclass
class _Normals:
    """One leaf as the normals of its rows. It holds the rows' keys
    with their weight share, each row's mean and variance, and which
    rows had a variance raised to zero. A ratio's leaf holds each row's
    denominator too, None in a leaf of another kind."""

    rows: pd.DataFrame
    mean: np.ndarray
    variance: np.ndarray
    raised: np.ndarray
    denominator: Optional[np.ndarray] = None


def _normals(run: _WrittenRun, values: list[str]) -> _Normals:
    """The leaf of ``values`` in ``run``, its bytes checked against the
    manifest, with the variance g V g' of each row. Raises `DeltaRefused`
    where the file is not the one recorded or a variance is below zero."""
    leaf = "/".join(values)
    entry = run.entry(values)
    held = _recorded_bytes(run.folder / entry["file"], entry["sha256"], f"leaf {leaf}")
    table = pq.read_table(pa.BufferReader(held))
    frame = table.drop_columns(["gradient"]).to_pandas()
    gradient = (
        table.column("gradient")
        .combine_chunks()
        .flatten()
        .to_numpy()
        .reshape(table.num_rows, entry["coefficients"])
    )
    # a ratio's denominator is a value of its row, and no key
    keys = [
        c for c in frame.columns if c not in ("value", SHARE_COLUMN, DENOMINATOR_COLUMN)
    ]
    try:
        variance, raised = gradient_functions.variances_at_targets(
            gradient, run.covariances[entry["covariance"]]
        )
    except NegativeVariance as negative:
        at = frame[keys].iloc[negative.row]
        target = tuple(at.drop("window"))
        raise DeltaRefused(
            f"leaf {leaf}: target {target} in window {at['window']}: "
            f"{negative}. The variance of a normal is not below zero, so the "
            f"covariance the leaf was written with is not one."
        ) from None
    return _Normals(
        rows=frame[keys + [SHARE_COLUMN]],
        mean=frame["value"].to_numpy(dtype="float64"),
        variance=variance,
        raised=raised,
        denominator=(
            frame[DENOMINATOR_COLUMN].to_numpy(dtype="float64")
            if DENOMINATOR_COLUMN in frame
            else None
        ),
    )


def _one_denominator(one: _Normals, other: _Normals) -> bool:
    """Whether two leaves' rows have one denominator, bit for bit, or
    neither has one."""
    if one.denominator is None or other.denominator is None:
        return one.denominator is None and other.denominator is None
    return one.denominator.tobytes() == other.denominator.tobytes()


def _raised_rows(
    rows: pd.DataFrame,
    scenario: dict[str, str],
    members: list[str],
    raised: np.ndarray,
    run: Optional[str] = None,
) -> list[dict]:
    """The rows of a scenario with a variance raised to zero in some
    model, each with its target, its window and those models.
    ``raised`` is row by member, and ``run`` names the run where the
    rows are of one of a total's two."""
    ids = [c for c in rows.columns if c not in ("window", SHARE_COLUMN)]
    targets = [list(key) for key in _ids(rows, ids)]
    return [
        {
            **({} if run is None else {"run": run}),
            "scenario": scenario,
            "target": targets[at],
            "window": rows["window"].iloc[at],
            "models": [m for m, was in zip(members, raised[at]) if was],
        }
        for at in map(int, np.flatnonzero(raised.any(axis=1)))
    ]


def _raised_record(raised: list[dict], n_models: int) -> dict:
    """What a manifest says of the variances raised to zero, which is
    how many, the targets and windows with the models of each, and
    those with no variance left in any model."""
    return {
        "count": sum(len(row["models"]) for row in raised),
        "targets": raised,
        "in_every_model": [
            {key: value for key, value in row.items() if key != "models"}
            for row in raised
            if len(row["models"]) == n_models
        ],
    }


def _say_raised(manifest: dict) -> None:
    """Print what a run raised to zero, with the threshold, and nothing
    where it raised nothing."""
    said = manifest["variances_raised_to_zero"]
    if not said["count"]:
        return
    both = said.get("in_every_model_of_both_runs")
    print(
        f"Variances below zero by a rounding, given as zero: {said['count']}, "
        f"in {len(said['targets'])} targets and windows"
        f"{'' if both is None else ' of a run'}. One further below "
        f"zero than {NEGATIVE_VARIANCE_TOLERANCE:.0e} of |g| |V| |g| is refused."
    )
    every = said["in_every_model"]

    def named(row: dict) -> str:
        return (
            f"{tuple(row['target'])} in {row['window']} of "
            f"{'/'.join(row['scenario'].values())}"
        )

    if every and both is None:
        print(
            f"In {len(every)} of those targets and windows the variance is zero "
            f"in every model, so the quantiles there are those of the models' "
            f"central values alone (first: {named(every[0])}). The manifest "
            f"lists them."
        )
    elif every:
        print(
            f"In {len(every)} of those the variance of the run is zero in every "
            f"model. Zero in every model of both runs, where the quantiles are "
            f"those of the models' central values alone: {len(both)}"
            f"{f' (first: {named(both[0])})' if both else ''}. The manifest "
            f"lists them."
        )


def _same_rows(one: pd.DataFrame, other: pd.DataFrame) -> bool:
    return list(one.itertuples(index=False, name=None)) == list(
        other.itertuples(index=False, name=None)
    )


def _model_weights(stats: "DeltaStatsConfig", members: list[str]):
    """The weights table of ``stats`` and each member's weight, in the
    order of ``members``. Raises `DeltaRefused` where a member has no
    row, where a row whose weight is not zero is taken by no member, or
    where the weights cannot mix."""
    try:
        weights = read_model_weights(
            stats.model_weights, table_names=stats.model_weight_names
        )
        weights.check_whole(members)
    except (ValueError, OSError) as error:
        raise DeltaRefused(
            f"the model weights at {stats.model_weights}: {error}"
        ) from error
    by_member = np.array([weights.weight_of(member) for member in members])
    if not np.isfinite(by_member).all() or (by_member < 0).any() or not by_member.sum():
        raise DeltaRefused(
            f"the model weights at {stats.model_weights} give the models "
            f"mixed {dict(zip(members, by_member.tolist()))}. A weight is a "
            f"number that is not below zero, and they cannot all be zero."
        )
    return weights, by_member


def _mixed(
    stats: "DeltaStatsConfig",
    rows: pd.DataFrame,
    scenario: dict[str, str],
    mean: np.ndarray,
    variance: np.ndarray,
    by_member: np.ndarray,
) -> pd.DataFrame:
    """The statistics of a scenario's rows, which are the mean and the
    quantiles of the mixture of each row's normals, row by member, with
    the members' weights rescaled to sum to one. ``rows`` holds the keys
    of the rows and their weight share, which every member has alike."""
    quantiles = np.asarray(stats.quantiles, dtype="float64")
    columns = {}
    if stats.include_mean:
        columns["mean"] = (mean * by_member).sum(axis=1) / by_member.sum()
    solved = np.concatenate(
        [np.empty((0, len(quantiles)))]
        + [
            mixture_quantile(
                by_member,
                mean[at : at + _ROWS_AT_ONCE],
                variance[at : at + _ROWS_AT_ONCE],
                quantiles,
            ).reshape(-1, len(quantiles))
            for at in range(0, len(mean), _ROWS_AT_ONCE)
        ]
    )
    for i, q in enumerate(stats.quantiles):
        columns[_quantile_label(q)] = solved[:, i]
    labels = list(columns)
    n = len(rows) * len(labels)
    ids = [c for c in rows.columns if c not in ("window", SHARE_COLUMN)]
    return pd.DataFrame(
        {
            **{c: np.repeat(rows[c].to_numpy(), len(labels)) for c in ids},
            **{
                name: np.repeat(np.asarray([value], dtype=object), n)
                for name, value in scenario.items()
            },
            "window": np.repeat(rows["window"].to_numpy(), len(labels)),
            "statistic": np.tile(np.asarray(labels, dtype=object), len(rows)),
            "value": np.stack([columns[name] for name in labels], axis=1).reshape(-1),
            "n_models": np.full(n, mean.shape[1], dtype="int64"),
            SHARE_COLUMN: np.repeat(rows[SHARE_COLUMN].to_numpy(), len(labels)),
        }
    )


def _at_levels(
    stats,
    rows: pd.DataFrame,
    scenario: dict[str, str],
    members: list[tuple[str, ...]],
    mean: np.ndarray,
    variance: np.ndarray,
    warming: WarmingLevels,
) -> list[pd.DataFrame]:
    """The statistics of a scenario's rows at the warming levels of
    ``stats``. In each period its window's rows, and at each level the
    mixture of the normals of the members at it, counting alike. A level
    no member is at has no rows. The columns are `_mixed`'s, with
    ``warming_level`` before ``window``, which names the period, and
    ``n_members``, the members mixed, before ``n_models``, the distinct
    models among them by ``stats.model_dims``. Periods come in the order
    of the config and levels ascending, as a montecarlo run gives them."""
    member_cols = list(stats.warming_levels.member)
    model_at = [member_cols.index(name) for name in stats.model_dims]
    level_of = {
        (i, window.window): window.level
        for i, member in enumerate(members)
        for window in warming.windows_of(member)
    }
    windows = rows["window"].to_numpy()
    pieces = []
    for period in stats.warming_levels.periods:
        label = _window_label(*period.impact_span)
        mask = windows == label
        for level in sorted(period.levels):
            at = [i for i in range(len(members)) if level_of.get((i, label)) == level]
            if not at:
                continue
            piece = _mixed(
                stats,
                rows[mask].reset_index(drop=True),
                scenario,
                mean[mask][:, at],
                variance[mask][:, at],
                np.ones(len(at)),
            )
            piece.insert(
                list(piece.columns).index("window"),
                "warming_level",
                np.full(len(piece), level, dtype="float64"),
            )
            piece.insert(
                list(piece.columns).index("n_models"),
                "n_members",
                np.full(len(piece), len(at), dtype="int64"),
            )
            models = {tuple(members[i][k] for k in model_at) for i in at}
            piece["n_models"] = np.full(len(piece), len(models), dtype="int64")
            pieces.append(piece)
    return pieces


def _warming_record(stats, warming: WarmingLevels, members) -> dict:
    """What a statistics manifest holds under ``warming_levels``: the
    record of the levels of ``members``, the tree's, by the table and the
    settings, and the members that join as the config names them."""
    return {
        **warming.record(members, model_cols=stats.model_dims),
        "join": stats.warming_levels.join,
    }


def _write_statistics(path: Path, pieces: list[pd.DataFrame]) -> None:
    statistics = pd.concat(pieces, ignore_index=True)
    tmp = leaf_format._temporary(path)
    pq.write_table(
        pa.Table.from_pandas(statistics, preserve_index=False).replace_schema_metadata(
            {}
        ),
        tmp,
    )
    leaf_format._replace(tmp, path)


def _weights_record(weights, members: list[str], scenarios: int) -> dict:
    """The table as `ModelWeights.record` gives it, as a Monte Carlo
    manifest records it, for the leaves mixed: each member's once in each
    of ``scenarios``. So it holds every row of the table, the rows no
    member took under 'unmatched_rows'."""
    return {
        **weights.record(member for _ in range(scenarios) for member in members),
        "rescaled": "to sum to one over the models mixed in each target and window",
    }


def _reduce(cfg: DeltaPipelineConfig, aggregated: Optional[DeltaResult]) -> DeltaResult:
    """The reduce stage of `run_delta`, over the leaves ``aggregated``
    wrote or, without it, the leaves the output folder holds."""
    out = Path(cfg.output.dir)
    run = _written_run(_leaves_manifest_path(cfg))
    declared = _declared(cfg)
    ours = under_roots(declared, cfg.roots)
    theirs = _as_declared(run.said, declared)
    table = run.said.get("roots") or {}
    for key in declared:
        # the same root and part below it, as on another machine, or the
        # same place under another root's name
        there = places(theirs[key], table)
        if theirs[key] != ours[key] and there != declared[key]:
            raise DeltaRefused(
                f"the leaves by {run.manifest_path} and the config differ in "
                f"{key!r}: the leaves were written under {there!r} and "
                f"the config declares {declared[key]!r}. Aggregate again "
                f"under another output.stem, or reduce with the config the "
                f"leaves were written under."
            )
    if cfg.stats.warming_levels is not None:
        return _reduce_levels(cfg, run, aggregated)
    level = cfg.stats.model_weight_level
    members = cfg.tree.expect[level]
    weights, by_member = _model_weights(cfg.stats, members)
    mixed_at = cfg.tree.levels.index(level)
    others = [name for name in cfg.tree.levels if name != level]
    pieces: list[pd.DataFrame] = []
    groups: list[dict] = []
    raised: list[dict] = []
    scenarios = list(itertools.product(*(cfg.tree.expect[name] for name in others)))
    for scenario in scenarios:
        normals = []
        for member in members:
            values = list(scenario)
            values.insert(mixed_at, member)
            normals.append(_normals(run, values))
            if not _one_denominator(normals[-1], normals[0]):
                raise DeltaRefused(
                    f"the models of {'/'.join(scenario)} do not share their "
                    f"denominators: {member} gives another denominator than "
                    f"{members[0]} in a target and window. A ratio's "
                    f"denominator is the scenario's and not a model's, and a "
                    f"mixture of shares of other denominators is no share of one."
                )
            if not _same_rows(normals[-1].rows, normals[0].rows):
                raise DeltaRefused(
                    f"the models of {'/'.join(scenario)} do not keep the same "
                    f"targets and windows with the same weight share: "
                    f"{member} keeps {len(normals[-1].rows)} rows and "
                    f"{members[0]} keeps {len(normals[0].rows)}, or other "
                    f"ones. A mixture is over the same models in every target "
                    f"and window."
                )
        raised += _raised_rows(
            normals[0].rows,
            dict(zip(others, scenario)),
            members,
            np.stack([n.raised for n in normals], axis=1),
        )
        pieces.append(
            _mixed(
                cfg.stats,
                normals[0].rows,
                dict(zip(others, scenario)),
                np.stack([n.mean for n in normals], axis=1),
                np.stack([n.variance for n in normals], axis=1),
                by_member,
            )
        )
        groups.append(
            {
                **dict(zip(others, scenario)),
                "n_models": len(members),
                "rows": len(normals[0].rows),
            }
        )
    stats_path = out / f"{cfg.output.stem}.parquet"
    _write_statistics(stats_path, pieces)
    manifest = {
        "kind": STATISTICS_KIND,
        "format": STATISTICS_FORMAT,
        "complete": True,
        "statistics": file_record(stats_path, out),
        # its file, and beside that the hash of what it says
        "leaves_manifest": {
            **file_record(run.manifest_path, out),
            "content_sha256": leaf_format.content_sha256(run.said),
        },
        "mixed": {"level": level, "members": list(members)},
        "groups": groups,
        "model_weights": _weights_record(weights, members, len(scenarios)),
        "include_mean": cfg.stats.include_mean,
        "quantiles": list(cfg.stats.quantiles),
        "variance": "g V g' of the gradient at the target",
        "negative_variance_tolerance": NEGATIVE_VARIANCE_TOLERANCE,
        "variances_raised_to_zero": _raised_record(raised, len(members)),
        **_accepted(cfg.weights),
        "package_versions": collect_package_versions(),
    }
    manifest = leaf_format.write_document(
        out / f"{cfg.output.stem}.manifest.json", manifest, cfg.roots
    )
    if aggregated is None:
        aggregated = DeltaResult(
            leaves_manifest_path=run.manifest_path,
            leaf_paths={
                "/".join(entry["leaf"]): run.folder / entry["file"]
                for entry in run.said["leaves"]
            },
            manifest=run.said,
        )
    return dataclasses.replace(
        aggregated, stats_path=stats_path, stats_manifest=manifest
    )


def _reduce_levels(
    cfg: DeltaPipelineConfig, run: _WrittenRun, aggregated: Optional[DeltaResult]
) -> DeltaResult:
    """The reduce of a run under ``[stats.warming_levels]``, over the
    leaves of ``run``. In each scenario of the levels that are not the
    member's, every member's leaf is a normal at each row, and each
    period's window mixes, at each level, the members there."""
    out = Path(cfg.output.dir)
    warming_cfg = cfg.stats.warming_levels
    member_cols = list(warming_cfg.member)
    members = _members(cfg.tree.expect, warming_cfg)
    names = ["/".join(member) for member in members]
    warming = _levels_of(warming_cfg, members)
    others = [name for name in cfg.tree.levels if name not in member_cols]
    pieces: list[pd.DataFrame] = []
    groups: list[dict] = []
    raised: list[dict] = []
    for scenario in itertools.product(*(cfg.tree.expect[name] for name in others)):
        normals = []
        for member, name in zip(members, names):
            values = _leaf_values(
                cfg.tree.levels, member_cols, member, others, scenario
            )
            normals.append(_normals(run, values))
            if not _one_denominator(normals[-1], normals[0]):
                raise DeltaRefused(
                    f"the members of {'/'.join(scenario)} do not share their "
                    f"denominators: {name} gives another denominator than "
                    f"{names[0]} in a target and window. A ratio's denominator "
                    f"is the scenario's and not a member's, and a mixture of "
                    f"shares of other denominators is no share of one."
                )
            if not _same_rows(normals[-1].rows, normals[0].rows):
                raise DeltaRefused(
                    f"the members of {'/'.join(scenario)} do not keep the same "
                    f"targets and windows with the same weight share: {name} "
                    f"keeps {len(normals[-1].rows)} rows and {names[0]} keeps "
                    f"{len(normals[0].rows)}, or other ones. A mixture is over "
                    f"the same members in every target and window."
                )
        rows = normals[0].rows
        raised += _raised_rows(
            rows,
            dict(zip(others, scenario)),
            names,
            np.stack([n.raised for n in normals], axis=1),
        )
        pieces += _at_levels(
            cfg.stats,
            rows,
            dict(zip(others, scenario)),
            members,
            np.stack([n.mean for n in normals], axis=1),
            np.stack([n.variance for n in normals], axis=1),
            warming,
        )
        groups.append(
            {
                **dict(zip(others, scenario)),
                "n_members": len(members),
                "rows": len(rows),
            }
        )
    stats_path = out / f"{cfg.output.stem}.parquet"
    _write_statistics(stats_path, pieces)
    manifest = {
        "kind": STATISTICS_KIND,
        "format": STATISTICS_FORMAT,
        "complete": True,
        "statistics": file_record(stats_path, out),
        "leaves_manifest": {
            **file_record(run.manifest_path, out),
            "content_sha256": leaf_format.content_sha256(run.said),
        },
        "mixed": {"levels": member_cols, "members": names},
        "groups": groups,
        "warming_levels": _warming_record(cfg.stats, warming, members),
        "include_mean": cfg.stats.include_mean,
        "quantiles": list(cfg.stats.quantiles),
        "variance": "g V g' of the gradient at the target",
        "negative_variance_tolerance": NEGATIVE_VARIANCE_TOLERANCE,
        "variances_raised_to_zero": _raised_record(raised, len(members)),
        **_accepted(cfg.weights),
        "package_versions": collect_package_versions(),
    }
    manifest = leaf_format.write_document(
        out / f"{cfg.output.stem}.manifest.json", manifest, cfg.roots
    )
    if aggregated is None:
        aggregated = DeltaResult(
            leaves_manifest_path=run.manifest_path,
            leaf_paths={
                "/".join(entry["leaf"]): run.folder / entry["file"]
                for entry in run.said["leaves"]
            },
            manifest=run.said,
        )
    return dataclasses.replace(
        aggregated, stats_path=stats_path, stats_manifest=manifest
    )


TOTAL_KIND = "delta total statistics"
# What two runs have to share for their leaves to be summed.
_SHARED = ("levels", "expect", "windows", "data", "weights", "denominator")


@dataclass
class TotalResult:
    """What a total wrote, the statistics' path and their manifest."""

    stats_path: Path
    stats_manifest: dict


def _shared(said: dict) -> dict:
    """What a run's leaves manifest says of the things two summed runs
    have to share. They are the levels and their values, the windows,
    the kind of value with its sources' version, and the weights table,
    by its hash and not by its folder, with the id fields its targets
    are grouped by, and a ratio's denominator, the join by its name,
    keys, fixed values, value column and hash."""
    weights = said["weights"]
    name = said["data"].get("denominator_col")
    joins = {join["name"]: join for join in said.get("joins", [])}
    return {
        "levels": said["levels"],
        "expect": said["expect"],
        "windows": said["windows"],
        "data": {key: said["data"][key] for key in ("kind", "version")},
        "weights": {
            "weight": weights["weight"],
            "normalization": weights["normalization"],
            "table": weights["sha256"]["table"],
            # only where a run groups its targets, so others compare as before
            **({"group_by": weights["group_by"]} if "group_by" in weights else {}),
        },
        "denominator": (
            None
            if name is None
            else {
                key: joins.get(name, {}).get(key)
                for key in ("name", "keys", "fixed", "value", "sha256")
            }
        ),
    }


def _total_runs(cfg: DeltaTotalConfig) -> list[_WrittenRun]:
    """The two runs of ``cfg``, read and set side by side. Raises
    `DeltaRefused` where one is not a whole run or the two differ."""
    one, other = (Path(run) for run in cfg.total.runs)
    if one.resolve() == other.resolve():
        raise DeltaRefused(
            f"total.runs names one run twice, {one}. A total is over two "
            f"runs. A run is wholly correlated with itself, which is not "
            f"the zero covariance the total declares."
        )
    runs = [_written_run(one), _written_run(other)]
    first, second = (_shared(run.said) for run in runs)
    for key in _SHARED:
        if first[key] != second[key]:
            why = (
                " Two runs are over the same targets where they have the same "
                "weights table."
                if key == "weights"
                else ""
            )
            raise DeltaRefused(
                f"the two runs differ in {key!r}: {one} has {first[key]!r} and "
                f"{other} has {second[key]!r}. A total sums, model by model, "
                f"leaves of the same scenario, windows and targets.{why}"
            )
    # under warming levels the total judges the member's levels itself
    level = cfg.stats.model_weight_level
    if cfg.stats.warming_levels is None and level not in first["levels"]:
        raise DeltaRefused(
            f"stats.model_weight_level {level!r} is not one of the runs' "
            f"levels ({first['levels']})."
        )
    return runs


def plan_total(cfg: DeltaTotalConfig) -> list[str]:
    """What a total would do, as lines, from the two leaves manifests and
    the model weights, or at warming levels the temperature table, with no
    leaf read and nothing written. A line that starts "REFUSED: " is a
    reason the total is refused for."""
    try:
        runs = _total_runs(cfg)
        said = runs[0].said
        if cfg.stats.warming_levels is None:
            level = cfg.stats.model_weight_level
            members = said["expect"][level]
            _model_weights(cfg.stats, members)
            what = [
                f"2 runs, {_scenarios(said, [level])} scenarios, {len(members)} "
                f"models of {level}, {len(said['windows'])} windows"
            ]
        else:
            warming = cfg.stats.warming_levels
            member_cols, members = _total_members(said, warming)
            levels = _levels_of(warming, members)
            what = [
                f"2 runs, {_scenarios(said, member_cols)} scenarios, "
                f"{len(members)} members of {'/'.join(member_cols)}, "
                f"{len(warming.periods)} periods at warming levels",
                *_level_counts(warming, members, levels),
            ]
    except DeltaRefused as refusal:
        return [f"REFUSED: {refusal}"]
    return [
        *what,
        *(f"run {run.manifest_path}" for run in runs),
        f"the covariance between the two runs' coefficients is declared "
        f"{cfg.total.cross_covariance} and not read: "
        f"{cfg.total.cross_covariance_source}",
    ]


def _scenarios(said: dict, mixed: list[str]) -> int:
    """How many scenarios a total sums over: the combinations of the values
    of the runs' levels but the ``mixed`` ones."""
    return math.prod(
        len(said["expect"][name]) for name in said["levels"] if name not in mixed
    )


def _total_members(
    said: dict, warming: WarmingLevelsConfig
) -> tuple[list[str], list[tuple[str, ...]]]:
    """The member's levels and the members of two runs a total takes at
    warming levels. Raises `DeltaRefused` where a member's level is not a
    level of the runs."""
    member_cols = list(warming.member)
    stray = [name for name in member_cols if name not in said["levels"]]
    if stray:
        raise DeltaRefused(
            f"stats.warming_levels.member {stray} are not levels of the runs "
            f"({said['levels']}). A leaf's member is read off its levels."
        )
    return member_cols, _members(said["expect"], warming)


def run_total(cfg: DeltaTotalConfig) -> TotalResult:
    """Sum the two runs of ``cfg`` and write the statistics of the sum
    with their manifest. For each model, target and window the central
    values add and the variances add, and the models are mixed as a
    run's are. Raises `DeltaRefused` where the output folder holds the
    statistics of a run of the stem, where a run is not a whole one,
    where the two differ, or where a leaf is not the file recorded."""
    out = Path(cfg.output.dir)
    manifest_path = out / f"{cfg.output.stem}.manifest.json"
    if manifest_path.exists():
        raise DeltaRefused(
            f"{out} already holds the statistics of a run under the stem "
            f"{cfg.output.stem!r}, by {manifest_path.name}. Give output.stem "
            f"or output.dir another value, or remove that run."
        )
    runs = _total_runs(cfg)
    said = runs[0].said
    levels = said["levels"]
    if cfg.stats.warming_levels is not None:
        return _total_levels(cfg, runs, out, manifest_path)
    level = cfg.stats.model_weight_level
    members = said["expect"][level]
    weights, by_member = _model_weights(cfg.stats, members)
    mixed_at = levels.index(level)
    others = [name for name in levels if name != level]
    pieces: list[pd.DataFrame] = []
    groups: list[dict] = []
    raised: list[dict] = []
    scenarios = list(itertools.product(*(said["expect"][name] for name in others)))
    for scenario in scenarios:
        rows: Optional[pd.DataFrame] = None
        means, variances = [], []
        raised_in: tuple[list, list] = ([], [])
        for member in members:
            values = list(scenario)
            values.insert(mixed_at, member)
            one, other = (_normals(run, values) for run in runs)
            if not _same_rows(one.rows, other.rows):
                raise DeltaRefused(
                    f"leaf {'/'.join(values)}: the two runs do not keep the "
                    f"same targets and windows with the same weight share. "
                    f"{runs[0].manifest_path} keeps {len(one.rows)} rows of it "
                    f"and {runs[1].manifest_path} keeps {len(other.rows)}, or "
                    f"other ones. A sum over the targets one run keeps is not "
                    f"the total of either."
                )
            if not _one_denominator(one, other):
                raise DeltaRefused(
                    f"leaf {'/'.join(values)}: the two runs' shares are not of "
                    f"one denominator, bit for bit, in every target and window. "
                    f"Two shares add only over one denominator."
                )
            if rows is None:
                rows = one.rows
            elif not _same_rows(one.rows, rows):
                raise DeltaRefused(
                    f"the models of {'/'.join(scenario)} do not keep the same "
                    f"targets and windows with the same weight share: "
                    f"{member} keeps {len(one.rows)} rows and {members[0]} "
                    f"keeps {len(rows)}, or other ones. A mixture is over the "
                    f"same models in every target and window."
                )
            raised_in[0].append(one.raised)
            raised_in[1].append(other.raised)
            # the cross term of the two is the covariance declared zero
            means.append(one.mean + other.mean)
            variances.append(one.variance + other.variance)
        pieces.append(
            _mixed(
                cfg.stats,
                rows,
                dict(zip(others, scenario)),
                np.stack(means, axis=1),
                np.stack(variances, axis=1),
                by_member,
            )
        )
        for run, of_run in zip(runs, raised_in):
            raised += _raised_rows(
                rows,
                dict(zip(others, scenario)),
                members,
                np.stack(of_run, axis=1),
                run=str(run.manifest_path),
            )
        groups.append(
            {**dict(zip(others, scenario)), "n_models": len(members), "rows": len(rows)}
        )
    stats_path = out / f"{cfg.output.stem}.parquet"
    out.mkdir(parents=True, exist_ok=True)
    _write_statistics(stats_path, pieces)
    manifest = {
        "kind": TOTAL_KIND,
        "format": STATISTICS_FORMAT,
        "complete": True,
        "statistics": file_record(stats_path, out),
        "runs": [
            {
                "leaves_manifest": str(run.manifest_path),
                "sha256": leaf_format.file_sha256(run.manifest_path),
                "content_sha256": leaf_format.content_sha256(run.said),
                # what each tree was read as. Where it was is the run's
                # leaves manifest's to say, under its own roots.
                "trees": {
                    name: {
                        key: value
                        for key, value in tree.items()
                        if key not in ("root", "csvv")
                    }
                    for name, tree in run.said["trees"].items()
                },
                "units": run.said["units"],
                "steps": run.said["steps"],
                "versions_stated": run.said["versions_stated"],
            }
            for run in runs
        ],
        "sum": "model by model, the central values add and the variances add",
        "cross_covariance": {
            "declared": cfg.total.cross_covariance,
            "source": cfg.total.cross_covariance_source,
            "read": False,
        },
        "mixed": {"level": level, "members": list(members)},
        "groups": groups,
        "model_weights": _weights_record(weights, members, len(scenarios)),
        "include_mean": cfg.stats.include_mean,
        "quantiles": list(cfg.stats.quantiles),
        "variance": "g V g' of the gradient at the target",
        "negative_variance_tolerance": NEGATIVE_VARIANCE_TOLERANCE,
        "variances_raised_to_zero": _raised_in_both(
            _raised_record(raised, len(members))
        ),
        "package_versions": collect_package_versions(),
    }
    manifest = leaf_format.write_document(manifest_path, manifest, cfg.roots)
    return TotalResult(stats_path=stats_path, stats_manifest=manifest)


def _total_levels(
    cfg: DeltaTotalConfig, runs: list[_WrittenRun], out: Path, manifest_path: Path
) -> TotalResult:
    """The total of two runs under ``[stats.warming_levels]``: member by
    member the central values add and the variances add, and each
    period's window mixes, at each level, the members there, as a run's
    reduce does."""
    said = runs[0].said
    levels = said["levels"]
    warming_cfg = cfg.stats.warming_levels
    member_cols, members = _total_members(said, warming_cfg)
    names = ["/".join(member) for member in members]
    warming = _levels_of(warming_cfg, members)
    others = [name for name in levels if name not in member_cols]
    pieces: list[pd.DataFrame] = []
    groups: list[dict] = []
    raised: list[dict] = []
    for scenario in itertools.product(*(said["expect"][name] for name in others)):
        rows: Optional[pd.DataFrame] = None
        means, variances = [], []
        raised_in: tuple[list, list] = ([], [])
        for member, name in zip(members, names):
            values = _leaf_values(levels, member_cols, member, others, scenario)
            one, other = (_normals(run, values) for run in runs)
            if not _same_rows(one.rows, other.rows):
                raise DeltaRefused(
                    f"leaf {'/'.join(values)}: the two runs do not keep the "
                    f"same targets and windows with the same weight share. "
                    f"{runs[0].manifest_path} keeps {len(one.rows)} rows of it "
                    f"and {runs[1].manifest_path} keeps {len(other.rows)}, or "
                    f"other ones. A sum over the targets one run keeps is not "
                    f"the total of either."
                )
            if not _one_denominator(one, other):
                raise DeltaRefused(
                    f"leaf {'/'.join(values)}: the two runs' shares are not of "
                    f"one denominator, bit for bit, in every target and window. "
                    f"Two shares add only over one denominator."
                )
            if rows is None:
                rows = one.rows
            elif not _same_rows(one.rows, rows):
                raise DeltaRefused(
                    f"the members of {'/'.join(scenario)} do not keep the same "
                    f"targets and windows with the same weight share: {name} "
                    f"keeps {len(one.rows)} rows and {names[0]} keeps "
                    f"{len(rows)}, or other ones. A mixture is over the same "
                    f"members in every target and window."
                )
            raised_in[0].append(one.raised)
            raised_in[1].append(other.raised)
            # the cross term of the two is the covariance declared zero
            means.append(one.mean + other.mean)
            variances.append(one.variance + other.variance)
        pieces += _at_levels(
            cfg.stats,
            rows,
            dict(zip(others, scenario)),
            members,
            np.stack(means, axis=1),
            np.stack(variances, axis=1),
            warming,
        )
        for run, of_run in zip(runs, raised_in):
            raised += _raised_rows(
                rows,
                dict(zip(others, scenario)),
                names,
                np.stack(of_run, axis=1),
                run=str(run.manifest_path),
            )
        groups.append(
            {
                **dict(zip(others, scenario)),
                "n_members": len(members),
                "rows": len(rows),
            }
        )
    stats_path = out / f"{cfg.output.stem}.parquet"
    out.mkdir(parents=True, exist_ok=True)
    _write_statistics(stats_path, pieces)
    manifest = {
        "kind": TOTAL_KIND,
        "format": STATISTICS_FORMAT,
        "complete": True,
        "statistics": file_record(stats_path, out),
        "runs": [
            {
                "leaves_manifest": str(run.manifest_path),
                "sha256": leaf_format.file_sha256(run.manifest_path),
                "content_sha256": leaf_format.content_sha256(run.said),
                "trees": {
                    name: {
                        key: value
                        for key, value in tree.items()
                        if key not in ("root", "csvv")
                    }
                    for name, tree in run.said["trees"].items()
                },
                "units": run.said["units"],
                "steps": run.said["steps"],
                "versions_stated": run.said["versions_stated"],
            }
            for run in runs
        ],
        "sum": "member by member, the central values add and the variances add",
        "cross_covariance": {
            "declared": cfg.total.cross_covariance,
            "source": cfg.total.cross_covariance_source,
            "read": False,
        },
        "mixed": {"levels": member_cols, "members": names},
        "groups": groups,
        "warming_levels": _warming_record(cfg.stats, warming, members),
        "include_mean": cfg.stats.include_mean,
        "quantiles": list(cfg.stats.quantiles),
        "variance": "g V g' of the gradient at the target",
        "negative_variance_tolerance": NEGATIVE_VARIANCE_TOLERANCE,
        "variances_raised_to_zero": _raised_in_both(
            _raised_record(raised, len(members))
        ),
        "package_versions": collect_package_versions(),
    }
    manifest = leaf_format.write_document(manifest_path, manifest, cfg.roots)
    return TotalResult(stats_path=stats_path, stats_manifest=manifest)


def _raised_in_both(record: dict) -> dict:
    """``record`` of a total, with the targets and windows that have no
    variance left in any model of either run."""
    seen: dict[str, int] = {}
    rows: dict[str, dict] = {}
    for row in record["in_every_model"]:
        at = {key: value for key, value in row.items() if key != "run"}
        key = json.dumps(at, sort_keys=True)
        seen[key] = seen.get(key, 0) + 1
        rows[key] = at
    return {
        **record,
        "in_every_model_of_both_runs": [rows[key] for key, n in seen.items() if n == 2],
    }


def main_total(args: argparse.Namespace) -> int:
    """`cilreg pipeline` on the config of a total over delta runs."""
    cfg = load_total_config(args.config)
    if args.dry_run:
        lines = plan_total(cfg)
        print("\n".join(lines))
        return 1 if any(line.startswith("REFUSED: ") for line in lines) else 0
    if args.stage == "aggregate":
        print(
            "refused: a total reads leaves two runs wrote and aggregates "
            "nothing. Run it without --stage, or with --stage reduce."
        )
        return 1
    try:
        result = run_total(cfg)
    except DeltaRefused as refusal:
        print(f"refused: {refusal}")
        return 1
    print(
        f"the models of {len(result.stats_manifest['groups'])} scenarios mixed "
        f"over the sum of 2 runs, statistics at {result.stats_path}"
    )
    _say_raised(result.stats_manifest)
    return 0


def main(args: argparse.Namespace) -> int:
    """`cilreg pipeline` on a delta config."""
    cfg = load_delta_config(args.config)
    if args.dry_run:
        plan = plan_delta(cfg)
        print(plan.summary())
        return 1 if plan.refusals else 0
    try:
        result = run_delta(cfg, stage=args.stage)
    except DeltaRefused as refusal:
        print(f"refused: {refusal}")
        return 1
    if args.stage != "reduce":
        print(
            f"{len(result.leaf_paths)} leaves aggregated, by the leaves "
            f"manifest {result.leaves_manifest_path}"
        )
    if result.stats_path is not None:
        print(
            f"the models of {len(result.stats_manifest['groups'])} scenarios "
            f"mixed, statistics at {result.stats_path}"
        )
        _say_raised(result.stats_manifest)
    return 0
