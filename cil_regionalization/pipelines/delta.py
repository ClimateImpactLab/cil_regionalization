"""Plans a run over delta-method leaves, the trees that hold parameter
uncertainty as gradients and not as draws.

A leaf is one combination of the tree's levels and has files in two
trees. The gradient tree holds, for each region and year, the derivative
of the impact with respect to each regression coefficient, with the
coefficients' covariance and the variance the two give. The central
tree holds the point estimate of the same run of the same model. Each
has a histclim sibling where the run takes a difference.

The config declares both trees, the weights, the joins and steps that
value a cell, the sources it leaves out, how a target with no people is
found, and the statistics of the mixture over the climate models. A dry
run reads what every file states of itself and says, before any leaf is
aggregated, what the run would refuse.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from cil_regionalization.apply import (
    _KIND_TO_DIRECTION,
    _check_version_agreement,
    _load_hashed,
    WeightsArtifact,
)
from cil_regionalization.config import _Strict
from cil_regionalization.joins import JoinConfig, check_up_front, load_table
from cil_regionalization.model_weights import read_model_weights
from cil_regionalization.pipelines.montecarlo import (
    RunConfig,
    WeightsRef,
    _read_toml,
    _resolved,
)
from cil_regionalization.schema import require_normalization
from cil_regionalization.steps import StepConfig
from cil_regionalization.workers import run_in_waves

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


class DeltaTreeConfig(_Strict):
    """The two trees of a delta run. ``levels`` and ``expect`` are
    declared once and read by both, so the two cannot be declared apart,
    and the leaves are every combination of the values. ``gradient`` is
    the delta-method tree and ``central`` the tree of point estimates."""

    levels: list[str] = Field(min_length=1)
    expect: dict[str, list[str]]
    gradient: TreeFiles
    central: TreeFiles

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
    sources. ``units_stated`` is what ``value_col`` states of its units,
    False where it states none, and a file that states anything else is
    refused. ``units`` is what the values are. It is recorded, and
    nothing is converted by it."""

    format: Literal["netcdf"]
    region_dim: str = Field(min_length=1)
    region_labels: str = Field(min_length=1)
    value_col: str = Field(min_length=1)
    kind: Literal["extensive", "intensive"]
    version: str = Field(min_length=1)
    units_stated: UnitsStated
    units: str = Field(min_length=1)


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
    there is. ``no_people_by`` is the measure that decides, "weights"
    for the weights table's own population or "join" for the join named
    in ``people``. The two measures can disagree, and the manifest holds
    both counts whichever decides."""

    people: str = Field(min_length=1)
    no_people: Literal["leave out"]
    no_people_by: Literal["weights", "join"]


class DeltaStatsConfig(_Strict):
    """The statistics of the mixture over the climate models.
    ``sample_dims`` is the one level whose members are mixed, and it is
    ``model_weight_level``. The weights of the members mixed in a target
    and window are rescaled to sum to one. ``windows`` are whole years,
    both ends included, and every leaf has to hold every year of each."""

    sample_dims: list[str] = Field(min_length=1)
    time_col: str = Field(min_length=1)
    windows: list[tuple[int, int]] = Field(min_length=1)
    include_mean: bool
    quantiles: list[float] = Field(min_length=1)
    model_weights: str = Field(min_length=1)
    model_weight_level: str = Field(min_length=1)
    model_weight_names: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _coherent(self) -> "DeltaStatsConfig":
        if self.sample_dims != [self.model_weight_level]:
            raise ValueError(
                f"stats.sample_dims {self.sample_dims} is not "
                f"[stats.model_weight_level] ({self.model_weight_level!r}). A "
                f"mixture is over the members the weights are of."
            )
        for lo, hi in self.windows:
            if lo > hi:
                raise ValueError(f"stats.windows: {[lo, hi]} starts after it ends")
        if len(set(self.windows)) != len(self.windows):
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
    """Where a delta run writes, and the name its files take."""

    dir: str = Field(min_length=1)
    stem: str = Field(min_length=1)


class DeltaPipelineConfig(_Strict):
    """The config of a delta run, read by `cilreg pipeline` when it has
    a ``[delta]`` table. One run takes one pair of trees and one weights
    table.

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
    weights: WeightsRef
    join: list[JoinConfig] = Field(default_factory=list)
    step: list[StepConfig] = Field(default_factory=list)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    targets: TargetsConfig
    stats: DeltaStatsConfig
    policies: DeltaPolicies = Field(default_factory=DeltaPolicies)
    output: DeltaOutputConfig
    run: RunConfig = Field(default_factory=RunConfig)

    @model_validator(mode="after")
    def _coherent(self) -> "DeltaPipelineConfig":
        if self.delta.gradient_col == self.data.value_col:
            raise ValueError(
                f"delta.gradient_col and data.value_col are both "
                f"{self.data.value_col!r}. A delta run tells a gradient file "
                f"from a file of point estimates by the name of the gradient, "
                f"so the point estimate cannot go under it."
            )
        level = self.stats.model_weight_level
        if level not in self.tree.levels:
            raise ValueError(
                f"stats.model_weight_level {level!r} is not one of tree.levels "
                f"({self.tree.levels})"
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
        return self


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

    def resolve(block, key: str) -> None:
        if isinstance(block, dict) and isinstance(block.get(key), str):
            block[key] = _resolved(block[key], p.parent)

    tree = data.get("tree") if isinstance(data.get("tree"), dict) else {}
    for block, key in (
        (data.get("weights"), "dir"),
        (tree.get("gradient"), "root"),
        (tree.get("central"), "root"),
        (data.get("output"), "dir"),
        (data.get("stats"), "model_weights"),
    ):
        resolve(block, key)
    for entry in data.get("join") or []:
        resolve(entry, "path")
    return DeltaPipelineConfig.model_validate(data)


@dataclass(frozen=True)
class DeltaLeaf:
    """One combination of the levels, with its files in the two trees.
    The histclim siblings are None where the run takes no difference."""

    values: tuple[str, ...]
    gradient: Path
    gradient_subtract: Optional[Path]
    central: Path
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
    key, and a plan with one is not run."""

    leaves: list[DeltaLeaf]
    years: list[int]
    notes: list[str] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)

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

        def at(files: TreeFiles, name: Optional[str]) -> Optional[Path]:
            return None if name is None else Path(files.root).joinpath(*values, name)

        leaves.append(
            DeltaLeaf(
                values=tuple(values),
                gradient=at(tree.gradient, tree.gradient.filename),
                gradient_subtract=at(tree.gradient, tree.gradient.subtract_filename),
                central=at(tree.central, tree.central.filename),
                central_subtract=at(tree.central, tree.central.subtract_filename),
            )
        )
    years = sorted({y for lo, hi in cfg.stats.windows for y in range(lo, hi + 1)})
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


def plan_delta(cfg: DeltaPipelineConfig) -> DeltaPlan:
    """The plan of ``cfg`` with what a run would be refused for, read from
    what every file states of itself and from the tables. No gradient is
    read and nothing is written."""
    plan = resolve_delta_plan(cfg)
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
    plan.notes.append(
        f"gradient tree {cfg.tree.gradient.root}, central tree {cfg.tree.central.root}"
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
    for source in cfg.sources.left_out:
        plan.notes.append(f"source {source.id} is left out: {source.why}")
    artifact = _plan_weights(cfg, plan)
    if artifact is not None:
        _plan_joins(cfg, plan, kept, artifact)
    _plan_model_weights(cfg, plan)
    return plan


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
    except (ValueError, OSError) as error:
        plan.refusals.append(f"the weights at {cfg.weights.dir}: {error}")
        return None
    ids = list(artifact.schema.id_fields)
    plan.notes.append(
        f"weights {cfg.weights.dir}: {artifact.normalization}, "
        f"{len(artifact.frame[ids].drop_duplicates())} targets, source key {keys[0]}"
    )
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
    computing = {step.by for step in cfg.step} | {cfg.targets.people}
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


def _plan_model_weights(cfg: DeltaPipelineConfig, plan: DeltaPlan) -> None:
    """Add to ``plan`` the weights of the models, or why they are
    refused."""
    members = cfg.tree.expect[cfg.stats.model_weight_level]
    try:
        weights = read_model_weights(
            cfg.stats.model_weights, table_names=cfg.stats.model_weight_names
        )
        weights.check(members)
    except (ValueError, OSError) as error:
        plan.refusals.append(f"the model weights at {cfg.stats.model_weights}: {error}")
        return
    plan.notes.append(
        f"model weights {cfg.stats.model_weights}: {len(members)} members of "
        f"{cfg.stats.model_weight_level}, rescaled to sum to one in each target "
        f"and window"
    )


def main(args: argparse.Namespace) -> int:
    """`cilreg pipeline` on a delta config."""
    cfg = load_delta_config(args.config)
    if not args.dry_run:
        print(
            "refused: a delta run is planned and not yet run by this version. "
            "Pass --dry-run to read what the run would be refused for."
        )
        return 1
    plan = plan_delta(cfg)
    print(plan.summary())
    return 1 if plan.refusals else 0
