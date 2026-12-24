"""The statistics of a run's targets grouped into coarser ones, year by
year, as a country is taken from its states.

    cilreg pipeline regroup.toml [--dry-run] [--verify-leaves]

A regroup config names a run's leaves manifest and the id fields of a
group in ``[regroup]``, and the statistics, output and reduce as a
pipeline config does. The reduce stage reads the run's leaves block by
block. It groups each leaf's targets year by year, before the window
means, and takes the statistics of the groups. Nothing is read from the
tree, and the regroup writes no leaves of its own.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from cil_regionalization import leaves as leaf_format
from cil_regionalization.apply import NO_WEIGHT, ZERO_DENOMINATOR
from cil_regionalization.config import _Strict
from cil_regionalization.manifest import (
    STATISTICS_MANIFEST_VERSION,
    collect_package_versions,
    file_record,
)
from cil_regionalization.model_weights import read_model_weights
from cil_regionalization.roots import check_paths, check_roots, declare_config_root
from cil_regionalization.pipelines.combine import (
    _LEAVES_KEYS,
    _footer,
    _ordered,
    check_stats,
)
from cil_regionalization.pipelines.montecarlo import (
    _PLAIN_MEDIAN_MEANING,
    MonteCarloPipelineConfig,
    PipelineOutputConfig,
    PipelineResult,
    RunConfig,
    StatsConfig,
    WeightsRef,
    _check_methods_supported,
    _LeafPlanning,
    _level_windows,
    check_exclude,
    check_expect,
    declared_leaves,
    declared_units,
    fewer_leaves_said,
    levels_of_members,
    member_of,
    refuse_leaves_not_aggregated,
    refuse_level_columns,
    warming_record,
    windows_at_levels,
    with_warming_level,
    _planned_lines,
    _PlanRefused,
    load_pipeline_config,
    resolve_plan,
    _load_artifact,
    _load_leaves_document,
    _log_memory,
    _model_dims,
    _read_toml,
    _refuse_short_window,
    _resolved,
    _statistics_identity,
    _target_coverage,
    _verify_leaves,
    _windows,
    _write_parquet,
    leaf_file_rows,
)
from cil_regionalization.reduce import (
    LeafRequest,
    ReduceConfig,
    ReduceRequest,
    RegroupSpec,
    get_backend,
)
from cil_regionalization.regroup import BASIS_COLUMN, WEIGHTS_COLUMN, target_basis
from cil_regionalization.schema import raw_column
from cil_regionalization.stats import _warn_if_unweighted_models, _window_label

# why a regroup leaves a group out of a leaf, beside the run's own reasons
MEMBER_LEFT_OUT = "member left out"


class RegroupTable(_Strict):
    """``leaves_manifest`` names the run by the leaves manifest its
    aggregation wrote, never by a statistics file. ``by`` names the id
    fields of a group. They are a leading run of the leaves' own id
    fields, and fewer of them. So the targets of a group are next to
    each other, as the states of a country are.

    ``expect`` and ``exclude`` take fewer leaves than the run aggregated,
    as ``[tree]`` does for a reduce, by the same rule: the leaves are
    every combination of the values ``expect`` gives each level of the
    run's tree, less the cells of ``exclude``, where ``"*"`` stands for
    every value of its level. Each of them has to be a leaf the run
    aggregated. Left out, a regroup takes every leaf. With ``expect``
    the statistics hold ``n_members`` whatever the config asks, the
    leaves taken are part of what the regroup's ``digest`` is a hash of,
    and a model weight is asked only of the models among them.

    ``units`` declares what the regroup's table is in, as a run's
    ``data.units`` does. The statistics manifest holds it under
    ``declared_units``, or, where none is declared, the units the leaves
    were aggregated under. A regroup that declares other units than its
    leaves is refused, and one whose leaves and config declare none
    writes what it wrote."""

    leaves_manifest: str = Field(min_length=1)
    by: list[str] = Field(min_length=1)
    expect: Optional[dict[str, list[str]]] = None
    exclude: list[list[str]] = Field(default_factory=list)
    units: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _exclude_takes_cells_out_of_expect(self) -> "RegroupTable":
        if self.exclude and self.expect is None:
            raise ValueError(
                "regroup.exclude takes cells out of the leaves regroup.expect "
                "declares, and regroup.expect is not set. A regroup with "
                "neither takes every leaf the run aggregated."
            )
        return self


class RegroupPipelineConfig(_Strict):
    """The config of a regroup of a run's targets. ``[stats]`` decides
    the statistics of the groups, whatever the run's own were.

    A ratio run's group is the sum of its targets' numerators over the
    sum of their denominators, and an extensive run's the sum of their
    values. Both are taken year by year, before the window means. An
    intensive run is refused, and `regroup` takes its groups from its
    window means. A group has no value in a year where one of its targets
    has no row or lacks a side of its ratio. A target the run leaves out
    for no weight counts as zero. A leaf that leaves out one of a group's
    targets for another reason leaves the group out as "member left
    out", a group's targets being its members. A group whose denominator
    sums to zero in every row of a
    leaf is left out of it as "zero denominator".

    With ``[weights]``, the weights the run was aggregated with, a
    group's share is the basis behind its value over its whole basis. A
    target counted as zero still has its basis in that whole, as a run
    aggregated to the groups counts it. A group none of whose targets
    has any basis is measured by their weights, as `apply_weights`
    measures a target fed by the area fallback alone. Without ``[weights]``, the share
    is the smallest of its targets', which can only be lower. Other weights, by their hash, or another weight name are
    refused.

    With ``[stats.warming_levels]`` the statistics are over the members
    at a level in a period, as a reduce's are and by its code. A leaf's
    groups are taken year by year, then their mean over a period, and
    the leaves are pooled by the level their member has in it. The
    members are those of the leaves the regroup takes. A group with a
    value for some years of a period and not for all of them is refused.

    A regroup writes its statistics and their
    manifest and nothing else, and the manifest records the run by the
    hash of its leaves manifest."""

    regroup: RegroupTable
    weights: Optional[WeightsRef] = None
    stats: StatsConfig
    output: PipelineOutputConfig
    reduce: ReduceConfig = Field(default_factory=ReduceConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    # where this machine keeps what the run reads, each a name and an
    # absolute path, and in no identity
    roots: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _paths_under_roots(self) -> "RegroupPipelineConfig":
        check_roots(self.roots)
        check_paths(self.roots, self.read_paths())
        return self

    def read_paths(self) -> dict[str, Optional[str]]:
        """Every path the run reads, by the setting that names it. Each
        rooted one has to lie under a declared root."""
        return {
            "regroup.leaves_manifest": self.regroup.leaves_manifest,
            **({"weights.dir": self.weights.dir} if self.weights is not None else {}),
            "stats.model_weights": self.stats.model_weights,
            **(
                {"stats.warming_levels.gmst": self.stats.warming_levels.gmst}
                if self.stats.warming_levels is not None
                else {}
            ),
        }

    @model_validator(mode="after")
    def _writes_statistics_only(self) -> "RegroupPipelineConfig":
        if self.output.write_leaves or self.output.write_reduced:
            raise ValueError(
                "a regroup writes its statistics and nothing else, so "
                "output.write_leaves and output.write_reduced stay false"
            )
        if self.output.leaves_stem is not None:
            raise ValueError(
                "output.leaves_stem names leaves to reduce, and a regroup "
                "names its run's leaves in [regroup]"
            )
        return self


def load_regroup_config(path: str | Path) -> RegroupPipelineConfig:
    """The validated config of a regroup TOML. ``leaves_manifest``,
    ``weights.dir``, ``output.dir``, ``stats.model_weights`` and
    ``stats.warming_levels.gmst`` given as relative paths resolve
    against the config file's directory."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"regroup config not found: {p}")
    data = _read_toml(p)
    relative: list[str] = []
    for *sections, key in (
        ("output", "dir"),
        ("stats", "model_weights"),
        ("stats", "warming_levels", "gmst"),
        ("weights", "dir"),
        ("regroup", "leaves_manifest"),
    ):
        block = data
        for section in sections:
            block = block.get(section) if isinstance(block, dict) else None
        if isinstance(block, dict) and isinstance(block.get(key), str):
            block[key] = _resolved(
                block[key], p.parent, None if sections == ["output"] else relative
            )
    declare_config_root(data, p.parent, relative)
    return RegroupPipelineConfig.model_validate(data)


@dataclass(frozen=True)
class RegroupPlan:
    """What a regroup would do, as the lines a dry run prints."""

    lines: tuple[str, ...]

    def summary(self) -> str:
        return "\n".join(self.lines)


def _read_leaves(path: Path) -> tuple[dict, str]:
    if not path.exists():
        raise ValueError(f"[regroup] leaves_manifest {path} is not there")
    document = json.loads(path.read_text())
    absent = [key for key in _LEAVES_KEYS if key not in document]
    if absent:
        raise ValueError(
            f"{path} is not a leaves manifest, since it has no {absent}. Only "
            f"the leaves of a run, written with output.write_leaves = true, "
            f"can be regrouped, never its statistics."
        )
    document, sha256 = _load_leaves_document(path)
    if "target_coverage" not in document:
        raise ValueError(
            f"{path} was written before each leaf recorded its targets left "
            f"out. Aggregate the run again."
        )
    return document, sha256


def _leads(ids, k: int) -> np.ndarray:
    """For each target, the ordinal of the first target that shares its
    first ``k`` ids."""
    first: dict = {}
    return np.array(
        [first.setdefault(row[:k], i) for i, row in enumerate(ids)], dtype=np.int64
    )


def _basis(
    cfg: RegroupPipelineConfig, document: dict, targets, lead: np.ndarray
) -> tuple:
    """Each target's basis by ordinal, from the weights the run was
    aggregated with. A group none of whose targets has any basis takes
    their weights instead, the column 'weights' of `target_basis`, as
    `apply_weights` measures a target fed by the area fallback alone, so
    its share is that of a run aggregated to the groups. The hash of the
    weights and the leads of the groups measured so come with it. Raises
    if ``[weights]`` names others."""
    aggregation = document["aggregation"]
    if cfg.weights.weight != aggregation["weight"]:
        raise ValueError(
            f"[weights] weight {cfg.weights.weight!r} is not the run's, "
            f"{aggregation['weight']!r}"
        )
    artifact, sha256 = _load_artifact(cfg.weights.dir, cfg.weights.stem)
    if sha256 != aggregation["artifact"]["sha256"]:
        raise ValueError(
            f"the weights artifact {cfg.weights.stem!r} in {cfg.weights.dir} "
            f"is not the one the run was aggregated with, by its hash"
        )
    frame = target_basis(artifact, cfg.weights.weight)
    ids_of = list(zip(*(frame[f].tolist() for f in targets.id_fields)))
    of = dict(zip(ids_of, frame[BASIS_COLUMN].tolist()))
    absent = [ids for ids in targets.ids if ids not in of]
    if absent:
        raise ValueError(
            f"the weights artifact gives no basis for {len(absent)} of the "
            f"run's targets (first: {absent[0]})"
        )
    raw = np.array([float(of[ids]) for ids in targets.ids], dtype=np.float64)
    without = np.bincount(lead, weights=raw, minlength=len(lead))[lead] == 0.0
    if not without.any():
        return tuple(raw.tolist()), sha256, set()
    weight = dict(zip(ids_of, frame[WEIGHTS_COLUMN].tolist()))
    by_weight = np.array([float(weight[ids]) for ids in targets.ids], dtype=np.float64)
    measured = set(lead[without].tolist())
    return tuple(np.where(without, by_weight, raw).tolist()), sha256, measured


def _plan(cfg: RegroupPipelineConfig) -> dict:
    """The run, the request and what the records need, from the leaves
    manifest the config names and the target table beside it."""
    path = Path(cfg.regroup.leaves_manifest)
    document, sha256 = _read_leaves(path)
    targets = leaf_format.TargetTable.read(path.parent / document["targets"]["file"])
    return _plan_of(cfg, path, document, sha256, targets)


def _plan_of(
    cfg: RegroupPipelineConfig,
    path: Path,
    document: dict,
    sha256: Optional[str],
    targets: leaf_format.TargetTable,
) -> dict:
    """The run, the request and what the records need, from ``document``,
    the leaves manifest at ``path`` or the one a dry run builds before it
    is written, whose ``sha256`` is then None, and its ``targets``."""
    kind = document["aggregation"]["kind"]
    if kind not in ("ratio", "extensive"):
        raise ValueError(
            f"the run is {kind}. A regroup sums a ratio's two sides or a "
            f"total year by year, and `regroup` takes an intensive run's "
            f"groups from its window means, written with "
            f"output.write_reduced = true."
        )
    id_fields = list(document["targets"]["id_fields"])
    by = list(cfg.regroup.by)
    if len(by) >= len(id_fields) or by != id_fields[: len(by)]:
        raise ValueError(
            f"[regroup] by {by} has to be a leading run of the leaves' id "
            f"fields {id_fields}, and fewer of them, so the targets of a "
            f"group are next to each other"
        )
    check_stats(cfg.stats, document)
    levels = document["aggregation"]["levels"]
    aggregated = document["leaves"]
    entries = aggregated
    if cfg.regroup.expect is not None:
        check_expect(levels, cfg.regroup.expect, "regroup", "the levels of the leaves")
        check_exclude(levels, cfg.regroup.expect, cfg.regroup.exclude, "regroup")
        declared = declared_leaves(levels, cfg.regroup.expect, cfg.regroup.exclude)
        refuse_leaves_not_aggregated(
            declared,
            {tuple(entry["leaf"]) for entry in aggregated},
            path,
            "A regroup can take",
        )
        taken = set(declared)
        # in the order the run aggregated them, as a regroup of every
        # leaf takes them
        entries = [entry for entry in aggregated if tuple(entry["leaf"]) in taken]
    reasons = fewer_leaves_said(len(entries), len(aggregated))
    lead = _leads(targets.ids, len(by))
    position = {ids: i for i, ids in enumerate(targets.ids)}

    def ordinals(keys) -> np.ndarray:
        return np.array(
            [position[k] for k in map(tuple, keys) if k in position], dtype=np.int64
        )

    def group_ids(leads) -> list[list]:
        return [list(targets.ids[i][: len(by)]) for i in sorted(leads)]

    common = document["target_coverage"]["left_out"]
    weightless = ordinals(common.get(NO_WEIGHT, []))
    counted = np.ones(len(lead), dtype=bool)
    counted[weightless] = False
    expected = np.bincount(lead[counted], minlength=len(lead))
    groups = np.unique(lead)
    no_weight = {int(g) for g in groups if expected[g] == 0}

    def gone(left: dict) -> set[int]:
        """The groups a leaf leaves out for a target left out of it for
        another reason than no weight. A target whose denominator sums
        to zero is in the leaf, and counts."""
        out: set[int] = set()
        for reason, keys in left.items():
            if reason not in (NO_WEIGHT, ZERO_DENOMINATOR):
                out |= set(lead[ordinals(keys)].tolist())
        return out - no_weight

    every_gone = gone(common)
    model_weights = None
    weight_level = None
    if cfg.stats.model_weights is not None:
        weight_level = levels.index(cfg.stats.model_weight_level)
        model_weights = read_model_weights(
            cfg.stats.model_weights, table_names=cfg.stats.model_weight_names
        )
        model_weights.check_whole(
            list(dict.fromkeys(e["leaf"][weight_level] for e in entries))
        )
    time_col = cfg.stats.time_col
    # With warming levels a leaf has the periods in which its member is
    # at a level, and the members are those of the leaves taken.
    warming, bin_members = None, None
    if cfg.stats.warming_levels is not None:
        refuse_level_columns([c["name"] for c in document["schema"]])
        bin_members = [
            member_of(levels, cfg.stats.warming_levels, entry["leaf"])
            for entry in entries
        ]
        warming = levels_of_members(cfg.stats.warming_levels, bin_members)
    common = tuple((_window_label(lo, hi), lo, hi) for lo, hi in _windows(cfg))
    leaves, own_gone = [], []
    for at, entry in enumerate(entries):
        values = tuple(entry["leaf"])
        profile = document["profiles"][entry["profile"]].get(time_col)
        if profile is None:
            raise ValueError(
                f"the leaves manifest has no profile of {time_col!r}, so the "
                f"windows cannot be checked or the blocks sized"
            )
        windows = (
            common
            if warming is None
            else tuple(windows_at_levels(warming, bin_members[at]))
        )
        for _, lo, hi in windows:
            if not any(lo <= value <= hi for value in profile["values"]):
                raise ValueError(
                    f"window ({lo}, {hi}) selects no rows in leaf {'/'.join(values)}"
                )
            if cfg.stats.time_reduction != "per_year":
                _refuse_short_window(
                    f"leaf {'/'.join(values)}", profile["values"], lo, hi
                )
        own = gone(entry["target_coverage"]["left_out"]) - every_gone
        own_gone.append(own)
        leaves.append(
            LeafRequest(
                file=entry["file"],
                levels=values,
                windows=windows,
                rows=leaf_file_rows(entry),
                profile=profile,
                model_weight=(
                    model_weights.weight_of(values[weight_level])
                    if model_weights is not None
                    else None
                ),
                drop=tuple(sorted(own | every_gone)),
                bin_member=bin_members[at] if warming is not None else None,
            )
        )

    basis, weights_sha256, measured = (
        _basis(cfg, document, targets, lead)
        if cfg.weights is not None
        else (None, None, None)
    )
    if warming is not None:
        labels = list(_level_windows(cfg))
    elif cfg.stats.time_reduction == "per_year":
        labels = [label for label, _, _ in common]
    else:
        labels = list(dict.fromkeys(label for label, _, _ in common))
    request = ReduceRequest(
        leaves_root=str(path.parent),
        leaves=tuple(leaves),
        footer=_footer(document),
        targets_file=document["targets"]["file"],
        rows_per_group=_rows_per_group(document, entries),
        schema=tuple(document["schema"]),
        id_fields=tuple(by),
        level_names=tuple(levels),
        time_col=time_col,
        value_col=document["aggregation"]["value_col"],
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
        regroup=RegroupSpec(
            kind=kind,
            id_fields=tuple(id_fields),
            lead=tuple(lead.tolist()),
            counted=tuple(counted.tolist()),
            basis=basis,
        ),
    )
    zero_counted = sorted(
        targets.ids[i] for i in weightless.tolist() if int(lead[i]) not in no_weight
    )
    return {
        "path": path,
        "document": document,
        "sha256": sha256,
        "kind": kind,
        "by": by,
        "request": request,
        "levels": levels,
        "entries": entries,
        "members": [tuple(e["leaf"]) for e in entries],
        "n_groups": len(groups),
        "n_targets": len(targets),
        "group_ids": group_ids,
        "no_weight": no_weight,
        "every_gone": every_gone,
        "own_gone": own_gone,
        "zero_counted": zero_counted,
        "weights_sha256": weights_sha256,
        "measured_by_weights": (group_ids(measured) if measured is not None else None),
        "model_weights": model_weights,
        "weight_level": weight_level,
        "warming": warming,
        "bin_members": bin_members,
    }


def _rows_per_group(document: dict, entries: list[dict]) -> tuple:
    """The rows of each row group over the leaves ``entries``. The
    manifest has them summed over every leaf the run aggregated, so
    fewer leaves take their share of that, by their rows."""
    every = sum(leaf_file_rows(entry) for entry in document["leaves"])
    if len(entries) == len(document["leaves"]) or not every:
        return tuple(document["rows_per_group"])
    scale = sum(leaf_file_rows(entry) for entry in entries) / every
    return tuple(n * scale for n in document["rows_per_group"])


def _coverage(planned: dict, zero: list) -> tuple[dict, list[dict]]:
    """What every leaf leaves out of the groups and what each leaf
    leaves out beyond it, by reason, as `_target_coverage` takes them.
    ``zero`` holds a (leaf, lead) pair for each group whose denominator
    sums to zero in every row of a leaf."""
    group_ids = planned["group_ids"]
    reasons = [NO_WEIGHT, MEMBER_LEFT_OUT] + (
        [ZERO_DENOMINATOR] if planned["kind"] == "ratio" else []
    )
    zero_of = [set() for _ in planned["own_gone"]]
    for leaf, lead in zero:
        zero_of[leaf].add(lead)
    common = {
        "basis": planned["document"]["target_coverage"]["basis"],
        "left_out": {
            NO_WEIGHT: group_ids(planned["no_weight"]),
            MEMBER_LEFT_OUT: group_ids(planned["every_gone"]),
            **({ZERO_DENOMINATOR: []} if ZERO_DENOMINATOR in reasons else {}),
        },
        # the groups this regroup measured by their weights, none
        # without a basis
        "measured_by_weights": planned["measured_by_weights"] or [],
    }
    members = [
        {
            "left_out": {
                NO_WEIGHT: [],
                MEMBER_LEFT_OUT: group_ids(own),
                **(
                    {ZERO_DENOMINATOR: group_ids(zero_of[i])}
                    if ZERO_DENOMINATOR in reasons
                    else {}
                ),
            }
        }
        for i, own in enumerate(planned["own_gone"])
    ]
    return common, members


def _record(cfg: RegroupPipelineConfig, planned: dict) -> dict:
    """The manifest's record of the regroup. Its ``digest`` is a hash of
    the id fields of a group, the hash of what the run's leaves manifest
    says and the hash of the weights the shares took their basis from,
    and of the leaves taken where ``regroup.expect`` declares them, in
    the order they are pooled. A regroup that declares none takes every
    leaf, and its digest holds no word of them. The hash of that
    manifest's file is recorded and is not in it."""
    document = planned["document"]
    said = leaf_format.content_sha256(document)
    identity = {
        "by": planned["by"],
        "leaves_manifest_content_sha256": said,
        "weights_sha256": planned["weights_sha256"],
    }
    narrowed = {}
    if cfg.regroup.expect is not None:
        identity["leaves"] = [list(member) for member in planned["members"]]
        narrowed = {
            "expect": cfg.regroup.expect,
            "exclude": cfg.regroup.exclude,
            "n_leaves_aggregated": len(document["leaves"]),
        }
    return {
        **narrowed,
        "by": planned["by"],
        "leaves_manifest": str(planned["path"]),
        "leaves_manifest_sha256": planned["sha256"],
        "leaves_manifest_content_sha256": said,
        "aggregation_digest": document["aggregation_digest"],
        "aggregation": document["aggregation"],
        "kind": planned["kind"],
        "value_col": document["aggregation"]["value_col"],
        "stem": document["stem"],
        "n_leaves": len(planned["entries"]),
        "n_targets": planned["n_targets"],
        "n_groups": planned["n_groups"],
        "share": (
            "the basis behind a group's value over its whole basis"
            if planned["weights_sha256"] is not None
            else "the smallest share of a group's targets"
        ),
        "weights_sha256": planned["weights_sha256"],
        "targets_counted_as_zero": {
            "count": len(planned["zero_counted"]),
            "ids": [list(k) for k in planned["zero_counted"]],
        },
        "digest": leaf_format.canonical_digest(identity),
    }


def _said(cfg: RegroupPipelineConfig, planned: dict, backend) -> list[str]:
    """What a regroup says of itself before it reduces, its blocks as
    the backend plans them."""
    document = planned["document"]
    taken, aggregated = len(planned["entries"]), len(document["leaves"])
    of_leaves = (
        f"{taken} leaves"
        if cfg.regroup.expect is None
        else f"{taken} of the {aggregated} leaves it aggregated"
    )
    lines = [
        f"regroup: {planned['kind']} run of {of_leaves}, "
        f"{planned['n_targets']} targets into {planned['n_groups']} groups by "
        f"{planned['by']}"
    ]
    measured = planned["measured_by_weights"]
    if measured:
        one = len(measured) == 1
        lines.append(
            f"regroup: {len(measured)} "
            f"{'group has' if one else 'groups have'} no "
            f"{raw_column(cfg.weights.weight)} basis and "
            f"{'is' if one else 'are'} measured by {'its' if one else 'their'} "
            f"weights (first: {', '.join(str(ids) for ids in measured[:3])})"
        )
    return lines + backend.describe(planned["request"])["text"]


def _planned_from(
    cfg: RegroupPipelineConfig,
    leaves_from: MonteCarloPipelineConfig,
    backend,
    read_every_leaf: bool,
) -> list[str]:
    """What a regroup of the leaves ``leaves_from`` writes would say of
    itself, planned by this module's own code from a leaves manifest the
    dry run builds of them before they are written. Raises where the
    leaves are not the ones ``cfg`` names, and where its reduce refuses
    a plan the dry run made as the reduce would."""
    path = Path(cfg.regroup.leaves_manifest)
    plan = resolve_plan(leaves_from, "aggregate")
    if plan.leaves_manifest_path is None:
        raise ValueError(
            "the pipeline config writes no leaves, so there are none to "
            "regroup. It writes them with output.write_leaves = true and "
            "[weights]."
        )
    if plan.leaves_manifest_path.resolve() != path.resolve():
        raise ValueError(
            f"[regroup] leaves_manifest is {path}, and the pipeline config "
            f"writes its leaves manifest at {plan.leaves_manifest_path}. The "
            f"dry run plans the regroup of the leaves that config writes."
        )
    if plan.missing or plan.refusals:
        raise ValueError(
            f"the pipeline config's run is refused before any leaf is read, "
            f"with {len(plan.missing)} of its {len(plan.leaves)} declared "
            f"leaves missing on disk, so the regroup is not planned"
        )
    planning = _LeafPlanning(leaves_from, plan, "aggregate", False, stats=cfg.stats)

    def plan_with(document: dict, targets) -> list[str]:
        return _said(cfg, _plan_of(cfg, path, document, None, targets), backend)

    try:
        return _planned_lines(planning, plan_with, read_every_leaf)
    except _PlanRefused as refused:
        for line in refused.lines:
            print(line, flush=True)
        raise ValueError(
            f"regroup: refused before the leaves it names are written, "
            f"since its reduce refuses the blocks: {refused}"
        ) from None


def run_regroup(
    cfg: RegroupPipelineConfig,
    *,
    dry_run: bool = False,
    verify_leaves: bool = False,
    leaves_from: Optional[MonteCarloPipelineConfig] = None,
    read_every_leaf: bool = False,
) -> RegroupPlan | PipelineResult:
    """The statistics of the groups of the run ``cfg`` names, or under
    ``dry_run`` what would be regrouped and how the blocks are sized.
    Nothing is written if a check fails. A dry run given ``leaves_from``,
    the pipeline config whose aggregate writes the leaves ``cfg`` names,
    plans the regroup from a leaf of it before they are written, and
    ``read_every_leaf`` reads every leaf's structure for it as well."""
    if (leaves_from is not None or read_every_leaf) and not dry_run:
        raise ValueError(
            "leaves_from and read_every_leaf go with dry_run. A regroup run "
            "reads the leaves its config names, and nothing else."
        )
    if read_every_leaf and leaves_from is None:
        raise ValueError(
            "read_every_leaf reads the leaves leaves_from would write, so it "
            "goes with leaves_from"
        )
    backend = get_backend(cfg.reduce)
    _check_methods_supported(cfg, backend)
    if leaves_from is not None:
        return RegroupPlan(
            tuple(_planned_from(cfg, leaves_from, backend, read_every_leaf))
        )
    planned = _plan(cfg)
    request, document = planned["request"], planned["document"]
    units_declared = declared_units(cfg.regroup.units, document)
    lines = _said(cfg, planned, backend)
    if dry_run:
        return RegroupPlan(tuple(lines))

    leaves_dir = planned["path"].parent
    for entry in planned["entries"]:
        file = leaves_dir / entry["file"]
        if not file.exists() or file.stat().st_size != entry["size"]:
            raise ValueError(
                f"leaf file {file} is not the one its leaves manifest lists"
            )
    if verify_leaves:
        _verify_leaves(leaves_dir, list(planned["entries"]), cfg.run.n_workers)
    for line in lines:
        print(line, flush=True)
    warming = planned["warming"]
    if warming is None:
        # the members at a warming level count equally by design
        _warn_if_unweighted_models(
            cfg.stats.model_dims,
            planned["model_weights"] is not None,
            "stats.model_weights",
        )
    _log_memory("regroup start")
    stats, report = backend.run(request)
    zero = report.pop("zero_denominator", [])
    partial = report.pop("partial_windows", None)
    stats = stats[request.columns]
    if warming is not None:
        stats = with_warming_level(stats, cfg)
    for id_field, column in zip(request.id_fields, document["schema"][1:]):
        recorded = column["pandas"]
        if recorded.startswith(("int", "uint")):
            wanted = recorded
        elif recorded == "string":
            wanted = "string"
        else:
            wanted = pd.Series(["a"]).dtype
        stats[id_field] = stats[id_field].astype(wanted)
    common, members = _coverage(planned, zero)
    targets = _target_coverage(stats, list(request.id_fields), common, members)
    stats = _ordered(stats, cfg, planned)

    out = Path(cfg.output.dir)
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / f"{cfg.output.stem}.parquet"
    manifest_path = out / f"{cfg.output.stem}.manifest.json"
    _write_parquet(stats, stats_path)
    model_weights = planned["model_weights"]
    record = _record(cfg, planned)
    made = _statistics_identity(
        {"regroup_digest": record["digest"]}, cfg.stats, model_weights, warming
    )
    manifest = {
        "manifest_version": STATISTICS_MANIFEST_VERSION,
        "stage": "regroup",
        "statistics": file_record(stats_path, out),
        "regroup": record,
        **units_declared,
        "statistics_identity": made,
        "statistics_digest": leaf_format.canonical_digest(made),
        "leaves_verified": verify_leaves,
        "reduce": report,
        **({"partial_windows": partial} if partial is not None else {}),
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
        # a regroup with no warming levels has no word of them
        **(
            {
                "warming_levels": warming_record(
                    cfg.stats, warming, planned["bin_members"]
                )
            }
            if warming is not None
            else {}
        ),
        "model_weights": cfg.stats.model_weights,
        "model_weight_level": cfg.stats.model_weight_level,
        "model_weight_names": cfg.stats.model_weight_names,
        "model_dims": cfg.stats.model_dims,
        "model_weights_record": (
            model_weights.record(m[planned["weight_level"]] for m in planned["members"])
            if model_weights is not None
            else None
        ),
        "package_versions": collect_package_versions(),
    }
    leaf_format.write_document(manifest_path, manifest, cfg.roots)
    return PipelineResult(
        stats=stats,
        leaf_reports=[{"leaf": list(m)} for m in planned["members"]],
        paths={"statistics": str(stats_path), "manifest": str(manifest_path)},
    )


def is_regroup_config(path: str | Path) -> bool:
    """Whether the TOML at ``path`` is a regroup config, by its
    ``[regroup]`` table."""
    return "regroup" in _read_toml(Path(path))


def main(args: argparse.Namespace) -> int:
    """`cilreg pipeline` on a regroup config."""
    if args.stage == "aggregate":
        raise SystemExit(
            "a regroup aggregates nothing. It reduces the leaves of the run "
            "it names, so its stage is 'reduce' or 'all'."
        )
    cfg = load_regroup_config(args.config)
    if args.dry_run:
        leaves_from = (
            load_pipeline_config(args.leaves_from)
            if getattr(args, "leaves_from", None) is not None
            else None
        )
        plan = run_regroup(
            cfg,
            dry_run=True,
            leaves_from=leaves_from,
            read_every_leaf=getattr(args, "read_every_leaf", False),
        )
        print(plan.summary())
        return 0
    if getattr(args, "leaves_from", None) is not None or getattr(
        args, "read_every_leaf", False
    ):
        raise SystemExit(
            "--leaves-from and --read-every-leaf go with --dry-run. A regroup "
            "run reads the leaves its config names, and nothing else."
        )
    result = run_regroup(cfg, verify_leaves=args.verify_leaves)
    print(
        f"regroup: {len(result.leaf_reports)} leaves regrouped; statistics "
        f"rows={len(result.stats)}"
    )
    for kind_, path in result.paths.items():
        print(f"  wrote {kind_}: {path}")
    return 0
