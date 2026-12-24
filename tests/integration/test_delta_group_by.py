"""A delta run whose targets are its weights table's grouped by leading
id fields, as countries are an ADM1 table's grouped by GID_0. A source's
weight in a group is the sum of its weights in the group's targets, so
the run aggregates each source straight into the group. That is the
montecarlo regroup in another order: a group's extensive value is the
sum of its targets', and a group's ratio is its regions' numerators
summed over their denominators summed, year by year, which no sum of the
targets' window means gives.

The trees are the plan tests', over u1 and u2. The table here has three
targets in two countries: T1 and T2 in C, T3 in D. u1 lies in T1, and u2
a quarter in T1, half in T2 and a quarter in T3."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from cil_regionalization.backends.local import LocalBackend
from cil_regionalization.config import Config
from cil_regionalization.io import write_result
from cil_regionalization.pipelines import delta
from cil_regionalization.pipelines.montecarlo import main as pipeline_main
from cil_regionalization.regions import RegionSet
from cil_regionalization.schema import raw_column, weight_column
from cil_regionalization.weights import from_config_list
from tests.integration import test_montecarlo_pipeline as pipeline_tests
from tests.integration.test_delta_leaf import WINDOWS, differences, factor
from tests.integration.test_delta_plan import LEAF, UNITS, YEARS, _toml, build
from tests.integration.test_delta_ratio import gdp_table, write_gdp

netCDF4 = pytest.importorskip("netCDF4")

# a source's share of each country, near these by area on the sphere
GROUPED = {("C", "u1"): 1.0, ("C", "u2"): 0.75, ("D", "u2"): 0.25}


def table(folder: Path, normalization: str = "per_source") -> Path:
    """The weights from u1 and u2 to T1 and T2 in C and T3 in D, as a
    weights run writes them, with the id fields country and target_id."""
    targets = gpd.GeoDataFrame(
        {
            "country": ["C", "C", "D"],
            "target_id": ["T1", "T2", "T3"],
            "geometry": [box(0, 0, 4, 4), box(4, 0, 6, 4), box(6, 0, 8, 4)],
        },
        crs="EPSG:4326",
    )
    units = gpd.GeoDataFrame(
        {"unit_id": ["u1", "u2"], "geometry": [box(1, 1, 2, 2), box(3, 1, 7, 2)]},
        crs="EPSG:4326",
    )
    folder.mkdir(parents=True, exist_ok=True)
    tp, sp = folder / "targets.parquet", folder / "units.parquet"
    targets.to_parquet(tp)
    units.to_parquet(sp)
    out = folder / "weights_out"
    cfg = Config.model_validate(
        {
            "project": {"name": "two_countries"},
            "regions": {
                "path": str(tp),
                "id_fields": ["country", "target_id"],
                "version": "targets-v1",
                "on_invalid_geometry": "repair",
            },
            "source": {
                "path": str(sp),
                "id_fields": ["unit_id"],
                "version": pipeline_tests.SOURCE_VERSION,
                "on_invalid_geometry": "repair",
            },
            "weights": [{"name": "area"}],
            "backend": {"kind": "local", "coverage": "exact_fraction"},
            "output": {"dir": str(out)},
            "normalization": normalization,
        }
    )
    result = LocalBackend().compute(
        RegionSet.from_config(cfg.regions), None, from_config_list(cfg.weights), cfg
    )
    write_result(result, str(out), "parquet")
    return out


def country_shares(weights: Path) -> dict:
    """Each source's share of each country, from the table's own weights
    of its targets, with numpy alone."""
    artifact, _ = delta._load_hashed(delta.WeightsArtifact, weights, "weights")
    frame = artifact.frame
    shares: dict = {}
    for c, u, w in zip(
        frame["country"], frame["unit_id"], frame[weight_column("area")]
    ):
        shares[c, u] = shares.get((c, u), 0.0) + float(w)
    return shares


def extensive(root: Path, group_by=None, stem: str = "delta") -> dict:
    """The plan tests' config over the table here."""
    root.mkdir(parents=True, exist_ok=True)
    raw = build(root)
    raw["weights"] = {"dir": str(table(root / "table")), "weight": "area"}
    if group_by is not None:
        raw["weights"]["group_by"] = group_by
    raw["output"] = {"dir": str(root / "out"), "stem": stem}
    return raw


def ratio(root: Path, group_by=None, stem: str = "delta") -> dict:
    """The same, a ratio over the ratio tests' GDP table."""
    raw = extensive(root, group_by, stem)
    raw["data"]["kind"] = "ratio"
    raw["data"]["denominator_col"] = "gdp"
    raw["join"].append(
        {
            "name": "gdp",
            "path": str(write_gdp(root)),
            "format": "parquet",
            "value": "gdp",
            "keys": {"region": "unit_id", "year": "year", "ssp": "ssp"},
            "at": "source",
        }
    )
    return raw


def config(raw: dict) -> delta.DeltaPipelineConfig:
    return delta.DeltaPipelineConfig.model_validate(raw)


def leaf(result: delta.DeltaResult, ids: list[str], name: str = LEAF):
    """A leaf's value, gradient and denominator by (ids..., window)."""
    written = delta.read_delta_leaf(result.leaf_paths[name])
    frame = written.frame
    keys = list(zip(*(frame[i] for i in ids), frame["window"]))
    denominators = (
        frame["denominator"] if "denominator" in frame else [None] * len(frame)
    )
    return (
        dict(zip(keys, frame["value"])),
        dict(zip(keys, written.gradient)),
        dict(zip(keys, denominators)),
    )


def test_a_source_s_weight_in_a_group_is_its_weights_in_the_group_s_targets(tmp_path):
    artifact, _ = delta._load_hashed(
        delta.WeightsArtifact, table(tmp_path / "table"), "weights"
    )
    assert list(artifact.schema.id_fields) == ["country", "target_id"]
    grouped = delta._grouped(artifact, ["country"])
    assert list(grouped.schema.id_fields) == ["country"]
    frame = grouped.frame
    got = {
        (c, u): w
        for c, u, w in zip(
            frame["country"], frame["unit_id"], frame[weight_column("area")]
        )
    }
    want = country_shares(tmp_path / "table" / "weights_out")
    assert got.keys() == want.keys() == GROUPED.keys()
    for key, share in want.items():
        assert got[key] == pytest.approx(share, rel=1e-14)
        assert share == pytest.approx(GROUPED[key], abs=1e-4)
    raw = artifact.frame.groupby(["country", "unit_id"])[raw_column("area")].sum()
    for c, u, value in zip(
        frame["country"], frame["unit_id"], frame[raw_column("area")]
    ):
        assert value == pytest.approx(raw[c, u], rel=1e-12)
    assert set(frame["area_method"]) == {"native"}
    assert list(frame.columns) == list(grouped.schema.columns)
    assert dict(frame.dtypes) == {c: artifact.frame[c].dtype for c in frame.columns}
    assert delta._grouped(artifact, None) is artifact


def test_a_group_keeps_a_missing_raw_weight_missing_and_names_mixed_methods(tmp_path):
    """C's u2 was weighted by area in T1 and by a fallback in T2, and D's
    only row has no raw weight: the group names both methods, and D's raw
    weight stays missing and is not taken for zero."""
    artifact, _ = delta._load_hashed(
        delta.WeightsArtifact, table(tmp_path / "table"), "weights"
    )
    frame = artifact.frame.copy()

    def at(target):
        return (frame["target_id"] == target) & (frame["unit_id"] == "u2")

    frame.loc[at("T2"), "area_method"] = "fallback"
    frame.loc[at("T3"), raw_column("area")] = np.nan
    planted = dataclasses.replace(artifact, frame=frame)
    grouped = delta._grouped(planted, ["country"]).frame.set_index(
        ["country", "unit_id"]
    )
    assert grouped.loc[("C", "u2"), "area_method"] == "fallback+native"
    assert grouped.loc[("C", "u1"), "area_method"] == "native"
    assert np.isnan(grouped.loc[("D", "u2"), raw_column("area")])
    assert grouped.loc[("C", "u2"), raw_column("area")] == pytest.approx(
        frame.loc[at("T1") | at("T2"), raw_column("area")].sum(), rel=1e-14
    )
    assert grouped["area_method"].dtype == frame["area_method"].dtype


def test_a_group_names_each_method_its_targets_were_weighted_by_once():
    methods = pd.Series(["native", "fallback", "native", None], dtype="string")
    assert delta._group_methods(methods) == "fallback+native"
    assert delta._group_methods(pd.Series([None], dtype="string")) == ""


def test_an_extensive_group_is_the_sum_of_its_targets(tmp_path):
    """Values and gradients of C are those of T1 and T2 added, and D's are
    T3's, window by window, and the statistics are by country."""
    targets = delta.run_delta(config(extensive(tmp_path / "a")), stage="aggregate")
    groups = delta.run_delta(
        config(extensive(tmp_path / "b", ["country"])), stage="all"
    )
    t_value, t_gradient, _ = leaf(targets, ["country", "target_id"])
    g_value, g_gradient, _ = leaf(groups, ["country"])
    assert sorted(g_value) == sorted((c, w) for c in "CD" for w in WINDOWS)
    for window in WINDOWS:
        parts = {"C": ["T1", "T2"], "D": ["T3"]}
        for country, held in parts.items():
            value = sum(t_value[country, t, window] for t in held)
            gradient = sum(t_gradient[country, t, window] for t in held)
            assert g_value[country, window] == pytest.approx(value, rel=1e-12)
            np.testing.assert_allclose(
                g_gradient[country, window], gradient, rtol=1e-12
            )
    stats = pd.read_parquet(groups.stats_path)
    assert "country" in stats.columns and "target_id" not in stats.columns
    assert set(stats["country"]) == {"C", "D"}


def by_hand(root: Path, leaf_name: str = LEAF):
    """Each country's share, gradient and denominator by window with numpy
    alone, from the regions: each year's numerators and denominators
    summed over the country under its summed shares, the ratio taken that
    year, and the window's mean taken of the years' ratios."""
    central, gradient = differences(root, leaf_name)
    scale = factor(root)
    central, gradient = central * scale, gradient * scale[None]
    gdp = gdp_table(root)
    shares = country_shares(root / "table" / "weights_out")
    values, gradients, denominators = {}, {}, {}
    for label, years in WINDOWS.items():
        rows = [YEARS.index(y) for y in years]
        for country in "CD":
            held = [(UNITS.index(u), s) for (c, u), s in shares.items() if c == country]
            num = np.array([sum(s * central[r, u] for u, s in held) for r in rows])
            den = np.array([sum(s * gdp[r, u] for u, s in held) for r in rows])
            grad = np.array([sum(s * gradient[:, r, u] for u, s in held) for r in rows])
            values[country, label] = float(np.mean(num / den))
            gradients[country, label] = (grad / den[:, None]).mean(axis=0)
            denominators[country, label] = float(den.mean())
    return values, gradients, denominators


def test_a_ratio_group_is_its_regions_ratio_of_sums_year_by_year(tmp_path):
    """C's share is its regions' summed numerators over their summed
    denominators each year, then the window's mean, as the montecarlo
    regroup sums a ratio's two sides year by year. Summing T1's and T2's
    window shares over their window denominators gives another number,
    which is why a group of a ratio is not formed from leaves."""
    root = tmp_path / "groups"
    groups = delta.run_delta(config(ratio(root, ["country"])), stage="aggregate")
    values, gradients, denominators = leaf(groups, ["country"])
    want_v, want_g, want_d = by_hand(root)
    assert values.keys() == want_v.keys()
    for key, value in values.items():
        assert value == pytest.approx(want_v[key], rel=1e-12)
        np.testing.assert_allclose(gradients[key], want_g[key], rtol=1e-12)
        assert denominators[key] == pytest.approx(want_d[key], rel=1e-12)
    targets = delta.run_delta(config(ratio(tmp_path / "targets")), stage="aggregate")
    t_value, _, t_den = leaf(targets, ["country", "target_id"])
    differs = 0
    for window in WINDOWS:
        num = sum(t_value["C", t, window] * t_den["C", t, window] for t in ("T1", "T2"))
        den = sum(t_den["C", t, window] for t in ("T1", "T2"))
        if abs(num / den - values["C", window]) > 1e-9 * abs(values["C", window]):
            differs += 1
    assert differs, "a window of more than one year makes the two differ"


def refused(raw: dict) -> str:
    plan = delta.plan_delta(config(raw))
    assert plan.refusals
    return "\n".join(plan.refusals)


@pytest.mark.parametrize(
    "group_by, said",
    [
        (["target_id"], "has to be a leading run of the table's id fields"),
        (["country", "target_id"], "and fewer of them"),
    ],
)
def test_a_group_by_that_is_not_a_leading_run_of_fewer_fields_is_refused(
    tmp_path, group_by, said
):
    assert said in refused(extensive(tmp_path, group_by))


def test_a_per_destination_table_is_not_grouped(tmp_path):
    raw = build(tmp_path)
    raw["data"]["kind"] = "intensive"
    raw["weights"] = {
        "dir": str(table(tmp_path / "table", "per_destination")),
        "weight": "area",
        "group_by": ["country"],
    }
    assert "groups a per_source table" in refused(raw)


@pytest.mark.parametrize("group_by", [[], ["country", "country"], [""]])
def test_group_by_names_fields_each_once(tmp_path, group_by):
    with pytest.raises(ValueError):
        config(extensive(tmp_path, group_by))


def manifest(result: delta.DeltaResult) -> dict:
    return json.loads(result.leaves_manifest_path.read_text())


def test_the_leaves_manifest_says_group_by_only_where_declared(tmp_path):
    groups = delta.run_delta(
        config(extensive(tmp_path / "b", ["country"])), stage="aggregate"
    )
    targets = delta.run_delta(config(extensive(tmp_path / "a")), stage="aggregate")
    assert manifest(groups)["weights"]["group_by"] == ["country"]
    assert "group_by" not in manifest(targets)["weights"]


def test_a_reduce_is_refused_where_the_config_groups_otherwise(tmp_path):
    raw = extensive(tmp_path, ["country"])
    delta.run_delta(config(raw), stage="aggregate")
    del raw["weights"]["group_by"]
    with pytest.raises(delta.DeltaRefused):
        delta.run_delta(config(raw), stage="reduce")


def total_of(one: dict, other: dict, out: Path) -> dict:
    """The config of the total of the runs ``one`` and ``other``, whose
    leaves are written."""
    return {
        "roots": one["roots"],
        "total": {
            "runs": [
                str(
                    Path(raw["output"]["dir"])
                    / "leaves"
                    / f"{raw['output']['stem']}.leaves.manifest.json"
                )
                for raw in (one, other)
            ],
            "cross_covariance": "zero",
            "cross_covariance_source": "the tests",
        },
        "stats": {
            k: copy.deepcopy(one["stats"][k])
            for k in (
                "include_mean",
                "quantiles",
                "model_weights",
                "model_weight_level",
                "model_weight_names",
            )
        },
        "output": {"dir": str(out), "stem": "total"},
    }


def test_a_total_of_runs_grouped_apart_is_refused(tmp_path):
    one = extensive(tmp_path / "one", ["country"], "one")
    other = extensive(tmp_path / "other", None, "other")
    for raw in (one, other):
        delta.run_delta(config(raw), stage="aggregate")
    total = delta.DeltaTotalConfig.model_validate(
        total_of(one, other, tmp_path / "total")
    )
    with pytest.raises(delta.DeltaRefused, match="weights"):
        delta.run_total(total)


def test_the_dry_run_of_a_total_of_two_grouped_runs_exits_0(tmp_path, capsys):
    """A total of two runs grouped alike, as energy's ADM0 tables are, is
    planned, and then run, as an ungrouped one is."""
    one = extensive(tmp_path / "one", ["country"], "one")
    other = extensive(tmp_path / "other", ["country"], "other")
    for raw in (one, other):
        delta.run_delta(config(raw), stage="aggregate")
    path = _toml(total_of(one, other, tmp_path / "total"), tmp_path / "total.toml")
    assert pipeline_main([str(path), "--dry-run"]) == 0
    assert "2 runs" in capsys.readouterr().out
    assert not (tmp_path / "total").exists()
    assert pipeline_main([str(path)]) == 0
    assert "country" in pd.read_parquet(tmp_path / "total" / "total.parquet").columns
