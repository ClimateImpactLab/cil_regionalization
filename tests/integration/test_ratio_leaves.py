"""A ratio's leaf keeps each target's numerator and denominator beside the
ratio, and its rows whose denominator sums to zero, so a coarser ratio can
be summed from them. The statistics of a ratio run do not change."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from cil_regionalization.pipelines.combine import (
    CombinePipelineConfig,
    run_combine,
)
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _build_tree,
    _pipeline_cfg,
    _weights_artifact,
)
from tests import ROOTS

YEARS = [2050, 2051, 2080, 2081]


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _raw(tmp_path: Path, weights: Path, u1_gdp=(2.0,) * 4) -> dict:
    """A ratio over GDP, which is zero in u2, so T2, all of whose basis
    is u2, has a denominator that sums to zero in every row. ``u1_gdp``
    is u1's in each year."""
    tree = tmp_path / "tree"
    _build_tree(tree, _LEVELS)
    pd.DataFrame(
        {
            "region": [u for u in ("u1", "u2") for _ in YEARS],
            "year": YEARS * 2,
            "usd": list(u1_gdp) + [0.0] * 4,
        }
    ).to_parquet(tmp_path / "gdp.parquet", index=False)
    raw = _pipeline_cfg(weights, tree, tmp_path / "out", levels=_LEVELS).model_dump()
    raw["data"].update(kind="ratio", denominator_col="gdp")
    raw["join"] = [
        {
            "name": "gdp",
            "path": str(tmp_path / "gdp.parquet"),
            "format": "parquet",
            "value": "usd",
            "keys": {"region": "unit_id", "year": "year"},
            "at": "source",
        }
    ]
    raw["output"]["write_leaves"] = True
    raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
    return raw


def test_a_ratio_leaf_keeps_its_sums_and_its_zero_denominators(tmp_path, weights_dir):
    """It went red with the leaf holding the ratio alone, and no row of
    T2."""
    raw = _raw(tmp_path, weights_dir)
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
    leaf = pq.read_table(
        tmp_path / "out" / "leaves" / "k0" / "z0" / "damages.aggregated.parquet"
    ).to_pandas()
    assert list(leaf.columns)[-3:] == ["weight_share", "numerator", "denominator"]
    t2 = leaf[leaf["target_id"] == "T2"]
    assert len(t2) == len(YEARS)
    assert (t2["denominator"] == 0.0).all() and t2["value"].isna().all()
    t1 = leaf[leaf["target_id"] == "T1"]
    assert (t1["value"] == t1["numerator"] / t1["denominator"]).all()


def test_rows_out_counts_the_rows_that_came_out_whatever_the_kind(
    tmp_path, weights_dir
):
    """And a ratio's rows whose denominator sums to zero are counted on
    their own, 0 for any other kind. It went red with no count of them
    and rows_out counting them."""
    raw = _raw(tmp_path, weights_dir)
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
    entries = json.loads(
        (tmp_path / "out" / "leaves" / "statistics.leaves.manifest.json").read_text()
    )["leaves"]
    assert {(e["rows_out"], e["rows_zero_denominator"]) for e in entries} == {
        (len(YEARS), len(YEARS))
    }
    raw["data"].update(kind="extensive", denominator_col=None)
    raw["join"] = []
    raw["output"].update(dir=str(tmp_path / "extensive"))
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
    entries = json.loads(
        (
            tmp_path / "extensive" / "leaves" / "statistics.leaves.manifest.json"
        ).read_text()
    )["leaves"]
    assert {(e["rows_out"], e["rows_zero_denominator"]) for e in entries} == {
        (2 * len(YEARS), 0)
    }


def test_the_statistics_are_those_of_the_ratio_alone(tmp_path, weights_dir):
    """The reduce takes the rows whose denominator sums to zero out, so it
    gives what the route of one stage gives, and T2 stays left out."""
    raw = _raw(tmp_path, weights_dir)
    one = run_pipeline(MonteCarloPipelineConfig.model_validate(raw)).stats
    again = {
        **raw,
        "output": {**raw["output"], "stem": "again", "leaves_stem": "statistics"},
    }
    two = run_pipeline(
        MonteCarloPipelineConfig.model_validate(again), stage="reduce"
    ).stats
    pd.testing.assert_frame_equal(one, two, check_exact=True)
    assert set(one["target_id"]) == {"T1"}
    assert not np.isnan(one["value"]).any()


def test_a_dimension_with_no_ratio_anywhere_is_left_out_as_before(
    tmp_path, weights_dir
):
    """Sector b has a denominator of zero in every row, so it has no
    ratio anywhere. The reduce leaves it out as the route of one stage
    does, down to the categories of the sector column. It went red with
    the rows whose denominator sums to zero kept."""
    tree = tmp_path / "tree"
    for i, combo in enumerate(itertools.product(*_LEVELS.values())):
        leaf_dir = tree.joinpath(*combo)
        leaf_dir.mkdir(parents=True)
        pd.DataFrame(
            [
                {
                    "unit_id": unit,
                    "year": year,
                    "sector": sector,
                    "value": 10.0 * i + year - 2050 + (unit == "u1"),
                    "gdp": 2.0 if sector == "a" else 0.0,
                }
                for unit, year, sector in itertools.product(
                    ["u1", "u2"], YEARS, ["a", "b"]
                )
            ]
        ).to_parquet(leaf_dir / "damages.parquet", index=False)
    raw = _pipeline_cfg(weights_dir, tree, tmp_path / "out", levels=_LEVELS)
    raw = raw.model_dump()
    raw["data"].update(kind="ratio", denominator_col="gdp")
    raw["output"]["write_leaves"] = True
    raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
    one = run_pipeline(MonteCarloPipelineConfig.model_validate(raw)).stats
    again = {
        **raw,
        "output": {**raw["output"], "stem": "again", "leaves_stem": "statistics"},
    }
    two = run_pipeline(
        MonteCarloPipelineConfig.model_validate(again), stage="reduce"
    ).stats
    assert set(one["sector"]) == {"a"}
    pd.testing.assert_frame_equal(one, two, check_exact=True)


def test_a_difference_of_two_ratio_runs_reads_their_ratios(tmp_path, weights_dir):
    """Its mean is the difference of the runs' means, to rounding. It
    went red with the denominator read as a dimension of the combined
    leaves, which split each window by the year's GDP."""
    runs = {}
    for name, gdp in (("a", (2.0, 4.0, 8.0, 16.0)), ("b", (3.0,) * 4)):
        (tmp_path / name).mkdir()
        raw = _raw(tmp_path / name, weights_dir, u1_gdp=gdp)
        runs[name] = (
            run_pipeline(MonteCarloPipelineConfig.model_validate(raw)).stats,
            tmp_path / name / "out" / "leaves" / "statistics.leaves.manifest.json",
        )
    raw = _raw(tmp_path / "a", weights_dir)
    combined = run_combine(
        CombinePipelineConfig.model_validate(
            {
                "roots": ROOTS,
                "combine": {
                    "op": "difference",
                    "input": [
                        {"name": name, "leaves_manifest": str(path)}
                        for name, (_, path) in runs.items()
                    ],
                },
                "stats": raw["stats"],
                "output": {"dir": str(tmp_path / "combined")},
                "reduce": {"pandas": {"memory_gb": 1.0}},
            }
        )
    ).stats
    keys = ["target_id", "window", "statistic"]
    means = [
        frame[frame["statistic"] == "mean"].set_index(keys)["value"]
        for frame in (combined, runs["a"][0], runs["b"][0])
    ]
    assert len(means[0]) == len(means[1]) == 2
    np.testing.assert_allclose(means[0], means[1] - means[2], rtol=1e-12)
