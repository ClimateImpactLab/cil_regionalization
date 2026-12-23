"""A delta run of a ratio, the valued impact over a denominator joined at
the source, as a share of GDP is. Year by year each target's ratio is
its regions' numerators summed over their denominators summed, and its
gradient the summed gradient over the same denominator. A window's
share and gradient are the means of those over its years, and a window
with a year that has no ratio, a denominator that sums to zero, is left
out for that target. The weights are applied once a window, over its
years stacked.

The trees are the plan tests', with a GDP table that moves from year to
year, so a mean of ratios is not a ratio of means."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cil_regionalization import apply as apply_module
from cil_regionalization.pipelines import delta
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests import ROOTS
from tests.integration import test_montecarlo_pipeline as pipeline_tests
from tests.integration.test_delta_leaf import (
    SHARES,
    TARGETS,
    WINDOWS,
    differences,
    factor,
    no_weight_in,
)
from tests.integration.test_delta_plan import (
    FILENAME,
    LEAF,
    LEVELS,
    SUBTRACT,
    UNITS,
    YEARS,
    build,
    planned,
)

netCDF4 = pytest.importorskip("netCDF4")


def gdp_of(unit: str, year: int) -> float:
    return 1000.0 * (1 + int(unit[1])) + 37.0 * (year - 2018) ** 2


def write_gdp(root: Path, gdp=gdp_of, keys=("region", "year", "ssp")) -> Path:
    rows = [
        {"region": u, "year": y, "ssp": "SSP3", "gdp": gdp(u, y)}
        for u in UNITS
        for y in YEARS
    ]
    path = root / "gdp.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def ratio_run(root: Path) -> dict:
    """The plan tests' config as a ratio over the GDP table."""
    root.mkdir(parents=True, exist_ok=True)
    raw = build(root)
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


def gdp_table(root: Path) -> np.ndarray:
    frame = pd.read_parquet(root / "gdp.parquet").pivot(
        index="year", columns="region", values="gdp"
    )
    return frame.loc[YEARS, UNITS].to_numpy()


def by_hand(root: Path, leaf: str = LEAF):
    """Each target's share, gradient and denominator by window, with numpy
    alone: each cell valued, each year's ratio and gradient over the
    year's summed denominator, then their means over the window."""
    central, gradient = differences(root, leaf)
    scale = factor(root)
    central, gradient = central * scale, gradient * scale[None]
    gdp = gdp_table(root)
    values, gradients, denominators = {}, {}, {}
    for label, years in WINDOWS.items():
        rows = [YEARS.index(y) for y in years]
        for target in TARGETS:
            held = [(UNITS.index(u), s) for (t, u), s in SHARES.items() if t == target]
            num = np.array([sum(s * central[r, u] for u, s in held) for r in rows])
            den = np.array([sum(s * gdp[r, u] for u, s in held) for r in rows])
            grad = np.array([sum(s * gradient[:, r, u] for u, s in held) for r in rows])
            values[target, label] = float(np.mean(num / den))
            gradients[target, label] = (grad / den[:, None]).mean(axis=0)
            denominators[target, label] = float(den.mean())
    return values, gradients, denominators


def written(path: Path):
    table = delta.read_delta_leaf(path)
    keys = list(zip(table.frame["target_id"], table.frame["window"]))
    return (
        dict(zip(keys, table.frame["value"])),
        dict(zip(keys, table.gradient)),
        dict(zip(keys, table.frame["denominator"])),
        dict(zip(keys, table.frame["weight_share"])),
    )


class TestALeafOfARatio:
    def test_a_share_is_the_window_mean_of_each_year_s_ratio(self, tmp_path):
        raw = ratio_run(tmp_path)
        result = delta.run_delta(config(raw), stage="aggregate")
        for leaf, path in result.leaf_paths.items():
            values, gradients, denominators, shares = written(path)
            ours, our_gradients, our_denominators = by_hand(tmp_path, leaf)
            assert sorted(values) == sorted(ours)
            for key in ours:
                assert values[key] == pytest.approx(ours[key], rel=1e-12)
                assert gradients[key] == pytest.approx(our_gradients[key], rel=1e-12)
                assert denominators[key] == pytest.approx(
                    our_denominators[key], rel=1e-14
                )
                assert shares[key] == 1.0
        # T2 is half of u2 over half of u2, and the ratio of the window's
        # means is another number than the mean of its ratios
        central, _ = differences(tmp_path)
        scale, gdp = factor(tmp_path), gdp_table(tmp_path)
        rows = [YEARS.index(y) for y in WINDOWS["2020-2022"]]
        u2 = UNITS.index("u2")
        of_means = (central * scale)[rows, u2].mean() / gdp[rows, u2].mean()
        values, _, _, _ = written(result.leaf_paths[LEAF])
        assert abs(values["T2", "2020-2022"] - of_means) > 1e-6 * abs(of_means)

    def test_its_row_holds_no_numerator(self, tmp_path):
        result = delta.run_delta(config(ratio_run(tmp_path)), stage="aggregate")
        table = delta.read_delta_leaf(result.leaf_paths[LEAF])
        assert list(table.frame.columns) == [
            "target_id",
            "window",
            "value",
            "weight_share",
            "denominator",
        ]

    def test_the_weights_are_applied_once_a_window(self, tmp_path, monkeypatch):
        """Each window's years go to apply_weights and aggregate_gradient
        at once, and the people once more, for each leaf."""
        calls = {"apply_weights": 0, "aggregate_gradient": 0}
        for name in calls:
            original = getattr(delta, name)

            def counted(*args, _name=name, _original=original, **kwargs):
                calls[_name] += 1
                return _original(*args, **kwargs)

            monkeypatch.setattr(delta, name, counted)
        delta.run_delta(config(ratio_run(tmp_path)), stage="aggregate")
        leaves, windows = 3, len(WINDOWS)
        assert calls == {
            "apply_weights": leaves * windows,
            "aggregate_gradient": leaves * (windows + 1),
        }

    def test_a_year_with_no_ratio_leaves_its_target_and_window_out(self, tmp_path):
        """u2 has no GDP in 2021, so T2, which u2 alone feeds, has no
        ratio that year and no share in 2020-2022. T1 keeps its share,
        and T2 its other windows. Every model leaves out the same row."""
        raw = ratio_run(tmp_path)
        write_gdp(
            tmp_path, lambda u, y: 0.0 if (u, y) == ("u2", 2021) else gdp_of(u, y)
        )
        result = delta.run_delta(config(raw), stage="all")
        for leaf, path in result.leaf_paths.items():
            values, _, _, _ = written(path)
            assert ("T2", "2020-2022") not in values
            assert {("T1", "2020-2022"), ("T2", "2024-2025"), ("T2", "2025")} <= set(
                values
            )
        (entry, *_) = result.manifest["leaves"]
        assert entry["targets"]["short_windows"] == [
            {"target": ["T2"], "window": "2020-2022", "years": 2, "of": 3}
        ]
        stats = pd.read_parquet(result.stats_path)
        kept = set(zip(stats["target_id"], stats["window"]))
        assert ("T2", "2020-2022") not in kept and ("T1", "2020-2022") in kept

    def test_the_two_aggregations_have_to_give_one_denominator(
        self, tmp_path, monkeypatch
    ):
        original = delta.aggregate_gradient

        def moved(*args, **kwargs):
            targets, aggregated = original(*args, **kwargs)
            stacked = args[2]
            if stacked.shape[0] > 1:
                aggregated = aggregated.copy()
                aggregated[:, -1] *= 1 + 1e-6
            return targets, aggregated

        monkeypatch.setattr(delta, "aggregate_gradient", moved)
        with pytest.raises(delta.DeltaRefused) as error:
            delta.run_delta(config(ratio_run(tmp_path)), stage="aggregate")
        assert "the denominator is" in str(error.value)
        assert "by aggregate_gradient and" in str(error.value)


def test_the_share_is_the_montecarlo_ratio_s_mean_over_the_window(tmp_path):
    """The same central files, joins, steps and weights through the
    pipeline of draws, whose ratio leaves hold each year's ratio and its
    two sums: a delta window's share is the mean of those ratios, and its
    denominator the mean of those denominators."""
    raw = ratio_run(tmp_path)
    result = delta.run_delta(config(raw), stage="aggregate")
    draws = MonteCarloPipelineConfig.model_validate(
        {
            "weights": raw["weights"],
            "roots": ROOTS,
            "tree": {
                "root": raw["tree"]["central"]["root"],
                "levels": list(LEVELS),
                "filename": FILENAME,
                "subtract_filename": SUBTRACT,
                "expect": copy.deepcopy(LEVELS),
            },
            "data": {
                "format": "netcdf",
                "region_dim": "region",
                "region_labels": "regions",
                "value_col": "rebased",
                "kind": "ratio",
                "denominator_col": "gdp",
                "version": pipeline_tests.SOURCE_VERSION,
            },
            "join": raw["join"],
            "step": raw["step"],
            "stats": {
                "sample_dims": ["gcm"],
                "model_dims": ["gcm"],
                "time_col": "year",
                "quantile_method": "linear",
                "summation": "fast",
                "time_reduction": "window_mean",
                "windows": raw["stats"]["windows"],
                "quantiles": [0.5],
            },
            "output": {"dir": str(tmp_path / "draws"), "write_leaves": True},
        }
    )
    run_pipeline(draws, stage="aggregate")
    (path,) = (
        p
        for p in (tmp_path / "draws" / "leaves").rglob("*.parquet")
        if "/m2/" in str(p)
    )
    by_year = pd.read_parquet(path)
    values, _, denominators, _ = written(result.leaf_paths[LEAF])
    assert values
    for (target, label), value in values.items():
        rows = by_year[
            (by_year["target_id"] == target) & by_year["year"].isin(WINDOWS[label])
        ]
        assert len(rows) == len(WINDOWS[label])
        assert value == pytest.approx(rows["rebased"].mean(), rel=1e-12)
        assert denominators[target, label] == pytest.approx(
            rows[apply_module.DENOMINATOR_COLUMN].mean(), rel=1e-14
        )


@pytest.mark.parametrize(
    "edit, said",
    [
        (
            lambda raw: raw["data"].pop("denominator_col"),
            "kind = 'ratio' names its denominator",
        ),
        (lambda raw: raw["data"].update(denominator_col="nothing"), "is not a join"),
        (
            lambda raw: raw["data"].update(kind="extensive"),
            "denominator_col is a ratio's",
        ),
    ],
)
def test_a_ratio_declares_its_denominator_as_a_join(tmp_path, edit, said):
    raw = ratio_run(tmp_path)
    edit(raw)
    with pytest.raises(ValueError) as error:
        config(raw)
    assert said in str(error.value)


def test_a_denominator_the_table_lacks_is_refused_in_the_plan(tmp_path):
    raw = ratio_run(tmp_path)
    frame = pd.read_parquet(tmp_path / "gdp.parquet")
    frame = frame[~((frame["region"] == "u2") & (frame["year"] == 2025))]
    frame.to_parquet(tmp_path / "gdp.parquet", index=False)
    plan = planned(raw)
    (refusal,) = plan.refusals
    assert refusal.startswith("join 'gdp': ") and "has no value for 1 rows" in refusal


def test_a_model_with_another_denominator_is_refused_by_the_reduce(tmp_path):
    """A GDP table keyed on the model gives m2 another GDP in one year."""
    raw = ratio_run(tmp_path)
    rows = [
        {
            "region": u,
            "year": y,
            "gcm": m,
            "ssp": "SSP3",
            "gdp": gdp_of(u, y) + (m == "m2" and y == 2024),
        }
        for u in UNITS
        for y in YEARS
        for m in LEVELS["gcm"]
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "gdp.parquet", index=False)
    raw["join"][-1]["keys"] = {
        "region": "unit_id",
        "year": "year",
        "gcm": "gcm",
        "ssp": "ssp",
    }
    with pytest.raises(delta.DeltaRefused) as error:
        delta.run_delta(config(raw), stage="all")
    assert "another denominator" in str(error.value)


def test_a_reduce_mixes_the_shares_and_keeps_the_rows_of_every_model(tmp_path):
    result = delta.run_delta(config(ratio_run(tmp_path)), stage="all")
    stats = pd.read_parquet(result.stats_path)
    weights = {"m1": 0.2, "m2": 0.5, "m3": 0.3}
    means = stats[stats["statistic"] == "mean"].set_index(["target_id", "window"])[
        "value"
    ]
    for (target, label), mean in means.items():
        ours = sum(
            w * by_hand(tmp_path, f"rcp85/{m}/low/SSP3")[0][target, label]
            for m, w in weights.items()
        )
        assert mean == pytest.approx(ours, rel=1e-12)
    assert "denominator" not in stats.columns
    said = result.manifest
    assert said["data"]["kind"] == "ratio" and said["data"]["denominator_col"] == "gdp"


def second_run(root: Path, weights: dict, gdp_path: Path) -> dict:
    raw = ratio_run(root)
    raw["weights"] = weights
    raw["join"][-1]["path"] = str(gdp_path)
    return raw


def total(one: Path, other: Path, models: str, out: Path) -> delta.DeltaTotalConfig:
    return delta.DeltaTotalConfig.model_validate(
        {
            "roots": ROOTS,
            "total": {
                "runs": [str(one), str(other)],
                "cross_covariance": "zero",
                "cross_covariance_source": "a test",
            },
            "stats": {
                "include_mean": True,
                "quantiles": [0.5],
                "model_weights": models,
                "model_weight_level": "gcm",
                "model_weight_names": {"m3": "model_three"},
            },
            "output": {"dir": str(out), "stem": "total"},
        }
    )


class TestATotalOfTwoShares:
    def test_two_shares_of_one_gdp_add(self, tmp_path):
        one = ratio_run(tmp_path / "one")
        other = second_run(
            tmp_path / "other", one["weights"], Path(one["join"][-1]["path"])
        )
        a = delta.run_delta(config(one), stage="aggregate")
        b = delta.run_delta(config(other), stage="aggregate")
        result = delta.run_total(
            total(
                a.leaves_manifest_path,
                b.leaves_manifest_path,
                one["stats"]["model_weights"],
                tmp_path / "t",
            )
        )
        stats = pd.read_parquet(result.stats_path)
        assert len(stats) > 0

    def test_two_shares_of_other_gdp_tables_are_refused(self, tmp_path):
        one = ratio_run(tmp_path / "one")
        moved = write_gdp(tmp_path, lambda u, y: gdp_of(u, y) * 2)
        other = second_run(tmp_path / "other", one["weights"], moved)
        a = delta.run_delta(config(one), stage="aggregate")
        b = delta.run_delta(config(other), stage="aggregate")
        cfg = total(
            a.leaves_manifest_path,
            b.leaves_manifest_path,
            one["stats"]["model_weights"],
            tmp_path / "t",
        )
        with pytest.raises(delta.DeltaRefused) as error:
            delta.run_total(cfg)
        assert "differ in 'denominator'" in str(error.value)
        said = json.loads(a.leaves_manifest_path.read_text())
        assert said["data"]["denominator_col"] == "gdp"


def test_a_source_with_no_weight_is_refused_in_a_ratio_as_in_a_total(
    tmp_path, monkeypatch
):
    """Its numerator and its denominator reach no target, so a share
    lacks both until the config names it with its reason."""
    raw = ratio_run(tmp_path)
    no_weight_in(monkeypatch, "u1")
    (refusal,) = planned(raw).refusals
    assert "of the weights' sources have no weight in any of their rows" in refusal
    raw["sources"] = {"left_out": [{"id": "u1", "why": "no weight"}]}
    assert planned(raw).refusals == []
