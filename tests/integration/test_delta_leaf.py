"""A delta leaf is aggregated to its targets. For each target and window
the leaf holds the central value `apply_weights` gives and a gradient
valued before the weights, and a leaf is refused where its G V G' is
not its stored variance or where the two aggregations of its central
value differ. The trees are those of the plan's tests, over two units
that feed two targets, one unit split between them."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cil_regionalization import gradients
from cil_regionalization.config import Config
from cil_regionalization.pipelines import delta
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from cil_regionalization.pipelines.montecarlo import main as pipeline_main
from tests.integration import test_montecarlo_pipeline as pipeline_tests
from tests.integration.test_delta_plan import (
    FILENAME,
    LEAF,
    LEVELS,
    SUBTRACT,
    UNITS,
    YEARS,
    _a_central_file_in_the_gradient_tree,
    _a_central_file_that_holds_the_gradient_too,
    _a_covariance_that_is_not_square,
    _a_gradient_file_in_the_central_tree,
    _a_point_estimate_and_the_gradient_under_two_names,
    _a_year_short,
    _another_covariance,
    _coefficients_under_another_name,
    _other_regions,
    _toml,
    build,
    covariance,
    leaf_file,
    planned,
    write_central,
    write_gradient,
)

netCDF4 = pytest.importorskip("netCDF4")

WINDOWS = {"2020-2022": [2020, 2021, 2022], "2024-2025": [2024, 2025], "2025": [2025]}
TARGETS = ["T1", "T2"]
# the pipeline tests' weights: u1 lies in T1, and u2 half in each
SHARES = {("T1", "u1"): 1.0, ("T1", "u2"): 0.5, ("T2", "u2"): 0.5}
A_GRADIENT_FILE_SAID = (
    "holds rebased_bcde, which delta.gradient_col names as the gradient, so it "
    "is a gradient file. delta.stored_variance_col says the rebased of a "
    "gradient file is the variance it stores, and not a point estimate. No "
    "setting reads a file that holds the gradient as a file of point estimates, "
    "whatever else it holds. tree.central has to name files of point estimates "
    "that do not hold it."
)


def config(raw: dict) -> delta.DeltaPipelineConfig:
    return delta.DeltaPipelineConfig.model_validate(raw)


def read(path: Path, name: str) -> np.ndarray:
    """A variable of a NetCDF file as float64, as the files hold it."""
    with netCDF4.Dataset(path) as ds:
        return np.asarray(np.ma.filled(ds.variables[name][:], np.nan), dtype="float64")


def edit(path: Path, name: str, where: tuple, value) -> None:
    """One cell of a variable of a NetCDF file, written in place. A
    callable takes the cell as it is."""
    with netCDF4.Dataset(path, "a") as ds:
        variable = ds.variables[name]
        variable[where] = value(variable[where]) if callable(value) else value


def differences(root: Path, leaf: str = LEAF) -> tuple[np.ndarray, np.ndarray]:
    """The central value (year, unit) and the gradient (coefficient,
    year, unit) of a leaf, each its file less its histclim file."""
    at = root.joinpath("central", *leaf.split("/"))
    central = read(at / FILENAME, "rebased") - read(at / SUBTRACT, "rebased")
    at = root.joinpath("gradient", *leaf.split("/"))
    gradient = read(at / FILENAME, "rebased_bcde") - read(at / SUBTRACT, "rebased_bcde")
    # a tree of the tests may hold more units, after these two
    return central[:, : len(UNITS)], gradient[:, :, : len(UNITS)]


def factor(root: Path) -> np.ndarray:
    """What the config's four steps multiply a cell by, (year, unit)."""
    pop = pd.read_parquet(root / "pop.parquet").pivot(
        index="year", columns="region", values="pop"
    )
    usd = pd.read_parquet(root / "price.parquet").pivot(
        index="year", columns="region", values="usd"
    )
    return (
        pop.loc[YEARS, UNITS] / 0.0036 * usd.loc[YEARS, UNITS] * 1.273526
    ).to_numpy()


def by_hand(root: Path, leaf: str = LEAF, *, shares=SHARES, valued=True):
    """The leaf's central value and gradient by target and window, from
    the files and the tables with numpy alone: each cell valued, then
    the mean over the window's years, then the shares."""
    central, gradient = differences(root, leaf)
    scale = factor(root) if valued else np.ones_like(central)
    central, gradient = central * scale, gradient * scale[None]
    values, gradients = {}, {}
    for label, years in WINDOWS.items():
        rows = [YEARS.index(y) for y in years]
        for target in TARGETS:
            held = [(u, s) for (t, u), s in shares.items() if t == target]
            values[target, label] = sum(
                s * central[rows, UNITS.index(u)].mean() for u, s in held
            )
            gradients[target, label] = sum(
                s * gradient[:, rows, UNITS.index(u)].mean(axis=1) for u, s in held
            )
    return values, gradients


def written(result, leaf: str = LEAF):
    """A written leaf as the two dicts `by_hand` gives, with its shares."""
    table = delta.read_delta_leaf(result.leaf_paths[leaf])
    keys = list(zip(table.frame["target_id"], table.frame["window"]))
    values = dict(zip(keys, table.frame["value"]))
    gradients = dict(zip(keys, table.gradient))
    shares = dict(zip(keys, table.frame["weight_share"]))
    return values, gradients, shares


def manifest_of(root: Path) -> dict:
    return json.loads(
        (root / "out" / "leaves" / "delta.leaves.manifest.json").read_text()
    )


class TestALeaf:
    def test_it_holds_each_target_s_central_value_and_valued_gradient(self, tmp_path):
        result = delta.run_delta(config(build(tmp_path)), stage="aggregate")
        assert sorted(result.leaf_paths) == [
            f"rcp85/{m}/low/SSP3" for m in ("m1", "m2", "m3")
        ]
        for leaf in result.leaf_paths:
            values, gradients, shares = written(result, leaf)
            ours, our_gradients = by_hand(tmp_path, leaf)
            assert sorted(values) == sorted(ours)
            for key in ours:
                assert values[key] == pytest.approx(ours[key], rel=1e-12)
                assert gradients[key] == pytest.approx(our_gradients[key], rel=1e-12)
                assert gradients[key].shape == (4,)
                assert shares[key] == 1.0

    def test_a_cell_is_valued_before_the_weights_and_not_after(self, tmp_path):
        """Population and price differ between the two units of T1, so
        valuing the aggregated cell by the mean factor of its units is
        another number."""
        result = delta.run_delta(config(build(tmp_path)), stage="aggregate")
        values, _, _ = written(result)
        before, _ = by_hand(tmp_path)
        plain, _ = by_hand(tmp_path, valued=False)
        scale = factor(tmp_path)
        key = ("T1", "2025")
        after = plain[key] * scale[YEARS.index(2025)].mean()
        assert values[key] == pytest.approx(before[key], rel=1e-12)
        assert abs(after - before[key]) > 1e-3 * abs(before[key])

    def test_the_central_value_is_what_the_montecarlo_pass_writes(self, tmp_path):
        """The same central files, joins, steps and weights through the
        pipeline of draws, whose leaves hold a value a year."""
        raw = build(tmp_path)
        result = delta.run_delta(config(raw), stage="aggregate")
        levels = {k: v for k, v in LEVELS.items()}
        draws = MonteCarloPipelineConfig.model_validate(
            {
                "weights": raw["weights"],
                "tree": {
                    "root": raw["tree"]["central"]["root"],
                    "levels": list(levels),
                    "filename": FILENAME,
                    "subtract_filename": SUBTRACT,
                    "expect": levels,
                },
                "data": {
                    "format": "netcdf",
                    "region_dim": "region",
                    "region_labels": "regions",
                    "value_col": "rebased",
                    "kind": "extensive",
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
        values, _, _ = written(result)
        for (target, label), value in values.items():
            rows = by_year[
                (by_year["target_id"] == target) & by_year["year"].isin(WINDOWS[label])
            ]
            assert len(rows) == len(WINDOWS[label])
            assert value == pytest.approx(rows["rebased"].mean(), rel=1e-12)

    def test_the_files_are_written_alike_by_several_workers(
        self, tmp_path, monkeypatch
    ):
        raw = build(tmp_path)
        one = delta.run_delta(config(raw), stage="aggregate")
        started = []
        waves = delta.run_in_waves

        def counted(*args, **kwargs):
            started.append(kwargs["what"])
            return waves(*args, **kwargs)

        monkeypatch.setattr(delta, "run_in_waves", counted)
        raw["output"]["dir"] = str(tmp_path / "two")
        raw["run"] = {"n_workers": 2}
        two = delta.run_delta(config(raw), stage="aggregate")
        # the workers were started, or the two runs are one path twice
        assert started == ["the plan of a delta run", "the aggregate of a delta run"]
        for leaf, path in one.leaf_paths.items():
            assert path.read_bytes() == two.leaf_paths[leaf].read_bytes()

    def test_a_rate_is_a_mean_by_the_weights_and_takes_no_step(self, tmp_path):
        raw = build(tmp_path)
        weights = per_destination_weights(tmp_path / "rate")
        raw["weights"] = {"dir": str(weights), "weight": "area"}
        raw["data"]["kind"] = "intensive"
        raw["step"] = []
        result = delta.run_delta(config(raw), stage="aggregate")
        table = pd.read_parquet(weights / "weights.parquet")
        shares = {(r.target_id, r.unit_id): r.areawt for r in table.itertuples()}
        assert sum(s for (t, _), s in shares.items() if t == "T1") == pytest.approx(1.0)
        values, gradients, _ = written(result)
        ours, our_gradients = by_hand(tmp_path, shares=shares, valued=False)
        for key in ours:
            assert values[key] == pytest.approx(ours[key], rel=1e-12)
            assert gradients[key] == pytest.approx(our_gradients[key], rel=1e-12)

    def test_a_rate_over_part_of_a_target_is_the_mean_of_that_part(self, tmp_path):
        """With u2 left out T1 is u1 alone, whose share of T1's weights
        is under 1, and the mean of one source is that source."""
        raw = build(tmp_path)
        raw["weights"] = {
            "dir": str(per_destination_weights(tmp_path / "rate")),
            "weight": "area",
        }
        raw["data"]["kind"] = "intensive"
        raw["step"] = []
        raw["sources"] = {"left_out": [{"id": "u2", "why": "no value"}]}
        result = delta.run_delta(config(raw), stage="aggregate")
        values, gradients, shares = written(result)
        ours, our_gradients = by_hand(
            tmp_path, shares={("T1", "u1"): 1.0}, valued=False
        )
        assert sorted({t for t, _ in values}) == ["T1"]
        for key in values:
            assert values[key] == pytest.approx(ours[key], rel=1e-12)
            assert gradients[key] == pytest.approx(our_gradients[key], rel=1e-12)
            assert 0 < shares[key] < 1


def written_weights(
    folder: Path, normalization: str, *, no_weight: str | None = None
) -> Path:
    """The pipeline tests' weights under ``normalization``, written to
    ``folder`` as a run loads them. ``no_weight`` names a unit whose
    every weight is written as zero, and the area behind it, as a table
    holds a region of no area."""
    import geopandas as gpd
    from shapely.geometry import box

    from cil_regionalization.backends.local import LocalBackend
    from cil_regionalization.io import write_result
    from cil_regionalization.regions import RegionSet
    from cil_regionalization.weights import from_config_list

    folder.mkdir(parents=True)
    targets = gpd.GeoDataFrame(
        {"target_id": TARGETS, "geometry": [box(0, 0, 4, 4), box(4, 0, 8, 4)]},
        crs="EPSG:4326",
    )
    units = gpd.GeoDataFrame(
        {"unit_id": UNITS, "geometry": [box(1, 1, 2, 2), box(3.5, 2.5, 4.5, 3.5)]},
        crs="EPSG:4326",
    )
    targets.to_parquet(folder / "targets.parquet")
    units.to_parquet(folder / "units.parquet")
    cfg = Config.model_validate(
        {
            "project": {"name": "rate_weights"},
            "regions": {
                "path": str(folder / "targets.parquet"),
                "id_fields": ["target_id"],
                "version": "targets-v1",
                "on_invalid_geometry": "repair",
            },
            "source": {
                "path": str(folder / "units.parquet"),
                "id_fields": ["unit_id"],
                "version": pipeline_tests.SOURCE_VERSION,
                "on_invalid_geometry": "repair",
            },
            "weights": [{"name": "area"}],
            "backend": {"kind": "local", "coverage": "exact_fraction"},
            "output": {"dir": str(folder / "weights_out")},
            "normalization": normalization,
        }
    )
    result = LocalBackend().compute(
        RegionSet.from_config(cfg.regions), None, from_config_list(cfg.weights), cfg
    )
    if no_weight is not None:
        of_unit = result.frame["unit_id"] == no_weight
        result.frame.loc[of_unit, ["areawt", "area_raw"]] = 0.0
    write_result(result, str(folder / "weights_out"), "parquet")
    return folder / "weights_out"


def per_destination_weights(folder: Path) -> Path:
    """The pipeline tests' weights, normalised within each target."""
    return written_weights(folder, "per_destination")


def refused(raw: dict) -> str:
    """The reason a run is refused for."""
    with pytest.raises(delta.DeltaRefused) as caught:
        delta.run_delta(config(raw), stage="aggregate")
    return str(caught.value)


class TestTheTwoAggregations:
    """The central value goes through `apply_weights` and again through
    `aggregate_gradient`, and a leaf where the two differ is refused."""

    @staticmethod
    def _moved(monkeypatch, by: float) -> None:
        aggregate = delta.aggregate_gradient

        def moved(*args, **kwargs):
            targets, out = aggregate(*args, **kwargs)
            out = out.copy()
            out[list(targets["target_id"]).index("T2"), 0] *= 1 + by
            return targets, out

        monkeypatch.setattr(delta, "aggregate_gradient", moved)

    def test_a_sum_moved_in_one_target_is_refused_naming_it(
        self, tmp_path, monkeypatch
    ):
        self._moved(monkeypatch, 1e-6)
        reason = refused(build(tmp_path))
        assert "leaf rcp85/m1/low/SSP3" in reason
        assert "target ('T2',)" in reason
        assert "aggregate_gradient" in reason and "apply_weights" in reason
        assert "T1" not in reason

    def test_the_refusal_is_at_a_relative_1e_10(self, tmp_path, monkeypatch):
        self._moved(monkeypatch, 1e-9)
        assert "target ('T2',)" in refused(build(tmp_path))

    def test_a_difference_of_rounding_is_not_refused(self, tmp_path, monkeypatch):
        self._moved(monkeypatch, 1e-12)
        delta.run_delta(config(build(tmp_path)), stage="aggregate")

    def test_a_target_one_aggregation_lacks_is_refused(self, tmp_path, monkeypatch):
        aggregate = delta.aggregate_gradient

        def one_target(*args, **kwargs):
            targets, out = aggregate(*args, **kwargs)
            return targets.iloc[:1], out[:1]

        monkeypatch.setattr(delta, "aggregate_gradient", one_target)
        reason = refused(build(tmp_path))
        assert "('T2',)" in reason and "aggregate_gradient" in reason


def stored(root: Path, name: str = FILENAME) -> Path:
    return leaf_file(root, "gradient", name)


ROUNDING = 2.0**-24


def form(path: Path, absolute: bool = False) -> np.ndarray:
    """G V G' of every year and region of a gradient file, by einsum
    over what the file holds, or the same with every term taken as
    positive."""
    gradient, matrix = read(path, "rebased_bcde"), read(path, "vcv")
    if absolute:
        gradient, matrix = np.abs(gradient), np.abs(matrix)
    return np.einsum("cyr,cd,dyr->yr", gradient, matrix, gradient)


def of_absolute_values(path: Path) -> np.ndarray:
    return form(path, absolute=True)


def checked(gradient, matrix, held, regions=("a", "b", "c")) -> dict:
    """The leaf's check on one year given as arrays, and what it kept."""
    worst = {"worst_in_roundings": 0.0, "year": None, "region": None}
    delta._check_variance(
        np.asarray(gradient, dtype="float64"),
        np.asarray(matrix, dtype="float64"),
        np.asarray(held, dtype="float64"),
        list(regions),
        2021,
        worst,
    )
    return worst


class TestFourRoundingsOfTheScale:
    """G V G' is set against the stored variance by their difference
    over |g| |V| |g|, the form with every term taken as positive. A file
    rounds its gradient, its covariance and its variance to float32, and
    that puts the two four roundings of 2**-24 apart at the most. The
    difference is not set against the variance itself, which is no
    scale where the form cancels."""

    GRADIENT = np.array(
        [[1.0, 0.5, -2.0], [0.3, -1.5, 0.7], [-0.8, 0.2, 1.1], [0.6, 0.9, -0.4]]
    )

    def arrays(self):
        matrix = np.asarray(covariance(), dtype="float64")
        ours = np.einsum("cr,cd,dr->r", self.GRADIENT, matrix, self.GRADIENT)
        scale = np.einsum(
            "cr,cd,dr->r", np.abs(self.GRADIENT), np.abs(matrix), np.abs(self.GRADIENT)
        )
        return matrix, ours, scale

    @pytest.mark.parametrize("side", [1, -1])
    def test_just_over_four_roundings_is_refused(self, side):
        matrix, ours, scale = self.arrays()
        held = ours.copy()
        held[1] += side * 1.01 * 4 * ROUNDING * scale[1]
        with pytest.raises(delta._LeafRefused) as caught:
            checked(self.GRADIENT, matrix, held)
        reason = str(caught.value)
        assert "in year 2021 and region b G V G' is" in reason
        assert "They are 4.04 float32 roundings of |g| |V| |g| apart" in reason
        assert "Regions of that year more than 4 apart: 1 of the 3 compared." in reason

    @pytest.mark.parametrize("side", [1, -1])
    def test_just_under_four_roundings_passes(self, side):
        matrix, ours, scale = self.arrays()
        held = ours.copy()
        held[1] += side * 0.99 * 4 * ROUNDING * scale[1]
        worst = checked(self.GRADIENT, matrix, held)
        assert worst == {
            "worst_in_roundings": pytest.approx(3.96, rel=1e-6),
            "year": 2021,
            "region": "b",
        }

    def test_where_no_term_cancels_it_is_tighter_than_a_relative_1e_4(self):
        """Every term positive, so |g| |V| |g| is G V G' and four
        roundings are 2.4e-7 of the variance. A millionth of the
        variance, which a relative 1e-4 let pass a hundred times over,
        is refused."""
        gradient = np.abs(self.GRADIENT)
        matrix, _, _ = self.arrays()
        ours = np.einsum("cr,cd,dr->r", gradient, matrix, gradient)
        held = ours.copy()
        held[0] *= 1 + 1e-6
        with pytest.raises(delta._LeafRefused, match="They are 16.8 float32 roundings"):
            checked(gradient, matrix, held)
        held[0] = ours[0] * (1 + 2e-7)
        assert checked(gradient, matrix, held)["worst_in_roundings"] == pytest.approx(
            2e-7 / ROUNDING, rel=1e-6
        )

    def test_where_the_form_cancels_a_hundredth_of_the_variance_passes(self):
        """A gradient almost at right angles to the one direction the
        covariance has. G V G' is 2.5e-7 of |g| |V| |g| there, less than
        the rounding of what it is formed from, so a stored variance a
        hundredth off is inside four roundings. The same hundredth
        where no term cancels is refused."""
        direction = np.ones(4)
        matrix = np.outer(direction, direction)
        gradient = np.array([[1.0], [-1.0], [1.0], [-1.0 + 2e-3]])
        ours = float((direction @ gradient[:, 0]) ** 2)
        scale = float(np.abs(gradient[:, 0]).sum() ** 2)
        assert ours / scale == pytest.approx(2.5e-7, rel=0.01)
        worst = checked(gradient, matrix, [ours * 1.01], regions=("a",))
        assert worst["worst_in_roundings"] == pytest.approx(
            0.01 * ours / (ROUNDING * scale), rel=1e-3
        )
        assert worst["worst_in_roundings"] < 0.1
        with pytest.raises(delta._LeafRefused):
            checked(np.abs(gradient), matrix, [scale * 1.01], regions=("a",))

    def test_the_scale_takes_the_covariance_s_terms_as_positive_too(self):
        """Two coefficients that pull against each other, so the form
        cancels by the covariance's signs and not the gradient's. Two
        roundings of |g| |V| |g| are some 2.4e-4 of the variance there,
        and pass."""
        matrix = np.array([[1.0, -0.999], [-0.999, 1.0]])
        gradient = np.array([[1.0], [1.0]])
        ours, scale = 0.002, 3.998
        worst = checked(gradient, matrix, [ours + 2 * ROUNDING * scale], regions=("a",))
        assert worst["worst_in_roundings"] == pytest.approx(2.0, rel=1e-6)

    @pytest.mark.parametrize("off, roundings", [(1e-3, 1.05), (2e-3, 4.2)])
    def test_a_stored_variance_of_zero_meets_the_same_four_roundings(
        self, off, roundings
    ):
        """A zero has no rule of its own. Beside a form that cancels to
        under four roundings of |g| |V| |g| it passes, as a variance of
        that size would, and beside one a little over it is refused."""
        direction = np.ones(4)
        matrix = np.outer(direction, direction)
        gradient = np.array([[1.0], [-1.0], [1.0], [-1.0 + off]])
        if roundings < 4:
            worst = checked(gradient, matrix, [0.0], regions=("a",))
            assert worst["worst_in_roundings"] == pytest.approx(roundings, rel=0.01)
        else:
            with pytest.raises(delta._LeafRefused) as caught:
                checked(gradient, matrix, [0.0], regions=("a",))
            reason = str(caught.value)
            assert "and the variance stored is 0. They are 4.2 float32" in reason

    def test_a_stored_zero_over_a_gradient_of_zero_passes(self):
        matrix, ours, _ = self.arrays()
        gradient = self.GRADIENT.copy()
        gradient[:, 2] = 0.0
        held = ours.copy()
        held[2] = 0.0
        # the other two regions are a last bit of float64 apart, by einsum
        assert checked(gradient, matrix, held)["worst_in_roundings"] < 1e-6

    @pytest.mark.parametrize("times, refused", [(1.01, True), (0.99, False)])
    def test_a_region_of_zero_does_not_hide_the_others_of_its_year(
        self, times, refused
    ):
        """A region with a gradient of zero and a variance of zero has
        no size to give. The year's other regions are still judged
        beside it, and the largest of them is the one kept."""
        matrix, ours, scale = self.arrays()
        gradient = self.GRADIENT.copy()
        gradient[:, 0] = 0.0
        held = ours.copy()
        held[0] = 0.0
        held[1] += times * 4 * ROUNDING * scale[1]
        if refused:
            with pytest.raises(delta._LeafRefused) as caught:
                checked(gradient, matrix, held)
            reason = str(caught.value)
            assert "in year 2021 and region b G V G' is" in reason
            assert "more than 4 apart: 1 of the 3 compared" in reason
        else:
            assert checked(gradient, matrix, held) == {
                "worst_in_roundings": pytest.approx(3.96, rel=1e-6),
                "year": 2021,
                "region": "b",
            }

    def test_the_largest_of_several_years_is_the_one_kept(self):
        matrix, ours, scale = self.arrays()
        worst = {"worst_in_roundings": 0.0, "year": None, "region": None}
        for year, (unit, times) in {
            2020: (0, 1.0),
            2021: (2, 3.0),
            2022: (1, 2.0),
        }.items():
            held = ours.copy()
            held[unit] += times * ROUNDING * scale[unit]
            delta._check_variance(
                self.GRADIENT, matrix, held, ["a", "b", "c"], year, worst
            )
        assert worst == {
            "worst_in_roundings": pytest.approx(3.0, rel=1e-6),
            "year": 2021,
            "region": "c",
        }

    def test_a_stored_variance_over_a_gradient_of_zero_is_refused(self):
        """Nothing rounds to a variance where the gradient is zero, so
        no number of roundings is given."""
        matrix, ours, _ = self.arrays()
        gradient = self.GRADIENT.copy()
        gradient[:, 2] = 0.0
        held = ours.copy()
        held[2] = 1e-12
        with pytest.raises(delta._LeafRefused) as caught:
            checked(gradient, matrix, held)
        reason = str(caught.value)
        assert (
            "in year 2021 and region c G V G' is 0 and the variance stored is 1e-12."
            in reason
        )
        assert "The gradient is zero there" in reason
        assert "roundings of |g| |V| |g| apart" not in reason


class TestTheVarianceALeafStores:
    """G V G' of each gradient file is its own stored variance, in every
    year the pass reads and every region."""

    def test_a_stored_variance_that_is_another_is_refused(self, tmp_path):
        raw = build(tmp_path)
        edit(
            stored(tmp_path, SUBTRACT),
            "rebased",
            (YEARS.index(2021), 1),
            lambda v: v * 1.01,
        )
        reason = refused(raw)
        assert f"leaf {LEAF}: the gradient tree's histclim file" in reason
        assert "year 2021" in reason and "region u2" in reason
        assert "float32 roundings of |g| |V| |g| apart" in reason
        assert "can put them 4 apart at the most" in reason
        assert "relative" not in reason

    def test_a_difference_of_2e_5_of_the_variance_is_refused(self, tmp_path):
        """A relative tolerance of 1e-4 let this pass. Where no term of
        the form cancels, four roundings of |g| |V| |g| are 2.4e-7 of
        the variance."""
        raw = build(tmp_path)
        edit(
            stored(tmp_path),
            "rebased",
            (YEARS.index(2021), 1),
            lambda v: v * (1 + 2e-5),
        )
        reason = refused(raw)
        assert "year 2021" in reason and "region u2" in reason

    def test_a_difference_of_rounding_passes_and_the_largest_is_recorded(
        self, tmp_path
    ):
        raw = build(tmp_path)
        path = stored(tmp_path)
        year, unit = YEARS.index(2021), 1
        scale = of_absolute_values(path)
        edit(
            path,
            "rebased",
            (year, unit),
            lambda v: v + 1.5 * ROUNDING * scale[year, unit],
        )
        delta.run_delta(config(raw), stage="aggregate")
        record = next(
            e for e in manifest_of(tmp_path)["leaves"] if e["leaf"] == LEAF.split("/")
        )
        worst = record["variance_check"]["the gradient tree's file"]
        # by this file's own arithmetic, over the years the windows take
        apart = np.abs(form(path) - read(path, "rebased")) / (ROUNDING * scale)
        taken = [
            YEARS.index(y) for y in sorted({y for w in WINDOWS.values() for y in w})
        ]
        at = np.unravel_index(np.argmax(apart[taken]), apart[taken].shape)
        assert (taken[at[0]], at[1]) == (year, unit)
        assert 0.5 < apart[year, unit] < 3.5
        assert worst["worst_in_roundings"] == pytest.approx(apart[year, unit], rel=1e-9)
        assert (worst["year"], worst["region"]) == (2021, "u2")

    def test_a_year_no_window_takes_is_not_read(self, tmp_path):
        raw = build(tmp_path)
        edit(stored(tmp_path), "rebased", (YEARS.index(2018), 0), lambda v: v * 2)
        delta.run_delta(config(raw), stage="aggregate")

    def test_a_variance_stored_as_zero_over_a_gradient_that_is_not_is_refused(
        self, tmp_path
    ):
        raw = build(tmp_path)
        edit(stored(tmp_path), "rebased", (YEARS.index(2025), 0), 0.0)
        reason = refused(raw)
        assert "year 2025" in reason and "region u1" in reason
        assert "and the variance stored is 0. They are" in reason
        assert "float32 roundings of |g| |V| |g| apart" in reason

    def test_a_gradient_of_zero_with_a_variance_of_zero_passes(self, tmp_path):
        raw = build(tmp_path)
        for name in (FILENAME, SUBTRACT):
            with netCDF4.Dataset(stored(tmp_path, name), "a") as ds:
                ds.variables["rebased_bcde"][:, YEARS.index(2025), 0] = 0.0
                ds.variables["rebased"][YEARS.index(2025), 0] = 0.0
        result = delta.run_delta(config(raw), stage="aggregate")
        _, gradients, _ = written(result)
        assert np.all(np.isfinite(gradients["T1", "2025"]))

    def test_coefficients_exchanged_are_refused(self, tmp_path):
        """The stored variance is of the gradient as written, so the
        same file with two coefficients exchanged is not it."""
        raw = build(tmp_path)
        with netCDF4.Dataset(stored(tmp_path), "a") as ds:
            held = np.array(ds.variables["rebased_bcde"][:])
            ds.variables["rebased_bcde"][:] = held[[1, 0, 2, 3]]
        assert f"leaf {LEAF}: the gradient tree's file" in refused(raw)

    def test_a_variance_stored_as_nan_over_a_gradient_that_is_a_number_is_refused(
        self, tmp_path
    ):
        raw = build(tmp_path)
        edit(stored(tmp_path), "rebased", (YEARS.index(2021), 1), np.nan)
        reason = refused(raw)
        assert "year 2021 and region u2" in reason
        assert "One is a number and the other is not." in reason

    @pytest.mark.parametrize(
        "moved, region, counted",
        [
            ({1: 1.01}, "u2", "1 of the 2 compared"),
            ({0: 1.05, 1: 1.01}, "u1", "2 of the 2 compared"),
        ],
    )
    def test_the_refusal_counts_the_regions_of_the_year_that_are_over(
        self, tmp_path, moved, region, counted
    ):
        """One region further apart than rounding gives and every region
        so are two findings, and the region named is the one furthest
        apart."""
        raw = build(tmp_path)
        for unit, by in moved.items():
            edit(
                stored(tmp_path),
                "rebased",
                (YEARS.index(2021), unit),
                lambda v, by=by: v * by,
            )
        reason = refused(raw)
        assert f"in year 2021 and region {region} G V G' is" in reason
        assert (
            f"Regions of that year more than 4 apart: {counted}. This is the one "
            f"furthest apart. The gradient, the covariance"
        ) in reason

    @pytest.mark.parametrize(
        "units, counted", [((0,), "1 of the 2"), ((0, 1), "2 of the 2")]
    )
    def test_a_variance_stored_as_zero_is_counted_over_the_year(
        self, tmp_path, units, counted
    ):
        raw = build(tmp_path)
        for unit in units:
            edit(stored(tmp_path), "rebased", (YEARS.index(2025), unit), 0.0)
        reason = refused(raw)
        assert "in year 2025 and region u1 G V G' is" in reason
        assert (
            f"Regions of that year more than 4 apart: {counted} compared. This is "
            f"the one furthest apart."
        ) in reason

    @pytest.mark.parametrize(
        "units, counted", [((1,), "1 of the 2"), ((0, 1), "2 of the 2")]
    )
    def test_a_variance_stored_as_nan_is_counted_over_the_year(
        self, tmp_path, units, counted
    ):
        raw = build(tmp_path)
        for unit in units:
            edit(stored(tmp_path), "rebased", (YEARS.index(2021), unit), np.nan)
        reason = refused(raw)
        assert (
            f"One is a number and the other is not. It is so in {counted} regions "
            f"of that year, and this is the first."
        ) in reason


THE_OTHER_THREE = (
    "the gradient tree's histclim file, the central tree's file and the central "
    "tree's histclim file"
)
THE_CENTRAL_TWO = "the central tree's file and the central tree's histclim file"


class TestWhatALeafRefusedDidNotRead:
    """A leaf stops at its first refusal. The refusal names what of the
    leaf was not read after it, so that one cell named is not taken for
    the only one. The windows take 2020 to 2022, 2024 and 2025."""

    @pytest.mark.parametrize(
        "name, year, not_read",
        [
            (
                FILENAME,
                2021,
                f"Not read: {THE_OTHER_THREE} in 2021, and every file of the leaf "
                f"in the 3 years the windows take after 2021.",
            ),
            (
                FILENAME,
                2024,
                f"Not read: {THE_OTHER_THREE} in 2024, and every file of the leaf "
                f"in the one year the windows take after 2024.",
            ),
            (
                SUBTRACT,
                2025,
                f"Not read: {THE_CENTRAL_TWO} in 2025, the last year the windows take.",
            ),
        ],
    )
    def test_a_stored_variance_that_is_another(self, tmp_path, name, year, not_read):
        raw = build(tmp_path)
        edit(
            stored(tmp_path, name),
            "rebased",
            (YEARS.index(year), 1),
            lambda v: v * 1.01,
        )
        reason = refused(raw)
        assert (
            f"or the file is not read as it was written. The leaf was read no further. {not_read}"
            in reason
        )

    def test_a_value_that_is_not_a_number(self, tmp_path):
        raw = build(tmp_path)
        edit(leaf_file(tmp_path, "central"), "rebased", (YEARS.index(2021), 0), np.nan)
        reason = refused(raw)
        assert (
            "with its reason. The leaf was read no further. Not read: the central "
            "tree's histclim file in 2021, and every file of the leaf in the 3 "
            "years the windows take after 2021."
        ) in reason

    def test_the_last_file_of_the_last_year(self, tmp_path):
        raw = build(tmp_path)
        edit(
            leaf_file(tmp_path, "central", SUBTRACT),
            "rebased",
            (YEARS.index(2025), 0),
            np.nan,
        )
        reason = refused(raw)
        assert f"leaf {LEAF}: the central tree's histclim file" in reason
        assert reason.split(" The run stopped")[0].endswith(
            "with its reason. That is the last file of the last year the windows "
            "take, so nothing of the leaf was left unread."
        )


class TestOnePathForOneQuantity:
    """The pass reads a gradient file through `GradientFile`, as
    `read_gradient_leaf` does, and forms G V G' by the one function
    `delta_method` forms it by."""

    def test_the_pass_reads_each_year_as_read_gradient_leaf_does(
        self, tmp_path, monkeypatch
    ):
        raw = build(tmp_path)
        asked = []
        leaf = gradients.GradientFile.leaf

        def recorded(self, year):
            asked.append((Path(self.path).name, year))
            return leaf(self, year)

        monkeypatch.setattr(gradients.GradientFile, "leaf", recorded)
        assert "refused" not in leaf_alone(raw)
        years = sorted({y for window in WINDOWS.values() for y in window})
        assert sorted(asked) == sorted(
            (name, year) for name in (FILENAME, SUBTRACT) for year in years
        )

    def test_a_file_is_opened_once_for_all_its_years(self, tmp_path, monkeypatch):
        raw = build(tmp_path)
        opened = []
        open_ = gradients.GradientFile.__init__

        def recorded(self, path, **names):
            opened.append(Path(path).name)
            open_(self, path, **names)

        monkeypatch.setattr(gradients.GradientFile, "__init__", recorded)
        assert "refused" not in leaf_alone(raw)
        assert sorted(opened) == sorted([FILENAME, SUBTRACT])

    def test_the_stored_variance_is_checked_against_the_one_form(
        self, tmp_path, monkeypatch
    ):
        raw = build(tmp_path)
        form = gradients._quadratic_form
        monkeypatch.setattr(
            gradients, "_quadratic_form", lambda g, v: form(g, v) * 1.01
        )
        reason = refused(raw)
        assert "G V G' is" in reason
        assert "float32 roundings of |g| |V| |g| apart" in reason


def leaf_alone(raw: dict, name: str = LEAF) -> dict:
    """What one leaf gives without the plan before it, as a file that
    changed after the plan would be met."""
    cfg = config(raw)
    plan = delta.resolve_delta_plan(cfg)
    delta._set_up(cfg, plan.years)
    (leaf,) = (leaf for leaf in plan.leaves if leaf.name == name)
    return delta._aggregate_leaf(leaf)


class TestAFileThatChangedAfterThePlan:
    """The plan refuses these before a leaf is read. The leaf reads the
    same facts again as it opens its files, and refuses on its own."""

    def test_the_leaf_alone_is_aggregated(self, tmp_path):
        assert leaf_alone(build(tmp_path))["rows"] == 6

    @pytest.mark.parametrize(
        "change, said",
        [
            (_a_year_short, "lacks the years [2025] that the windows take."),
            (_other_regions, "holds other regions, or the same in another order, than"),
            (_another_covariance, "its two gradient files hold different covariances."),
            (
                _a_covariance_that_is_not_square,
                "is refused, since covariance matrix has shape (4, 3), which is "
                "not square.",
            ),
            (
                _coefficients_under_another_name,
                "is refused, since gradient variable 'rebased_bcde' is over "
                "('coef', 'year', 'region'). A gradient is over 'coefficient', "
                "'year' and the regions.",
            ),
            (
                lambda root, raw: raw["delta"].update(gradient_col="absent"),
                "holds no variable absent, which delta.gradient_col names as the "
                "gradient. Either tree.gradient names files that are not gradient "
                "files, or the gradient goes under another name in them.",
            ),
            (
                lambda root, raw: raw["delta"].update(covariance_col="absent"),
                "has no variable or dimension 'absent'.",
            ),
            (
                _a_central_file_in_the_gradient_tree,
                "the gradient tree's histclim file, ",
            ),
            (
                _a_central_file_in_the_gradient_tree,
                "holds no variable rebased_bcde, which delta.gradient_col names as "
                "the gradient. Either tree.gradient names files that are not "
                "gradient files, or the gradient goes under another name in them.",
            ),
            (
                _a_gradient_file_in_the_central_tree,
                A_GRADIENT_FILE_SAID,
            ),
            (
                _a_central_file_that_holds_the_gradient_too,
                A_GRADIENT_FILE_SAID,
            ),
            (
                _a_point_estimate_and_the_gradient_under_two_names,
                "holds rebased_bcde, which delta.gradient_col names as the "
                "gradient, so it is a gradient file. No setting reads a file "
                "that holds the gradient as a file of point estimates, whatever "
                "else it holds. tree.central has to name files of point "
                "estimates that do not hold it.",
            ),
            (
                lambda root, raw: raw["delta"].update(stored_variance_col="absent"),
                "has no variable 'absent', the variance a gradient file stores.",
            ),
        ],
    )
    def test_a_file_is_refused_as_the_plan_would_refuse_it(
        self, tmp_path, change, said
    ):
        raw = build(tmp_path)
        change(tmp_path, raw)
        outcome = leaf_alone(raw)
        assert (
            outcome["refused"].startswith(f"leaf {LEAF}: ")
            and said in outcome["refused"]
        )
        assert planned(raw).refusals

    def test_a_leaf_says_of_the_other_tree_s_file_what_the_plan_says(self, tmp_path):
        """One wording for one refusal, in the plan and in the leaf."""
        raw = build(tmp_path)
        _a_gradient_file_in_the_central_tree(tmp_path, raw)
        (of_the_plan,) = planned(raw).refusals
        assert leaf_alone(raw)["refused"] == of_the_plan

    def test_a_variance_is_not_aggregated_as_a_point_estimate(self, tmp_path):
        """What the refusal is for. With the central tree's file made a
        gradient file the run stops, and no leaf holds the variance of
        that file as a value."""
        raw = build(tmp_path)
        _a_gradient_file_in_the_central_tree(tmp_path, raw)
        reason = refused(raw)
        assert "so it is a gradient file" in reason
        assert not list((tmp_path / "out").rglob("*.parquet"))

    def test_a_cell_with_no_factor_is_refused(self, tmp_path):
        raw = build(tmp_path)
        table = pd.read_parquet(tmp_path / "price.parquet")
        table = table[~((table["region"] == "u2") & (table["year"] == 2025))]
        table.to_parquet(tmp_path / "price.parquet", index=False)
        outcome = leaf_alone(raw)
        assert (
            "join 'price' has no value for 1 of the cells the run takes (first: u2 in 2025)"
            in outcome["refused"]
        )
        assert "[[sources.left_out]]" in outcome["refused"]


class TestAValueThatIsNotANumber:
    def test_a_central_value_that_is_nan_for_a_source_kept_is_refused(self, tmp_path):
        raw = build(tmp_path)
        edit(leaf_file(tmp_path, "central"), "rebased", (YEARS.index(2021), 0), np.nan)
        reason = refused(raw)
        assert f"leaf {LEAF}: the central tree's file" in reason
        assert "year 2021" in reason and "u1" in reason
        assert "is not finite" in reason

    def test_a_gradient_that_is_nan_for_a_source_kept_is_refused(self, tmp_path):
        raw = build(tmp_path)
        for name in ("rebased_bcde", "rebased"):
            where = (
                (2, YEARS.index(2024), 1)
                if name == "rebased_bcde"
                else (YEARS.index(2024), 1)
            )
            edit(stored(tmp_path, SUBTRACT), name, where, np.nan)
        reason = refused(raw)
        assert f"leaf {LEAF}: the gradient tree's histclim file" in reason
        assert "year 2024" in reason and "u2" in reason

    def test_a_nan_in_a_source_left_out_is_not_read_as_a_value(self, tmp_path):
        raw = build(tmp_path)
        raw["sources"] = {"left_out": [{"id": "u2", "why": "no price"}]}
        edit(leaf_file(tmp_path, "central"), "rebased", (YEARS.index(2021), 1), np.nan)
        delta.run_delta(config(raw), stage="aggregate")


class TestWhatIsLeftOut:
    def test_a_source_left_out_takes_its_only_target_with_it(self, tmp_path):
        raw = build(tmp_path)
        raw["sources"] = {"left_out": [{"id": "u2", "why": "no price"}]}
        result = delta.run_delta(config(raw), stage="aggregate")
        values, gradients, shares = written(result)
        only_u1 = {("T1", "u1"): 1.0}
        ours, our_gradients = by_hand(tmp_path, shares=only_u1)
        assert sorted(values) == [("T1", label) for label in sorted(WINDOWS)]
        for key in values:
            assert values[key] == pytest.approx(ours[key], rel=1e-12)
            assert gradients[key] == pytest.approx(our_gradients[key], rel=1e-12)
            # u1 is two thirds of the area T1 is weighted by
            assert 0 < shares[key] < 1
        said = manifest_of(tmp_path)
        assert said["sources"]["left_out"] == [{"id": "u2", "why": "no price"}]
        (entry,) = (e for e in said["leaves"] if e["leaf"] == LEAF.split("/"))
        assert entry["targets"]["left_out"]["every source left out"] == [
            {"target": ["T2"], "sources": ["u2"]}
        ]
        assert entry["targets"]["kept"] == 1

    def test_a_target_with_no_people_by_the_join_is_left_out(self, tmp_path):
        raw = build(tmp_path)
        no_people_in(tmp_path, "u2")
        result = delta.run_delta(config(raw), stage="aggregate")
        values, _, _ = written(result)
        assert sorted({t for t, _ in values}) == ["T1"]
        (entry,) = (
            e for e in manifest_of(tmp_path)["leaves"] if e["leaf"] == LEAF.split("/")
        )
        assert entry["targets"]["left_out"]["no people"] == [["T2"]]
        assert entry["targets"]["no_people"] == {
            "decided_by": "join",
            "by_join": [["T2"]],
            "by_weights": [],
            "by_join_only": [["T2"]],
            "by_weights_only": [],
        }

    def test_the_other_measure_keeps_it_and_both_are_recorded(self, tmp_path):
        raw = build(tmp_path)
        no_people_in(tmp_path, "u2")
        raw["targets"]["no_people_by"] = "weights"
        result = delta.run_delta(config(raw), stage="aggregate")
        values, _, _ = written(result)
        assert sorted({t for t, _ in values}) == ["T1", "T2"]
        assert values["T2", "2025"] == 0.0
        (entry,) = (
            e for e in manifest_of(tmp_path)["leaves"] if e["leaf"] == LEAF.split("/")
        )
        assert "no people" not in entry["targets"]["left_out"]
        assert entry["targets"]["no_people"]["decided_by"] == "weights"
        assert entry["targets"]["no_people"]["by_join_only"] == [["T2"]]

    def test_people_in_a_year_no_window_takes_do_not_count(self, tmp_path):
        """A target's people are counted over the years the run takes."""
        raw = build(tmp_path)
        no_people_in(tmp_path, "u2", years=[2020, 2021, 2022, 2024, 2025])
        result = delta.run_delta(config(raw), stage="aggregate")
        values, _, _ = written(result)
        assert sorted({t for t, _ in values}) == ["T1"]

    def test_people_in_any_year_the_run_takes_count(self, tmp_path):
        raw = build(tmp_path)
        no_people_in(tmp_path, "u2", years=[2020])
        result = delta.run_delta(config(raw), stage="aggregate")
        values, _, _ = written(result)
        assert sorted({t for t, _ in values}) == ["T1", "T2"]
        (entry,) = (
            e for e in manifest_of(tmp_path)["leaves"] if e["leaf"] == LEAF.split("/")
        )
        assert entry["targets"]["no_people"]["by_join"] == []

    def test_a_target_with_no_people_by_the_weights_own_count(
        self, tmp_path, monkeypatch
    ):
        """The table's own count behind the weight, zero here for T2,
        where the join counts people in it."""
        raw = build(tmp_path)
        raw["targets"]["no_people_by"] = "weights"
        load = delta._load_hashed

        def none_in_t2(cls, directory, stem):
            artifact, hashes = load(cls, directory, stem)
            frame = artifact.frame.copy()
            frame.loc[frame["target_id"] == "T2", "area_raw"] = 0.0
            return dataclasses.replace(artifact, frame=frame), hashes

        monkeypatch.setattr(delta, "_load_hashed", none_in_t2)
        result = delta.run_delta(config(raw), stage="aggregate")
        values, _, _ = written(result)
        assert sorted({t for t, _ in values}) == ["T1"]
        (entry,) = (
            e for e in manifest_of(tmp_path)["leaves"] if e["leaf"] == LEAF.split("/")
        )
        assert entry["targets"]["left_out"]["no people"] == [["T2"]]
        assert entry["targets"]["no_people"] == {
            "decided_by": "weights",
            "by_join": [],
            "by_weights": [["T2"]],
            "by_join_only": [],
            "by_weights_only": [["T2"]],
        }

    def test_the_weights_own_count_has_to_be_in_the_table(self, tmp_path, monkeypatch):
        raw = build(tmp_path)
        raw["targets"]["no_people_by"] = "weights"
        load = delta._load_hashed

        def no_count(cls, directory, stem):
            artifact, hashes = load(cls, directory, stem)
            return dataclasses.replace(
                artifact, frame=artifact.frame.drop(columns="area_raw")
            ), hashes

        monkeypatch.setattr(delta, "_load_hashed", no_count)
        (refusal,) = planned(raw).refusals
        assert "targets.no_people_by = 'weights'" in refusal and "area_raw" in refusal
        assert refusal.endswith("Declare no_people_by = 'join'.")
        raw["targets"]["no_people_by"] = "join"
        assert planned(raw).refusals == []


def with_a_third_unit(root: Path) -> None:
    """Every file of the trees over u1, u2 and u3, and the tables with
    u3 in them. The weights know u1 and u2."""
    units = [*UNITS, "u3"]
    for i, values in enumerate(itertools.product(*LEVELS.values())):
        write_gradient(
            root.joinpath("gradient", *values, FILENAME), 10 * i, regions=units
        )
        write_gradient(
            root.joinpath("gradient", *values, SUBTRACT), 10 * i + 1, regions=units
        )
        write_central(
            root.joinpath("central", *values, FILENAME), 10 * i + 2, regions=units
        )
        write_central(
            root.joinpath("central", *values, SUBTRACT), 10 * i + 3, regions=units
        )
    for name in ("pop", "price"):
        table = pd.read_parquet(root / f"{name}.parquet")
        third = table[table["region"] == "u2"].assign(region="u3")
        pd.concat([table, third]).to_parquet(root / f"{name}.parquet", index=False)


def without_the_second_unit(root: Path) -> None:
    """Every file of the trees over u1 alone."""
    for i, values in enumerate(itertools.product(*LEVELS.values())):
        write_gradient(
            root.joinpath("gradient", *values, FILENAME), 10 * i, regions=["u1"]
        )
        write_gradient(
            root.joinpath("gradient", *values, SUBTRACT), 10 * i + 1, regions=["u1"]
        )
        write_central(
            root.joinpath("central", *values, FILENAME), 10 * i + 2, regions=["u1"]
        )
        write_central(
            root.joinpath("central", *values, SUBTRACT), 10 * i + 3, regions=["u1"]
        )


def no_weight_in(monkeypatch, unit: str) -> None:
    """The weights as a run loads them, with every weight of ``unit``
    zero, and the area behind it, as a table holds a region of no
    area."""
    load = delta._load_hashed

    def loaded(cls, directory, stem):
        artifact, hashes = load(cls, directory, stem)
        frame = artifact.frame.copy()
        frame.loc[frame["unit_id"] == unit, ["areawt", "area_raw"]] = 0.0
        return dataclasses.replace(artifact, frame=frame), hashes

    monkeypatch.setattr(delta, "_load_hashed", loaded)


class TestTheSourcesAgainstTheWeights:
    """The policies of `apply_weights`, met by the plan, which knows
    the regions of the leaves and the sources of the weights."""

    def test_a_source_the_weights_lack_is_refused_by_the_plan(self, tmp_path):
        raw = build(tmp_path)
        with_a_third_unit(tmp_path)
        (refusal,) = planned(raw).refusals
        assert refusal.startswith("the sources of the leaves against the weights at ")
        assert refusal.endswith(
            "1 of the leaves' regions are not sources of the weights, so their values reach "
            "no target (first: ['u3']). Declare on_unmatched = \"skip\" in [policies] to "
            "leave them out, listed in the manifest."
        )

    def test_it_is_skipped_where_the_policy_says_so(self, tmp_path):
        raw = build(tmp_path)
        with_a_third_unit(tmp_path)
        raw["policies"] = {"on_unmatched": "skip"}
        assert planned(raw).refusals == []
        result = delta.run_delta(config(raw), stage="aggregate")
        values, gradients, _ = written(result)
        ours, our_gradients = by_hand(tmp_path)
        for key in ours:
            assert values[key] == pytest.approx(ours[key], rel=1e-12)
            assert gradients[key] == pytest.approx(our_gradients[key], rel=1e-12)
        assert manifest_of(tmp_path)["source_coverage"] == {
            "unmatched": [["u3"]],
            "zero_weight": [],
            "absent_from_data": [],
        }

    def test_a_source_the_leaves_lack_is_refused_by_the_plan(self, tmp_path):
        raw = build(tmp_path)
        without_the_second_unit(tmp_path)
        (refusal,) = planned(raw).refusals
        assert (
            "1 of the weights' sources are not regions of the leaves, so their targets lose "
            "what the weights gave them (first: ['u2']). Declare on_absent_from_data = "
            '"skip" in [policies]' in refusal
        )

    def test_a_source_with_no_weight_is_refused_in_a_total(self, tmp_path, monkeypatch):
        """Its value reaches no target, so the sum over the targets is
        short of it."""
        raw = build(tmp_path)
        no_weight_in(monkeypatch, "u1")
        (refusal,) = planned(raw).refusals
        assert refusal.endswith(
            "1 of the weights' sources have no weight in any of their rows, so their "
            "values reach no target and a total lacks them (first: ['u1']). Name each "
            "in [[sources.left_out]] with its reason."
        )
        raw["sources"] = {"left_out": [{"id": "u1", "why": "no weight"}]}
        assert planned(raw).refusals == []

    def test_a_table_on_disk_with_such_a_source_refuses_a_total(self, tmp_path, capsys):
        """The same refusal with nothing patched. The table is written
        with a source of no weight and the command reads it. Naming the
        source, as the refusal says to, lets the plan through."""
        raw = build(tmp_path)
        raw["weights"]["dir"] = str(
            written_weights(tmp_path / "short", "per_source", no_weight="u1")
        )
        config_path = _toml(raw, tmp_path / "delta.toml")
        assert pipeline_main([str(config_path), "--dry-run"]) == 1
        assert (
            "1 of the weights' sources have no weight in any of their rows, so "
            "their values reach no target and a total lacks them (first: ['u1']). "
            "Name each in [[sources.left_out]] with its reason."
            in capsys.readouterr().out
        )
        assert pipeline_main([str(config_path), "--stage", "aggregate"]) == 1
        assert "a total lacks them" in capsys.readouterr().out
        assert not (tmp_path / "out").exists()
        raw["sources"] = {"left_out": [{"id": "u1", "why": "no weight"}]}
        config_path = _toml(raw, tmp_path / "delta.toml")
        assert pipeline_main([str(config_path), "--dry-run"]) == 0

    def test_a_total_s_leaf_is_refused_for_it_where_no_plan_came_first(
        self, tmp_path, monkeypatch
    ):
        raw = build(tmp_path)
        no_weight_in(monkeypatch, "u1")
        outcome = leaf_alone(raw)
        assert outcome["refused"].startswith(f"leaf {LEAF}: ")
        assert "1 zero_weight source units (first 1: [['u1']])" in outcome["refused"]

    def test_a_source_with_no_weight_has_no_say_in_a_rate(self, tmp_path, monkeypatch):
        """u1 has no weight, so T1 is the mean of u2 alone, as T2 is.
        Nothing is refused and nothing is declared, and the manifest
        lists the source."""
        raw = build(tmp_path)
        raw["weights"] = {
            "dir": str(per_destination_weights(tmp_path / "rate")),
            "weight": "area",
        }
        raw["data"]["kind"] = "intensive"
        raw["step"] = []
        no_weight_in(monkeypatch, "u1")
        plan = planned(raw)
        assert plan.refusals == []
        assert any("1 with no weight" in note for note in plan.notes)
        result = delta.run_delta(config(raw), stage="aggregate")
        values, gradients, shares = written(result)
        ours, our_gradients = by_hand(
            tmp_path, shares={("T1", "u2"): 1.0, ("T2", "u2"): 1.0}, valued=False
        )
        assert sorted(values) == sorted(ours)
        for key in ours:
            assert values[key] == pytest.approx(ours[key], rel=1e-12)
            assert gradients[key] == pytest.approx(our_gradients[key], rel=1e-12)
            assert shares[key] == 1.0
        assert manifest_of(tmp_path)["source_coverage"] == {
            "unmatched": [],
            "zero_weight": [["u1"]],
            "absent_from_data": [],
        }

    def test_its_only_target_is_left_out_for_no_data(self, tmp_path):
        raw = build(tmp_path)
        without_the_second_unit(tmp_path)
        raw["policies"] = {"on_absent_from_data": "skip"}
        result = delta.run_delta(config(raw), stage="aggregate")
        values, _, shares = written(result)
        assert sorted({t for t, _ in values}) == ["T1"]
        assert all(0 < share < 1 for share in shares.values())
        (entry,) = (
            e for e in manifest_of(tmp_path)["leaves"] if e["leaf"] == LEAF.split("/")
        )
        assert entry["targets"]["left_out"] == {"no data": [["T2"]]}
        assert entry["targets"]["partial"] == 1

    def test_a_source_left_out_is_not_one_the_leaves_lack(self, tmp_path):
        """Named in the config, it is asked of neither side."""
        raw = build(tmp_path)
        raw["sources"] = {"left_out": [{"id": "u2", "why": "no price"}]}
        assert planned(raw).refusals == []


def no_people_in(root: Path, unit: str, years=YEARS) -> None:
    table = pd.read_parquet(root / "pop.parquet")
    table.loc[(table["region"] == unit) & table["year"].isin(years), "pop"] = 0.0
    table.to_parquet(root / "pop.parquet", index=False)


class TestTheRun:
    def test_a_plan_that_is_refused_is_not_run(self, tmp_path):
        raw = build(tmp_path)
        leaf_file(tmp_path, "central").unlink()
        reason = refused(raw)
        assert f"leaf {LEAF}: the central tree's file is not at" in reason
        assert not (tmp_path / "out").exists()

    def test_a_leaf_refused_stops_the_run_and_the_manifest_says_so(self, tmp_path):
        raw = build(tmp_path)
        edit(stored(tmp_path), "rebased", (YEARS.index(2021), 1), lambda v: v * 1.01)
        reason = refused(raw)
        said = manifest_of(tmp_path)
        assert said["complete"] is False
        assert said["refused"]["leaf"] == LEAF.split("/")
        # the leaf before it was written and is recorded, the refused one is not
        assert [e["leaf"][1] for e in said["leaves"]] == ["m1"]
        assert not (tmp_path / "out" / "leaves" / "delta" / "rcp85" / "m2").exists()
        # and the run says what it did not start, so that one refusal
        # is not read as the only one in the tree
        assert said["not_started"] == [["rcp85", "m3", "low", "SSP3"]]
        assert reason == (
            said["refused"]["reason"] + " The run stopped at that leaf. Of its 3 "
            "leaves: 1 aggregated and written, 1 refused, 1 not started. Nothing "
            "was read of a leaf not started, and the leaves manifest names each "
            "under not_started."
        )

    def test_a_second_leaf_refused_in_flight_is_pointed_at(self, tmp_path):
        """With every leaf in flight at once the two refused are both
        recorded. The message gives the first and says where the other
        is."""
        raw = build(tmp_path)
        raw["run"] = {"n_workers": 3}
        for gcm in ("m2", "m3"):
            edit(
                tmp_path.joinpath("gradient", "rcp85", gcm, "low", "SSP3", FILENAME),
                "rebased",
                (YEARS.index(2021), 1),
                lambda v: v * 1.01,
            )
        reason = refused(raw)
        said = manifest_of(tmp_path)
        assert said["refused"]["leaf"] == LEAF.split("/")
        assert [at["leaf"][1] for at in said["refused_too"]] == ["m3"]
        assert said["not_started"] == []
        assert reason.endswith(
            " The run stopped at that leaf. Of its 3 leaves: 1 aggregated and "
            "written, 2 refused, 0 not started. The other refusals are in the "
            "leaves manifest, under refused_too."
        )

    def test_a_run_that_stops_at_its_last_leaf_left_none_unstarted(self, tmp_path):
        raw = build(tmp_path)
        last = "rcp85/m3/low/SSP3"
        edit(
            tmp_path.joinpath("gradient", *last.split("/"), FILENAME),
            "rebased",
            (YEARS.index(2021), 1),
            lambda v: v * 1.01,
        )
        reason = refused(raw)
        said = manifest_of(tmp_path)
        assert said["refused"]["leaf"] == last.split("/")
        assert said["not_started"] == []
        assert reason == (
            said["refused"]["reason"] + " The run stopped at that leaf. Of its 3 "
            "leaves: 2 aggregated and written, 1 refused, 0 not started."
        )

    def test_a_leaf_refused_among_several_workers_stops_the_run(self, tmp_path):
        raw = build(tmp_path)
        raw["run"] = {"n_workers": 2}
        edit(stored(tmp_path), "rebased", (YEARS.index(2021), 1), lambda v: v * 1.01)
        reason = refused(raw)
        said = manifest_of(tmp_path)
        assert said["complete"] is False
        assert said["refused"]["leaf"] == LEAF.split("/")
        assert reason.startswith(said["refused"]["reason"] + " The run stopped at")
        assert LEAF.split("/") not in [e["leaf"] for e in said["leaves"]]
        # every leaf is written, refused or not started, and in one of the three
        written = [e["leaf"] for e in said["leaves"]]
        apart = written + [said["refused"]["leaf"]] + said["not_started"]
        assert sorted(apart) == sorted(
            ["rcp85", gcm, "low", "SSP3"] for gcm in LEVELS["gcm"]
        )
        assert (
            f"Of its 3 leaves: {len(written)} aggregated and written, 1 refused, "
            f"{len(said['not_started'])} not started."
        ) in reason

    def test_a_file_that_is_not_a_leaf_is_not_read_as_one(self, tmp_path):
        result = delta.run_delta(config(build(tmp_path)), stage="aggregate")
        (matrix,) = manifest_of(tmp_path)["covariances"]
        covariance = tmp_path / "out" / "leaves" / matrix["file"]
        with pytest.raises(ValueError, match="is not an aggregated delta leaf"):
            delta.read_delta_leaf(covariance)
        with pytest.raises(ValueError, match="is not a covariance of a delta run"):
            delta.read_covariance(result.leaf_paths[LEAF])
        assert delta.read_delta_leaf(result.leaf_paths[LEAF]).record == {
            "format": 1,
            "leaf": LEAF.split("/"),
            "coefficients": 4,
            "covariance": matrix["sha256"],
        }

    def test_a_folder_that_holds_a_run_of_the_stem_is_refused(self, tmp_path):
        raw = build(tmp_path)
        delta.run_delta(config(raw), stage="aggregate")
        before = manifest_of(tmp_path)
        reason = refused(raw)
        assert "already holds the leaves of a run" in reason
        assert manifest_of(tmp_path) == before

    def test_the_manifest_says_what_was_read_and_what_was_done(self, tmp_path):
        raw = build(tmp_path)
        with netCDF4.Dataset(leaf_file(tmp_path, "central"), "a") as ds:
            ds.version = "impact.2026-10-16"
        result = delta.run_delta(config(raw), stage="aggregate")
        said = manifest_of(tmp_path)
        assert said["kind"] == "delta leaves" and said["complete"] is True
        assert said["levels"] == list(LEVELS) and said["expect"] == LEVELS
        assert said["trees"]["gradient"] == raw["tree"]["gradient"]
        assert said["trees"]["central"] == raw["tree"]["central"]
        assert said["units"] == {
            "stated": "kWh/pc",
            "declared": "GJ per capita",
            "gradient_stated": False,
        }
        assert said["years"] == [2020, 2021, 2022, 2024, 2025]
        assert said["windows"] == [[2020, 2022], [2024, 2025], [2025, 2025]]
        weights = Path(raw["weights"]["dir"])
        assert said["weights"]["sha256"] == {
            "table": hashlib.sha256(
                (weights / "weights.parquet").read_bytes()
            ).hexdigest(),
            "manifest": hashlib.sha256(
                (weights / "weights.manifest.json").read_bytes()
            ).hexdigest(),
        }
        assert [(j["name"], j["sha256"]) for j in said["joins"]] == [
            (
                name,
                hashlib.sha256((tmp_path / f"{name}.parquet").read_bytes()).hexdigest(),
            )
            for name in ("pop", "price")
        ]
        assert said["steps"] == raw["step"]
        assert said["two_aggregations"] == {"relative_tolerance": 1e-10}
        assert said["variance_check"] == {"float32_roundings": 4, "of": "|g| |V| |g|"}
        (entry,) = (e for e in said["leaves"] if e["leaf"] == LEAF.split("/"))
        path = result.leaf_paths[LEAF]
        assert entry["file"] == "delta/rcp85/m2/low/SSP3.parquet"
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert entry["size"] == path.stat().st_size
        assert entry["rows"] == 6 and entry["targets"]["kept"] == 2
        central = entry["sources"]["the central tree's file"]
        assert central["path"] == str(leaf_file(tmp_path, "central"))
        assert central["version_stated"] == "impact.2026-10-16"
        assert said["versions_stated"] == {
            "gradient": {"none": 6},
            "central": {"none": 5, "impact.2026-10-16": 1},
        }
        assert central["years"] == [2018, 2026]
        gradient = entry["sources"]["the gradient tree's file"]
        assert gradient["version_stated"] is None
        assert gradient["regions_sha256"] == central["regions_sha256"]
        (matrix,) = said["covariances"]
        assert gradient["covariance_sha256"] == matrix["sha256"] == entry["covariance"]
        assert set(entry["seconds"]) == {"read", "arithmetic"}
        assert entry["two_aggregations"]["worst_relative_difference"] < 1e-12

    def test_the_covariance_is_written_once_beside_the_leaves(self, tmp_path):
        result = delta.run_delta(config(build(tmp_path)), stage="aggregate")
        (matrix,) = manifest_of(tmp_path)["covariances"]
        held = delta.read_covariance(tmp_path / "out" / "leaves" / matrix["file"])
        ours = read(stored(tmp_path), "vcv")
        assert held.dtype == np.float64 and np.array_equal(held, ours)
        assert len(result.leaf_paths) == 3


class TestTheCommandLine:
    def test_the_aggregate_stage_writes_the_leaves(self, tmp_path, capsys):
        config_path = _toml(build(tmp_path), tmp_path / "delta.toml")
        assert pipeline_main([str(config_path), "--stage", "aggregate"]) == 0
        assert "3 leaves aggregated" in capsys.readouterr().out
        assert manifest_of(tmp_path)["complete"] is True

    def test_a_refused_run_exits_1_and_says_why(self, tmp_path, capsys):
        raw = build(tmp_path)
        edit(stored(tmp_path), "rebased", (YEARS.index(2021), 1), lambda v: v * 1.01)
        config_path = _toml(raw, tmp_path / "delta.toml")
        assert pipeline_main([str(config_path), "--stage", "aggregate"]) == 1
        assert f"refused: leaf {LEAF}" in capsys.readouterr().out

    def test_the_whole_run_is_refused_by_this_version(self, tmp_path, capsys):
        config_path = _toml(build(tmp_path), tmp_path / "delta.toml")
        assert pipeline_main([str(config_path)]) == 1
        assert "--stage aggregate" in capsys.readouterr().out
        assert not (tmp_path / "out").exists()


def test_the_shares_of_the_tests_are_the_weights_own(tmp_path):
    """`by_hand` takes its shares from a constant, pinned here to the
    table the pass reads."""
    weights = pipeline_tests._weights_artifact(tmp_path, TARGETS)
    table = pd.read_parquet(weights / "weights.parquet")
    assert {(r.target_id, r.unit_id): r.areawt for r in table.itertuples()} == SHARES
