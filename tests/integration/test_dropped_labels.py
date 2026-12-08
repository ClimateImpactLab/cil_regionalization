"""A NetCDF leaf whose region or time dimension carries a label, one
value a region or a year, as the agriculture valued leaves carry
trading_group, the market each region trades in. ``[data]
dropped_labels`` names each such coordinate to leave it out. With
``axis_values`` a label it does not name is refused, and the refusal
names this key, since a label holds no one value for ``axis_values``.

The tree has levels kumquat and zeppelin. Its leaves carry ``market``
along the region, u1 in m1 and u2 in m2, so T1, which takes u1 and half
of u2, spans two markets. Some carry ``era`` along the year as well.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd
import pytest

from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)

from .test_montecarlo_pipeline import _LEVELS, _pipeline_cfg, _weights_artifact

DROPPED = ["market"]


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _tree(
    root: Path, *, market=True, era=False, flavor=False, tint=False, levels=False
) -> Path:
    """One NetCDF leaf per combination, region dim ``spatial_thing``.
    ``market`` and ``era`` are labels along the region and the year,
    ``flavor`` an axis of one value and ``tint`` a scalar coordinate, and
    with ``levels`` the leaf carries its tree levels as coordinates."""
    xr = pytest.importorskip("xarray")
    years = [2050, 2051, 2080, 2081]
    for i, combo in enumerate(itertools.product(*_LEVELS.values())):
        leaf_dir = root.joinpath(*combo)
        leaf_dir.mkdir(parents=True, exist_ok=True)
        values = [
            [100.0 + 10.0 * i + (y - 2050) for y in years],
            [40.0 + 10.0 * i + (y - 2050) for y in years],
        ]
        coords = {"spatial_thing": ["u1", "u2"], "year": years}
        ds = xr.Dataset({"value": (["spatial_thing", "year"], values)}, coords=coords)
        if market:
            ds = ds.assign_coords(market=("spatial_thing", ["m1", "m2"]))
        if era:
            ds = ds.assign_coords(era=("year", ["e1", "e1", "e2", "e2"]))
        if flavor:
            ds = ds.expand_dims(flavor=["sour"])
        if tint:
            ds = ds.assign_coords(tint="teal")
        if levels:
            ds = ds.assign_coords(kumquat=combo[0], zep=combo[1])
        ds.to_netcdf(leaf_dir / "damages.nc4")
    return root


def _cfg(weights_dir, tree, out, **data) -> MonteCarloPipelineConfig:
    raw = _pipeline_cfg(weights_dir, tree, out, levels=_LEVELS).model_dump()
    raw["tree"]["filename"] = "damages.nc4"
    raw["data"].update(format="netcdf", region_dim="spatial_thing", **data)
    return MonteCarloPipelineConfig.model_validate(raw)


def _bare(weights_dir, tmp_path) -> pd.DataFrame:
    bare = _tree(tmp_path / "bare", market=False)
    return run_pipeline(_cfg(weights_dir, bare, tmp_path / "out_bare")).stats


class TestDeclared:
    def test_the_run_is_that_of_leaves_without_it(self, weights_dir, tmp_path):
        """T1 is one target, though its regions trade in two markets."""
        want = _bare(weights_dir, tmp_path)
        tree = _tree(tmp_path / "tree")
        got = run_pipeline(
            _cfg(weights_dir, tree, tmp_path / "out", dropped_labels=DROPPED)
        ).stats
        assert "market" not in got.columns
        pd.testing.assert_frame_equal(got, want, check_exact=True)

    def test_a_label_along_the_time_is_left_out_too(self, weights_dir, tmp_path):
        want = _bare(weights_dir, tmp_path)
        tree = _tree(tmp_path / "tree", market=False, era=True)
        got = run_pipeline(
            _cfg(weights_dir, tree, tmp_path / "out", dropped_labels=["era"])
        ).stats
        pd.testing.assert_frame_equal(got, want, check_exact=True)

    def test_with_axis_values_the_run_is_that_of_bare_leaves(
        self, weights_dir, tmp_path
    ):
        """Each kind of coordinate in its own key: the levels, the axes
        of one value and the labels."""
        want = _bare(weights_dir, tmp_path)
        tree = _tree(tmp_path / "tree", era=True, flavor=True, levels=True)
        got = run_pipeline(
            _cfg(
                weights_dir,
                tree,
                tmp_path / "out",
                level_coords={"kumquat": "kumquat", "zeppelin": "zep"},
                axis_values={"flavor": "sour"},
                dropped_labels=["market", "era"],
            )
        ).stats
        pd.testing.assert_frame_equal(got, want, check_exact=True)

    def test_with_axis_values_an_undeclared_label_is_refused_naming_this_key(
        self, weights_dir, tmp_path
    ):
        """It went red sending the reader to axis_values, where a label
        holding one value a region cannot go. Every undeclared label is
        named at once."""
        tree = _tree(tmp_path / "tree", era=True, flavor=True)
        with pytest.raises(
            ValueError,
            match=r"'market' along \('spatial_thing',\).*'era' along \('year',\)"
            r".*data\.dropped_labels",
        ):
            run_pipeline(
                _cfg(
                    weights_dir,
                    tree,
                    tmp_path / "out",
                    axis_values={"flavor": "sour"},
                )
            )

    def test_a_declared_label_the_file_lacks_is_refused(self, weights_dir, tmp_path):
        tree = _tree(tmp_path / "tree", market=False)
        with pytest.raises(ValueError, match=r"no coordinate 'market'.*dropped_labels"):
            run_pipeline(
                _cfg(weights_dir, tree, tmp_path / "out", dropped_labels=DROPPED)
            )

    @pytest.mark.parametrize(
        ("name", "built"), [("flavor", {"flavor": True}), ("tint", {"tint": True})]
    )
    def test_an_axis_of_one_value_is_not_a_label(
        self, weights_dir, tmp_path, name, built
    ):
        """A dimension of one value and a scalar coordinate are axes, so
        the refusal sends them to axis_values."""
        tree = _tree(tmp_path / "tree", market=False, **built)
        with pytest.raises(ValueError, match=rf"'{name}'.*data\.axis_values"):
            run_pipeline(
                _cfg(weights_dir, tree, tmp_path / "out", dropped_labels=[name])
            )

    def test_both_manifests_record_the_declaration(self, weights_dir, tmp_path):
        tree = _tree(tmp_path / "tree")
        out = tmp_path / "out"
        raw = _cfg(weights_dir, tree, out, dropped_labels=DROPPED).model_dump()
        raw["output"]["write_leaves"] = True
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
        manifest = json.loads((out / "statistics.manifest.json").read_text())
        assert manifest["dropped_labels"] == DROPPED
        leaves = json.loads(
            (out / "leaves" / "statistics.leaves.manifest.json").read_text()
        )
        assert leaves["dropped_labels"] == DROPPED


class TestTheConfig:
    def test_it_is_for_netcdf_leaves(self, weights_dir, tmp_path):
        raw = _pipeline_cfg(
            weights_dir, tmp_path / "tree", tmp_path / "out", levels=_LEVELS
        ).model_dump()
        raw["data"]["dropped_labels"] = DROPPED
        with pytest.raises(ValueError, match=r"dropped_labels.*netcdf"):
            MonteCarloPipelineConfig.model_validate(raw)

    @pytest.mark.parametrize("name", ["spatial_thing", "year"])
    def test_the_region_and_the_time_themselves_are_kept(
        self, weights_dir, tmp_path, name
    ):
        with pytest.raises(ValueError, match=rf"dropped_labels.*'{name}'"):
            _cfg(
                weights_dir,
                tmp_path / "tree",
                tmp_path / "out",
                dropped_labels=[name],
            )

    @pytest.mark.parametrize(
        ("name", "key"), [("zep", "level_coords"), ("flavor", "axis_values")]
    )
    def test_a_coordinate_declared_elsewhere_is_refused(
        self, weights_dir, tmp_path, name, key
    ):
        with pytest.raises(ValueError, match=rf"dropped_labels.*'{name}'.*{key}"):
            _cfg(
                weights_dir,
                tmp_path / "tree",
                tmp_path / "out",
                dropped_labels=[name],
                level_coords={"kumquat": "kumquat", "zeppelin": "zep"},
                axis_values={"flavor": "sour"},
            )
