"""A NetCDF leaf whose variable has axes besides its tree levels, the
region and the time, as the agriculture valued leaves hold variable,
demand_topcode and Es_Ed at one value each. ``[data] axis_values``
names each such axis with the value every leaf holds on it, checks it
and leaves it out, and refuses an axis it does not name. Without it an
axis reaches the statistics as a column, and a leaf that holds it at
two values gets statistics of its own.

The tree has levels kumquat and zeppelin. Its leaves hold ``flavor`` as
a dimension of one value and ``tint`` as a scalar coordinate.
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

DECLARED = {"flavor": "sour", "tint": "teal"}


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _tree(
    root: Path, *, axes=True, levels=False, two=None, wrong=None, drop=None
) -> Path:
    """One NetCDF leaf per combination, region dim ``spatial_thing``.
    With ``axes`` each leaf holds ``flavor`` and ``tint``, and with
    ``levels`` its tree levels as scalar coordinates too. ``two`` gives
    one leaf a second flavor, ``wrong`` gives one leaf another tint, and
    ``drop`` leaves an axis out of every leaf."""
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
        if axes:
            if drop != "flavor":
                flavors = ["sour", "sweet"] if combo == two else ["sour"]
                ds = ds.expand_dims(flavor=flavors)
            if drop != "tint":
                ds = ds.assign_coords(tint="rose" if combo == wrong else "teal")
        if levels:
            ds = ds.assign_coords(kumquat=combo[0], zep=combo[1])
        ds.to_netcdf(leaf_dir / "damages.nc4")
    return root


def _cfg(weights_dir, tree, out, **data) -> MonteCarloPipelineConfig:
    raw = _pipeline_cfg(weights_dir, tree, out, levels=_LEVELS).model_dump()
    raw["tree"]["filename"] = "damages.nc4"
    raw["data"].update(format="netcdf", region_dim="spatial_thing", **data)
    return MonteCarloPipelineConfig.model_validate(raw)


class TestDeclared:
    def test_the_run_is_that_of_leaves_without_them(self, weights_dir, tmp_path):
        """The axes are checked and left out, so nothing of them reaches
        the statistics."""
        bare = _tree(tmp_path / "bare", axes=False)
        want = run_pipeline(_cfg(weights_dir, bare, tmp_path / "out_bare")).stats
        tree = _tree(tmp_path / "tree")
        got = run_pipeline(
            _cfg(weights_dir, tree, tmp_path / "out", axis_values=DECLARED)
        ).stats
        assert not {"flavor", "tint"} & set(got.columns)
        pd.testing.assert_frame_equal(got, want, check_exact=True)

    def test_with_level_coordinates_the_run_is_that_of_bare_leaves(
        self, weights_dir, tmp_path
    ):
        """A leaf that holds its levels as coordinates declares them in
        level_coords, and its other axes here."""
        bare = _tree(tmp_path / "bare", axes=False)
        want = run_pipeline(_cfg(weights_dir, bare, tmp_path / "out_bare")).stats
        tree = _tree(tmp_path / "tree", levels=True)
        got = run_pipeline(
            _cfg(
                weights_dir,
                tree,
                tmp_path / "out",
                axis_values=DECLARED,
                level_coords={"kumquat": "kumquat", "zeppelin": "zep"},
            )
        ).stats
        pd.testing.assert_frame_equal(got, want, check_exact=True)

    def test_a_leaf_that_holds_an_axis_at_two_values_is_refused(
        self, weights_dir, tmp_path
    ):
        """Without the declaration this leaf's second flavor gets
        statistics of its own, over that one leaf."""
        tree = _tree(tmp_path / "tree", two=("k0", "z1"))
        with pytest.raises(ValueError, match=r"k0/z1.*'flavor'.*2 values.*'sweet'"):
            run_pipeline(
                _cfg(weights_dir, tree, tmp_path / "out", axis_values=DECLARED)
            )

    def test_a_leaf_that_disagrees_is_refused_with_both_values(
        self, weights_dir, tmp_path
    ):
        tree = _tree(tmp_path / "tree", wrong=("k1", "z2"))
        with pytest.raises(ValueError, match=r"k1/z2.*'tint' holds 'rose'.*'teal'"):
            run_pipeline(
                _cfg(weights_dir, tree, tmp_path / "out", axis_values=DECLARED)
            )

    def test_an_axis_the_config_does_not_name_is_refused(self, weights_dir, tmp_path):
        """It would reach the statistics as a column."""
        tree = _tree(tmp_path / "tree")
        with pytest.raises(ValueError, match=r"'tint'.*'teal'.*axis_values"):
            run_pipeline(
                _cfg(
                    weights_dir,
                    tree,
                    tmp_path / "out",
                    axis_values={"flavor": "sour"},
                )
            )

    def test_an_empty_declaration_refuses_every_other_axis(self, weights_dir, tmp_path):
        tree = _tree(tmp_path / "tree")
        with pytest.raises(ValueError, match=r"'flavor'.*'sour'.*axis_values"):
            run_pipeline(_cfg(weights_dir, tree, tmp_path / "out", axis_values={}))

    def test_an_empty_declaration_takes_a_leaf_of_no_other_axis(
        self, weights_dir, tmp_path
    ):
        bare = _tree(tmp_path / "bare", axes=False)
        want = run_pipeline(_cfg(weights_dir, bare, tmp_path / "out_bare")).stats
        got = run_pipeline(
            _cfg(weights_dir, bare, tmp_path / "out", axis_values={})
        ).stats
        pd.testing.assert_frame_equal(got, want, check_exact=True)

    def test_a_declared_axis_the_file_lacks_is_refused(self, weights_dir, tmp_path):
        tree = _tree(tmp_path / "tree", drop="tint")
        with pytest.raises(ValueError, match=r"no coordinate 'tint'"):
            run_pipeline(
                _cfg(weights_dir, tree, tmp_path / "out", axis_values=DECLARED)
            )

    def test_both_manifests_record_the_declaration(self, weights_dir, tmp_path):
        tree = _tree(tmp_path / "tree")
        out = tmp_path / "out"
        raw = _cfg(weights_dir, tree, out, axis_values=DECLARED).model_dump()
        raw["output"]["write_leaves"] = True
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
        manifest = json.loads((out / "statistics.manifest.json").read_text())
        assert manifest["axis_values"] == DECLARED
        leaves = json.loads(
            (out / "leaves" / "statistics.leaves.manifest.json").read_text()
        )
        assert leaves["axis_values"] == DECLARED


class TestTheConfig:
    def test_it_is_for_netcdf_leaves(self, weights_dir, tmp_path):
        raw = _pipeline_cfg(
            weights_dir, tmp_path / "tree", tmp_path / "out", levels=_LEVELS
        ).model_dump()
        raw["data"]["axis_values"] = DECLARED
        with pytest.raises(ValueError, match=r"axis_values.*netcdf"):
            MonteCarloPipelineConfig.model_validate(raw)

    @pytest.mark.parametrize("axis", ["spatial_thing", "year"])
    def test_the_region_and_the_time_are_not_its_axes(
        self, weights_dir, tmp_path, axis
    ):
        with pytest.raises(ValueError, match=rf"axis_values.*'{axis}'"):
            _cfg(
                weights_dir,
                tmp_path / "tree",
                tmp_path / "out",
                axis_values={axis: "x"},
            )

    @pytest.mark.parametrize("axis", ["kumquat", "zep"])
    def test_a_coordinate_that_holds_a_level_goes_in_level_coords(
        self, weights_dir, tmp_path, axis
    ):
        with pytest.raises(ValueError, match=rf"axis_values.*'{axis}'.*level_coords"):
            _cfg(
                weights_dir,
                tmp_path / "tree",
                tmp_path / "out",
                axis_values={axis: "x"},
                level_coords={"kumquat": "kumquat", "zeppelin": "zep"},
            )
