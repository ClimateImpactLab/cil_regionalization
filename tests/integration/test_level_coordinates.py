"""A NetCDF leaf that carries its tree levels as scalar coordinates, as
the agriculture valued leaves carry batch, rcp, gcm, model and ssp.
The reader turns each into a column, and the leaf pass refuses a column
named like a tree level. These describe the proposed ``[data]
level_coords``, which names the coordinate that holds each level, checks
it against the leaf's level and leaves it out, and fail until it is
built.

The tree has levels kumquat and zeppelin. Its leaves carry ``kumquat``,
which collides with the level, and ``zep``, which holds zeppelin under
another name, as ``model`` holds the agriculture tree's iam.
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

DECLARED = {"kumquat": "kumquat", "zeppelin": "zep"}


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _tree(root: Path, *, scalars=True, wrong=None, drop=None, vector=False) -> Path:
    """One NetCDF leaf per combination, region dim ``spatial_thing``.
    With ``scalars`` each leaf carries its levels as scalar coordinates.
    ``wrong`` gives one leaf's kumquat coordinate another value, ``drop``
    leaves a coordinate out, and ``vector`` gives kumquat a dimension of
    two values in place of a scalar."""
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
        if scalars:
            kumquat = combo[0] if wrong is None or combo != wrong else "k9"
            scalar = {"kumquat": kumquat, "zep": combo[1]}
            if drop is not None:
                scalar.pop(drop)
            ds = ds.assign_coords(scalar)
            if vector:
                ds = ds.drop_vars("kumquat").expand_dims(kumquat=[combo[0], "kx"])
                ds["value"] = ds["value"].transpose("spatial_thing", "year", "kumquat")
        ds.to_netcdf(leaf_dir / "damages.nc4")
    return root


def _cfg(weights_dir, tree, out, **data) -> MonteCarloPipelineConfig:
    raw = _pipeline_cfg(weights_dir, tree, out, levels=_LEVELS).model_dump()
    raw["tree"]["filename"] = "damages.nc4"
    raw["data"].update(format="netcdf", region_dim="spatial_thing", **data)
    return MonteCarloPipelineConfig.model_validate(raw)


class TestToday:
    def test_a_level_coordinate_is_refused_with_the_way_out_named(
        self, weights_dir, tmp_path
    ):
        """The refusal stands without a declaration, and now says what
        to declare. It went red with no way out named."""
        tree = _tree(tmp_path / "tree")
        with pytest.raises(ValueError, match=r"'kumquat'.*\[data\] level_coords"):
            run_pipeline(_cfg(weights_dir, tree, tmp_path / "out"))


class TestDeclared:
    def test_the_run_is_that_of_leaves_without_them(self, weights_dir, tmp_path):
        """The coordinates are checked and left out, so nothing of them
        reaches the statistics."""
        bare = _tree(tmp_path / "bare", scalars=False)
        want = run_pipeline(_cfg(weights_dir, bare, tmp_path / "out_bare")).stats
        tree = _tree(tmp_path / "tree")
        got = run_pipeline(
            _cfg(weights_dir, tree, tmp_path / "out", level_coords=DECLARED)
        ).stats
        assert "zep" not in got.columns
        pd.testing.assert_frame_equal(got, want, check_exact=True)

    def test_a_coordinate_that_disagrees_with_its_leaf_is_refused(
        self, weights_dir, tmp_path
    ):
        """A file under k0 that says k9 is in the wrong place, or the
        tree is."""
        tree = _tree(tmp_path / "tree", wrong=("k0", "z1"))
        with pytest.raises(ValueError, match=r"k0/z1.*kumquat.*'k9'.*'k0'"):
            run_pipeline(
                _cfg(weights_dir, tree, tmp_path / "out", level_coords=DECLARED)
            )

    def test_a_declared_coordinate_the_file_lacks_is_refused(
        self, weights_dir, tmp_path
    ):
        tree = _tree(tmp_path / "tree", drop="zep")
        with pytest.raises(ValueError, match=r"no coordinate 'zep'"):
            run_pipeline(
                _cfg(weights_dir, tree, tmp_path / "out", level_coords=DECLARED)
            )

    def test_a_coordinate_of_more_than_one_value_is_refused(
        self, weights_dir, tmp_path
    ):
        """A level holds one value in a leaf, so a coordinate that holds
        two is not that level."""
        tree = _tree(tmp_path / "tree", vector=True)
        with pytest.raises(ValueError, match=r"'kumquat'.*2 values"):
            run_pipeline(
                _cfg(weights_dir, tree, tmp_path / "out", level_coords=DECLARED)
            )

    def test_both_manifests_record_the_declaration(self, weights_dir, tmp_path):
        """A run that checked the files against the tree says so wherever
        it writes a manifest. It went red with the leaves manifest
        silent."""
        tree = _tree(tmp_path / "tree")
        out = tmp_path / "out"
        raw = _cfg(weights_dir, tree, out, level_coords=DECLARED).model_dump()
        raw["output"]["write_leaves"] = True
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
        manifest = json.loads((out / "statistics.manifest.json").read_text())
        assert manifest["level_coords"] == DECLARED
        leaves = json.loads(
            (out / "leaves" / "statistics.leaves.manifest.json").read_text()
        )
        assert leaves["level_coords"] == DECLARED


class TestTheConfig:
    def test_a_key_that_is_not_a_tree_level_is_refused(self, weights_dir, tmp_path):
        with pytest.raises(ValueError, match=r"level_coords.*'mango'.*tree level"):
            _cfg(
                weights_dir,
                tmp_path / "tree",
                tmp_path / "out",
                level_coords={"mango": "m"},
            )

    def test_it_is_for_netcdf_leaves(self, weights_dir, tmp_path):
        raw = _pipeline_cfg(
            weights_dir, tmp_path / "tree", tmp_path / "out", levels=_LEVELS
        ).model_dump()
        raw["data"]["level_coords"] = DECLARED
        with pytest.raises(ValueError, match=r"level_coords.*netcdf"):
            MonteCarloPipelineConfig.model_validate(raw)
