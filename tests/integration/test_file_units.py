"""A file run that subtracts a sibling NetCDF file compares the units the
two files state before the difference, and refuses the run at a leaf
whose files state two. A run that compared units lists the units its
leaves state in both manifests, under ``units``.

The tree has levels kumquat and zeppelin, six leaves, each a
``damages.nc4`` with its ``histclim.nc4``.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import pytest

from cil_regionalization.leaves import MANIFEST_VERSION
from cil_regionalization.manifest import STATISTICS_MANIFEST_VERSION
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)

from tests import under_disk

from .test_montecarlo_pipeline import _LEVELS, _pipeline_cfg, _weights_artifact

USD = "2019 USD"


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _tree(root: Path, units=(USD, USD), at=None, there=None) -> Path:
    """Each leaf's two files, the leaf's and its histclim's, stating
    ``units``, a pair with None for no units attribute. The leaf ``at``
    states ``there`` in their place."""
    xr = pytest.importorskip("xarray")
    years = [2050, 2051, 2080, 2081]
    for i, combo in enumerate(itertools.product(*_LEVELS.values())):
        leaf_dir = root.joinpath(*combo)
        leaf_dir.mkdir(parents=True, exist_ok=True)
        stated = there if combo == at else units
        for name, base, unit in (
            ("damages.nc4", 100.0, stated[0]),
            ("histclim.nc4", 10.0, stated[1]),
        ):
            values = [
                [base + 10.0 * i + (y - 2050) for y in years],
                [base / 2 + 10.0 * i + (y - 2050) for y in years],
            ]
            ds = xr.Dataset(
                {"value": (["spatial_thing", "year"], values)},
                coords={"spatial_thing": ["u1", "u2"], "year": years},
            )
            if unit is not None:
                ds["value"].attrs["units"] = unit
            ds.to_netcdf(leaf_dir / name)
    return root


def _raw(weights_dir, tree, out, *, subtract=True, write_leaves=False) -> dict:
    raw = _pipeline_cfg(weights_dir, tree, out, levels=_LEVELS).model_dump()
    raw["tree"]["filename"] = "damages.nc4"
    if subtract:
        raw["tree"]["subtract_filename"] = "histclim.nc4"
    raw["data"].update(format="netcdf", region_dim="spatial_thing")
    raw["output"]["write_leaves"] = write_leaves
    return raw


def _run(raw: dict, **kwargs):
    return run_pipeline(MonteCarloPipelineConfig.model_validate(raw), **kwargs)


def _said(units) -> str:
    return "no unit" if units is None else repr(units)


class TestTwoUnitsAreRefused:
    @pytest.mark.parametrize(
        "there",
        [(USD, "2015 USD"), (USD, None), (None, USD)],
        ids=["two_units", "histclim_states_none", "the_leaf_states_none"],
    )
    def test_the_run_is_refused_at_the_leaf(self, weights_dir, tmp_path, there):
        """With one worker the leaves are read in plan order, so one is
        aggregated before k0/z1 and four are not read. It went red with
        the files subtracted whatever units they state."""
        tree = _tree(tmp_path / "tree", at=("k0", "z1"), there=there)
        out = tmp_path / "out"
        leaf, histclim = (
            tree / "k0" / "z1" / n for n in ("damages.nc4", "histclim.nc4")
        )
        manifest = out / "statistics.manifest.json"
        with pytest.raises(ValueError) as refused:
            _run(_raw(weights_dir, tree, out))
        assert str(refused.value) == (
            f"pipeline: the run is refused. leaf k0/z1: value is in "
            f"{_said(there[0])} in {leaf} and in {_said(there[1])} in {histclim}. "
            f"A difference needs one unit, and no setting can treat two units as "
            f"the same. Run it again once both files state the same units. Its "
            f"manifest, {manifest}, records 1 leaf aggregated, 1 refused and 4 not "
            f"read, and no statistics were written."
        )
        document = json.loads(manifest.read_text())
        assert document["refused"] == {
            "leaf": ["k0", "z1"],
            "refusal": 34,
            "variable": "value",
            "file": under_disk(leaf),
            "units": there[0],
            "subtract_file": under_disk(histclim),
            "subtract_units": there[1],
        }
        assert document["statistics"] is None
        assert "units" not in document
        assert not (out / "statistics.parquet").exists()

    def test_a_reduce_over_its_leaves_says_why_and_which_stage_to_run(
        self, weights_dir, tmp_path
    ):
        """The refusal as recorded, then that the run is aggregated again,
        since only stage aggregate writes the leaves manifest and a reduce
        run again meets the same record. Not that the member be left out,
        which would drop values that may be right. It went red with the
        stage left unnamed."""
        tree = _tree(tmp_path / "tree", at=("k0", "z1"), there=(USD, None))
        out = tmp_path / "out"
        raw = _raw(weights_dir, tree, out, write_leaves=True)
        with pytest.raises(ValueError, match="the run is refused"):
            _run(raw, stage="aggregate")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0}}
        leaves = out / "leaves" / "statistics.leaves.manifest.json"
        leaf, histclim = (
            tree / "k0" / "z1" / n for n in ("damages.nc4", "histclim.nc4")
        )
        with pytest.raises(ValueError) as refused:
            _run(raw, stage="reduce")
        assert str(refused.value) == (
            f"the leaves manifest {leaves} records a run refused at a leaf. leaf "
            f"k0/z1: value is in '{USD}' in {leaf} and in no unit in {histclim}. A "
            f"difference needs one unit, and no setting can treat two units as the "
            f"same. Run it again once both files state the same units. Its leaves "
            f"are not all there, so they are not reduced. The leaves manifest is "
            f"written only by the aggregate. Once both files state the same units, "
            f"aggregate the run again and then reduce it."
        )


class TestTheUnitsAreRecorded:
    @pytest.mark.parametrize(
        "units, listed",
        [((USD, USD), [USD]), ((None, None), [None])],
        ids=["stated", "stated_by_neither"],
    )
    def test_both_manifests_list_the_units_the_leaves_state(
        self, weights_dir, tmp_path, units, listed
    ):
        """At stage "all", in the leaves manifest and in the statistics
        manifest, and in a reduce from the leaves. It went red with no
        units recorded."""
        tree = _tree(tmp_path / "tree", units=units)
        out = tmp_path / "out"
        raw = _raw(weights_dir, tree, out, write_leaves=True)
        _run(raw)
        raw["output"].update(stem="again", leaves_stem="statistics")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0}}
        _run(raw, stage="reduce")
        # what the two documents hold changed, so each version moved
        for name, version in (
            ("leaves/statistics.leaves.manifest.json", MANIFEST_VERSION),
            ("statistics.manifest.json", STATISTICS_MANIFEST_VERSION),
            ("again.manifest.json", STATISTICS_MANIFEST_VERSION),
        ):
            document = json.loads((out / name).read_text())
            assert document["units"] == {"value": listed}, name
            assert document["manifest_version"] == version == 3, name

    def test_a_run_without_leaves_lists_them_in_its_statistics_manifest(
        self, weights_dir, tmp_path
    ):
        out = tmp_path / "out"
        _run(_raw(weights_dir, _tree(tmp_path / "tree"), out))
        document = json.loads((out / "statistics.manifest.json").read_text())
        assert document["units"] == {"value": [USD]}
        assert all("units" not in entry for entry in document["leaves"])

    def test_leaves_whose_files_agree_and_differ_from_each_other_list_both(
        self, weights_dir, tmp_path
    ):
        """Pooled as they are, and shown. Comparing one leaf's unit with
        another's is an item of its own."""
        tree = _tree(tmp_path / "tree", at=("k1", "z2"), there=("EUR", "EUR"))
        out = tmp_path / "out"
        _run(_raw(weights_dir, tree, out))
        document = json.loads((out / "statistics.manifest.json").read_text())
        assert document["units"] == {"value": [USD, "EUR"]}

    @pytest.mark.parametrize("subtract", [False, True], ids=["netcdf", "parquet"])
    def test_a_run_that_compares_no_units_writes_no_key(
        self, weights_dir, tmp_path, subtract
    ):
        """A NetCDF run that subtracts nothing, and a parquet run that
        subtracts, whose files hold no units. The absent key means that
        nothing was compared."""
        out = tmp_path / "out"
        if subtract:
            from .test_montecarlo_pipeline import _build_tree

            tree = tmp_path / "tree"
            _build_tree(tree, _LEVELS)
            _build_tree(tree, _LEVELS, filename="histclim.parquet")
            raw = _pipeline_cfg(weights_dir, tree, out, levels=_LEVELS).model_dump()
            raw["tree"]["subtract_filename"] = "histclim.parquet"
        else:
            raw = _raw(weights_dir, _tree(tmp_path / "tree"), out, subtract=False)
        raw["output"]["write_leaves"] = True
        _run(raw)
        for name in (
            "leaves/statistics.leaves.manifest.json",
            "statistics.manifest.json",
        ):
            assert "units" not in json.loads((out / name).read_text()), name


def test_the_message_names_the_variable_as_the_config_does(weights_dir, tmp_path):
    """value_col is what the message calls the variable."""
    xr = pytest.importorskip("xarray")
    tree = _tree(tmp_path / "tree", at=("k0", "z0"), there=(USD, "EUR"))
    for path in tree.rglob("*.nc4"):
        ds = xr.load_dataset(path).rename({"value": "rebased"})
        ds.to_netcdf(path)
    raw = _raw(weights_dir, tree, tmp_path / "out")
    raw["data"]["value_col"] = "rebased"
    with pytest.raises(ValueError, match=re.escape(f"rebased is in '{USD}' in ")):
        _run(raw)
