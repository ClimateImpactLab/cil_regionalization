"""A run over zarr stores, ``data.format = "zarr"``, in which a leaf is a
selection in a store. The stores are written byte by byte at zarr
format 2, so zarr 2 and zarr 3 read the same files.

A store of the tests holds the levels rcp, gcm and model as dimensions,
with the region and the year, and two variables, deaths and the
histclim deaths taken off them. The tree's levels are batch, which picks
the store, and rcp, gcm and iam, which select in it, iam along the
coordinate model."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.pipelines import montecarlo
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests.conftest import needs

from .test_montecarlo_pipeline import _weights_artifact
from .zarr_stores import write_store
from tests import ROOTS

pytestmark = needs("xarray", "zarr")

SOURCE_VERSION = "units-v1"
LEVELS = ["batch", "rcp", "gcm", "iam"]
MODELS = ["IIASA GDP", "OECD Env-Growth"]
REGIONS = ["u1", "u2"]
YEARS = [2050, 2051, 2080, 2081]
DIMS = ["rcp", "gcm", "model", "region", "year"]


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _dataset(
    batch: int,
    *,
    rcps=("rcp45", "rcp85"),
    gcms=("g0", "g1", "g2"),
    models=MODELS,
    regions=REGIONS,
    years=YEARS,
    year_dtype="int64",
):
    """The two variables of store ``batch``, each cell's value taken
    from its place, so every member differs."""
    import xarray as xr

    shape = (len(rcps), len(gcms), len(models), len(regions), len(years))
    place = np.arange(np.prod(shape), dtype="float64").reshape(shape)
    deaths = 1000.0 * (batch + 1) + 10.0 * place
    return xr.Dataset(
        {
            "deaths": (DIMS, deaths, {"units": "2019 USD"}),
            "histclim_deaths": (DIMS, 0.25 * deaths + 1.0, {"units": "2019 USD"}),
        },
        coords={
            "rcp": list(rcps),
            "gcm": list(gcms),
            "model": list(models),
            "region": list(regions),
            "year": np.array(years, dtype=year_dtype),
        },
    )


def _tiny(**edit):
    """A store for a metadata check, one element along every dimension."""
    return _dataset(
        0,
        rcps=("rcp85",),
        gcms=("g0",),
        models=("IIASA GDP",),
        regions=("u1",),
        years=(2050,),
        **edit,
    )


def _raw(weights_dir, root, out, *, expect=None, windows=None, **data) -> dict:
    expect = expect or {
        "batch": ["batch0"],
        "rcp": ["rcp45", "rcp85"],
        "gcm": ["g0", "g1", "g2"],
        "iam": MODELS,
    }
    return {
        "weights": {"dir": str(weights_dir), "weight": "area"},
        "roots": ROOTS,
        "tree": {
            "root": str(root),
            "levels": LEVELS,
            "store": "damages_{batch}.zarr",
            "expect": expect,
        },
        "data": {
            "format": "zarr",
            "region_dim": "region",
            "value_col": "deaths",
            "subtract_col": "histclim_deaths",
            "kind": "extensive",
            "version": SOURCE_VERSION,
            "level_coords": {"iam": "model"},
            **data,
        },
        "stats": {
            "sample_dims": ["batch", "gcm"],
            "model_dims": ["gcm"],
            "time_col": "year",
            "quantile_method": "linear",
            "summation": "fast",
            "time_reduction": "window_mean",
            "windows": windows or [[2050, 2051], [2080, 2081]],
            "quantiles": [0.05, 0.95],
        },
        "output": {"dir": str(out), "write_leaves": True},
    }


def _cfg(*args, **kwargs) -> MonteCarloPipelineConfig:
    return MonteCarloPipelineConfig.model_validate(_raw(*args, **kwargs))


def _leaf_frames(out: Path, name: str) -> dict:
    """Each leaf file under ``out``, by its level values."""
    leaves = out / "leaves"
    return {
        path.parent.relative_to(leaves).parts: pd.read_parquet(path)
        for path in sorted(leaves.rglob(f"{name}.aggregated.parquet"))
    }


def _leaves_manifest(out: Path) -> dict:
    return json.loads((out / "leaves" / "statistics.leaves.manifest.json").read_text())


def _manifest(out: Path) -> dict:
    return json.loads((out / "statistics.manifest.json").read_text())


@needs("netCDF4")
def test_a_store_leaf_is_the_netcdf_leaf_of_its_selection(weights_dir, tmp_path):
    """The same values, once in a store and once as one NetCDF file a
    member with its histclim sibling, give the same leaf files and the
    same statistics. A NaN cell in each variable goes through both."""
    ds = _dataset(0)
    ds["deaths"][1, 1, 1, 1, 1] = np.nan
    ds["histclim_deaths"][0, 2, 0, 0, 3] = np.nan
    stores = tmp_path / "stores"
    write_store(stores / "damages_batch0.zarr", ds)
    files = tmp_path / "files"
    for rcp, gcm, model in itertools.product(ds.rcp.values, ds.gcm.values, MODELS):
        leaf = files / "batch0" / rcp / gcm / model
        leaf.mkdir(parents=True)
        member = ds.sel(rcp=rcp, gcm=gcm, model=model, drop=True)
        member[["deaths"]].to_netcdf(leaf / "damages.nc4")
        member[["histclim_deaths"]].rename(histclim_deaths="deaths").to_netcdf(
            leaf / "histclim.nc4"
        )
    raw = _raw(weights_dir, files, tmp_path / "out_files")
    raw["tree"].pop("store")
    raw["tree"].update(filename="damages.nc4", subtract_filename="histclim.nc4")
    raw["data"] = {
        k: v
        for k, v in raw["data"].items()
        if k not in ("subtract_col", "level_coords")
    }
    raw["data"]["format"] = "netcdf"
    want = run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
    got = run_pipeline(_cfg(weights_dir, stores, tmp_path / "out_stores"))

    pd.testing.assert_frame_equal(got.stats, want.stats, check_exact=True)
    by_file = _leaf_frames(tmp_path / "out_files", "damages")
    by_store = _leaf_frames(tmp_path / "out_stores", "deaths")
    assert list(by_store) == list(by_file) and len(by_file) == 12
    for leaf, frame in by_file.items():
        pd.testing.assert_frame_equal(by_store[leaf], frame, check_exact=True)


def test_a_store_level_held_as_a_dimension_changes_no_leaf(weights_dir, tmp_path):
    """A store of one batch that holds batch as a dimension of length
    one, among its other dimensions, with its own value "0" where its
    file is named batch0, gives the leaves and the statistics of the
    same store without that dimension. The level is then "0", written
    in the file's name around the braces."""
    plain = tmp_path / "plain"
    write_store(plain / "damages_batch0.zarr", _dataset(0))
    want = run_pipeline(_cfg(weights_dir, plain, tmp_path / "out_plain"))

    held = tmp_path / "held"
    ds = _dataset(0).expand_dims(batch=["0"]).transpose("rcp", "batch", ...)
    assert ds["deaths"].dims[1] == "batch" and ds.sizes["batch"] == 1
    write_store(held / "damages_batch0.zarr", ds)
    raw = _raw(
        weights_dir,
        held,
        tmp_path / "out_held",
        expect={
            "batch": ["0"],
            "rcp": ["rcp45", "rcp85"],
            "gcm": ["g0", "g1", "g2"],
            "iam": MODELS,
        },
        level_coords={"iam": "model", "batch": "batch"},
    )
    raw["tree"]["store"] = "damages_batch{batch}.zarr"
    got = run_pipeline(MonteCarloPipelineConfig.model_validate(raw))

    pd.testing.assert_frame_equal(got.stats, want.stats, check_exact=True)
    by_plain = _leaf_frames(tmp_path / "out_plain", "deaths")
    by_held = _leaf_frames(tmp_path / "out_held", "deaths")
    assert len(by_plain) == 12
    assert [leaf[1:] for leaf in by_held] == [leaf[1:] for leaf in by_plain]
    assert {leaf[0] for leaf in by_held} == {"0"}
    for leaf, frame in by_plain.items():
        assert "batch" not in by_held[("0", *leaf[1:])].columns
        pd.testing.assert_frame_equal(
            by_held[("0", *leaf[1:])], frame, check_exact=True
        )


def _with_costs(ds):
    """``ds`` with a third variable, the costs, in the same unit."""
    return ds.assign(costs=(0.125 * ds["deaths"] + 3.0).assign_attrs(units="2019 USD"))


def test_an_added_variable_is_in_the_value_before_the_difference(weights_dir, tmp_path):
    """data.add_col adds a variable of the store to the value, cell for
    cell. The leaves and the statistics are those of a store whose value
    holds the sum already, and a cell either has no value in has none."""
    ds = _with_costs(_dataset(0))
    ds["deaths"][1, 1, 1, 1, 1] = np.nan
    ds["costs"][0, 2, 0, 0, 3] = np.nan
    added = tmp_path / "added"
    write_store(added / "damages_batch0.zarr", ds)
    got = run_pipeline(
        _cfg(weights_dir, added, tmp_path / "out_added", add_col="costs")
    )

    summed = tmp_path / "summed"
    write_store(
        summed / "damages_batch0.zarr",
        ds.assign(deaths=(ds["deaths"] + ds["costs"]).assign_attrs(units="2019 USD")),
    )
    want = run_pipeline(_cfg(weights_dir, summed, tmp_path / "out_summed"))
    plain = run_pipeline(_cfg(weights_dir, added, tmp_path / "out_plain"))

    pd.testing.assert_frame_equal(got.stats, want.stats, check_exact=True)
    assert not got.stats.equals(plain.stats)
    by_added = _leaf_frames(tmp_path / "out_added", "deaths")
    by_summed = _leaf_frames(tmp_path / "out_summed", "deaths")
    assert list(by_added) == list(by_summed) and len(by_added) == 12
    for leaf, frame in by_summed.items():
        pd.testing.assert_frame_equal(by_added[leaf], frame, check_exact=True)
    manifest = _manifest(tmp_path / "out_added")
    assert manifest["add_col"] == "costs"
    assert manifest["stores"][0]["units"]["costs"] == "2019 USD"
    assert "add_col" not in _manifest(tmp_path / "out_plain")


def test_an_added_variable_tells_two_sets_of_leaves_apart(weights_dir, tmp_path):
    """A reduce reads the leaves of the run that wrote them. One that
    adds a variable the aggregation did not is another run."""
    root = tmp_path / "stores"
    write_store(root / "damages_batch0.zarr", _with_costs(_dataset(0)))
    out = tmp_path / "out"
    run_pipeline(_cfg(weights_dir, root, out), stage="aggregate")
    with pytest.raises(ValueError, match="add_col"):
        run_pipeline(_cfg(weights_dir, root, out, add_col="costs"), stage="reduce")


def _chunked(weights_dir, tmp_path, gcm_chunk: int, n_workers: int = 1):
    """A run over one store of ten gcms, chunked ``gcm_chunk`` along gcm."""
    gcms = tuple(f"g{i}" for i in range(10))
    ds = _dataset(0, rcps=("rcp85",), gcms=gcms)
    chunks = (1, gcm_chunk, 1, 2, 4)
    root = tmp_path / f"stores_{gcm_chunk}"
    write_store(
        root / "damages_batch0.zarr",
        ds,
        chunks={"deaths": chunks, "histclim_deaths": chunks},
    )
    out = tmp_path / f"out_{gcm_chunk}_{n_workers}"
    raw = _raw(
        weights_dir,
        root,
        out,
        expect={
            "batch": ["batch0"],
            "rcp": ["rcp85"],
            "gcm": list(gcms),
            "iam": MODELS,
        },
    )
    raw["run"] = {"n_workers": n_workers}
    return run_pipeline(MonteCarloPipelineConfig.model_validate(raw)), out


def test_the_grouping_changes_no_number(weights_dir, tmp_path):
    """Chunked five along gcm, a task reads five leaves, and chunked one,
    a task reads one. The leaf files and the statistics are the same, and
    each leaf's entry says how many leaves its task held."""
    five, out_five = _chunked(weights_dir, tmp_path, 5)
    one, out_one = _chunked(weights_dir, tmp_path, 1)
    pd.testing.assert_frame_equal(five.stats, one.stats, check_exact=True)
    by_five, by_one = _leaf_frames(out_five, "deaths"), _leaf_frames(out_one, "deaths")
    assert list(by_five) == list(by_one) and len(by_one) == 20
    for leaf, frame in by_one.items():
        pd.testing.assert_frame_equal(by_five[leaf], frame, check_exact=True)
    assert {e["task_leaves"] for e in _leaves_manifest(out_five)["leaves"]} == {5}
    assert {e["task_leaves"] for e in _leaves_manifest(out_one)["leaves"]} == {1}


def test_tasks_of_five_on_two_workers_write_the_same_leaves(weights_dir, tmp_path):
    """The workers take a task of five leaves each and hand back five
    outcomes, which the run records leaf by leaf."""
    _, out_pool = _chunked(weights_dir, tmp_path, 5, n_workers=2)
    _, out_one = _chunked(weights_dir, tmp_path, 1)
    by_pool, by_one = _leaf_frames(out_pool, "deaths"), _leaf_frames(out_one, "deaths")
    assert list(by_pool) == list(by_one)
    for leaf, frame in by_one.items():
        pd.testing.assert_frame_equal(by_pool[leaf], frame, check_exact=True)
    entries = _leaves_manifest(out_pool)["leaves"]
    assert [e["leaf"][2] for e in entries] == [
        f"g{i}" for i in range(10) for _ in MODELS
    ]


DS_STORE = b"\x00\x00\x00\x01Bud1"


@pytest.mark.filterwarnings("error")
def test_an_object_outside_the_hierarchy_is_recorded_once(
    weights_dir, tmp_path, capsys
):
    """A .DS_Store at a store's root is neither refused nor warned about.
    Both manifests name it for each store, and the run says it once."""
    root = tmp_path / "stores"
    for batch in (0, 1):
        write_store(
            root / f"damages_batch{batch}.zarr",
            _dataset(batch),
            outside={".DS_Store": DS_STORE},
        )
    out = tmp_path / "out"
    raw = _raw(weights_dir, root, out)
    raw["tree"]["expect"]["batch"] = ["batch0", "batch1"]
    # the library's own warning that the models count the same
    raw["stats"].pop("model_dims")
    cfg = MonteCarloPipelineConfig.model_validate(raw)
    plan = run_pipeline(cfg, dry_run=True)
    line = (
        "objects outside the zarr hierarchy: '.DS_Store' at the root of 2 of 2 stores"
    )
    assert line in plan.summary()
    capsys.readouterr()
    run_pipeline(cfg)
    assert capsys.readouterr().out.count(line) == 1
    for document in (_leaves_manifest(out), _manifest(out)):
        assert [s["outside_hierarchy"] for s in document["stores"]] == [
            [".DS_Store"],
            [".DS_Store"],
        ]


def test_both_manifests_record_each_store(weights_dir, tmp_path):
    """The record is the store's own metadata, never its consolidated
    copy, which here is stale and says another unit."""
    import zarr

    ds = _dataset(0)
    chunks = {"deaths": (1, 3, 1, 1, 4), "histclim_deaths": (2, 1, 1, 2, 2)}
    store = write_store(tmp_path / "stores" / "damages_batch0.zarr", ds, chunks=chunks)
    stale = {
        "metadata": {"deaths/.zattrs": {"units": "1999 USD"}},
        "zarr_consolidated_format": 1,
    }
    (store / ".zmetadata").write_text(json.dumps(stale))
    out = tmp_path / "out"
    run_pipeline(_cfg(weights_dir, tmp_path / "stores", out))
    want = {
        "store": "damages_batch0.zarr",
        "zarr_format": 2,
        "zarr_python": zarr.__version__,
        "consolidated_metadata": True,
        "chunks": {
            "deaths": dict(zip(DIMS, [1, 3, 1, 1, 4])),
            "histclim_deaths": dict(zip(DIMS, [2, 1, 1, 2, 2])),
        },
        "units": {"deaths": "2019 USD", "histclim_deaths": "2019 USD"},
        "dims": {"deaths": DIMS, "histclim_deaths": DIMS},
        "years": YEARS,
        "outside_hierarchy": [],
    }
    assert _leaves_manifest(out)["stores"] == [want]
    assert _manifest(out)["stores"] == [want]


def test_a_reduce_records_the_stores_its_leaves_were_read_from(weights_dir, tmp_path):
    root, out = tmp_path / "stores", tmp_path / "out"
    write_store(root / "damages_batch0.zarr", _dataset(0))
    raw = _raw(weights_dir, root, out)
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
    raw["output"]["stem"] = "reduced"
    raw["output"]["leaves_stem"] = "statistics"
    raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="reduce")
    reduced = json.loads((out / "reduced.manifest.json").read_text())
    assert reduced["stores"] == _leaves_manifest(out)["stores"]


def test_a_failed_read_is_each_leaf_of_its_task(weights_dir, tmp_path):
    """A chunk that does not decode fails the task that reads it, and
    each of its three leaves has that error as its own outcome."""
    ds = _dataset(0, rcps=("rcp85",))
    root = tmp_path / "stores"
    store = write_store(
        root / "damages_batch0.zarr",
        ds,
        chunks={"deaths": (1, 3, 1, 2, 4), "histclim_deaths": (1, 3, 1, 2, 4)},
    )
    (store / "deaths" / "0.0.0.0.0").write_bytes(b"\x00" * 7)
    raw = _raw(weights_dir, root, tmp_path / "out")
    raw["tree"]["expect"]["rcp"] = ["rcp85"]
    with pytest.raises(ValueError) as error:
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
    message = str(error.value)
    assert "3 of 6 leaves succeeded and 3 failed with 1 distinct errors" in message
    assert (
        "3 leaves (first batch0/rcp85/g0/IIASA GDP): read of gcm chunk "
        "('g0', 'g1', 'g2') of damages_batch0.zarr failed:" in message
    )


def test_the_stop_on_differing_columns_counts_leaves(weights_dir, tmp_path):
    """The second store holds its years as int32, so its leaves differ in
    columns from the first store's. The run stops at the first of them,
    the fifth of eight leaves, in tasks of two."""
    root = tmp_path / "stores"
    chunks = {"deaths": (1, 2, 1, 2, 4), "histclim_deaths": (1, 2, 1, 2, 4)}
    for batch, year_dtype in ((0, "int64"), (1, "int32")):
        write_store(
            root / f"damages_batch{batch}.zarr",
            _dataset(batch, rcps=("rcp85",), gcms=("g0", "g1"), year_dtype=year_dtype),
            chunks=chunks,
        )
    raw = _raw(
        weights_dir,
        root,
        tmp_path / "out",
        expect={
            "batch": ["batch0", "batch1"],
            "rcp": ["rcp85"],
            "gcm": ["g0", "g1"],
            "iam": MODELS,
        },
    )
    with pytest.raises(ValueError, match=r"The run stopped after 5 of 8 leaves"):
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw))


class TestConfig:
    """Refused at config load, before anything is read."""

    def _refused(self, weights_dir, tmp_path, match, tree=None, **data):
        raw = _raw(weights_dir, tmp_path, tmp_path / "out", **data)
        raw["tree"].update(tree or {})
        raw["tree"] = {k: v for k, v in raw["tree"].items() if v is not None}
        raw["data"] = {k: v for k, v in raw["data"].items() if v is not None}
        with pytest.raises(ValueError, match=match):
            MonteCarloPipelineConfig.model_validate(raw)

    def test_1_subtract_col_outside_zarr(self, weights_dir, tmp_path):
        self._refused(
            weights_dir,
            tmp_path,
            r"data.subtract_col names a variable of the same store, and is only "
            r"meaningful for data.format='zarr'. A file run subtracts a sibling "
            r"file, named in tree.subtract_filename.",
            tree={"store": None, "filename": "damages.nc4"},
            format="netcdf",
            level_coords=None,
        )

    def test_2_subtract_filename_under_zarr(self, weights_dir, tmp_path):
        self._refused(
            weights_dir,
            tmp_path,
            r"data.format='zarr' subtracts a variable of the same store, named in "
            r"data.subtract_col, and tree.subtract_filename names a sibling file.",
            tree={"subtract_filename": "histclim.nc4"},
        )

    def test_3_subtract_col_equal_to_value_col(self, weights_dir, tmp_path):
        self._refused(
            weights_dir,
            tmp_path,
            r"data.subtract_col equals data.value_col. Subtracting a variable "
            r"from itself gives zero everywhere.",
            subtract_col="deaths",
        )

    def test_3_add_col_outside_zarr(self, weights_dir, tmp_path):
        raw = _raw(weights_dir, tmp_path, tmp_path / "out", add_col="costs")
        raw["tree"].pop("store")
        raw["tree"]["filename"] = "damages.nc4"
        raw["data"].pop("subtract_col")
        raw["data"]["format"] = "netcdf"
        with pytest.raises(ValueError) as error:
            MonteCarloPipelineConfig.model_validate(raw)
        assert (
            "data.add_col names a variable of the same store, and is only "
            "meaningful for data.format='zarr'. A file run adds a joined column "
            "with a step." in str(error.value)
        )

    @pytest.mark.parametrize(
        ("name", "key"),
        [("deaths", "data.value_col"), ("histclim_deaths", "data.subtract_col")],
    )
    def test_3_add_col_equal_to_another_variable(
        self, weights_dir, tmp_path, name, key
    ):
        with pytest.raises(ValueError) as error:
            _cfg(weights_dir, tmp_path, tmp_path / "out", add_col=name)
        assert (
            f"data.add_col equals {key}. Adding a variable to itself doubles it, "
            f"and adding the one that is taken off leaves the value as it was."
            in str(error.value)
        )

    def test_4_a_name_in_braces_that_is_not_a_level(self, weights_dir, tmp_path):
        self._refused(
            weights_dir,
            tmp_path,
            r"tree.store names 'btch' in braces, which is not one of tree.levels "
            r"\(\['batch', 'rcp', 'gcm', 'iam'\]\).",
            tree={"store": "damages_{btch}.zarr"},
        )

    def test_5_no_region_dimension(self, weights_dir, tmp_path):
        self._refused(
            weights_dir,
            tmp_path,
            r"data.format='zarr' requires data.region_dim, the store's region "
            r"dimension.",
            region_dim=None,
        )

    def test_21_a_store_run_names_no_file(self, weights_dir, tmp_path):
        self._refused(
            weights_dir,
            tmp_path,
            r"data.format='zarr' reads the store tree.store names. "
            r"tree.filename names a file, and a store run has none.",
            tree={"filename": "damages.nc4"},
        )

    def test_21_a_file_run_names_no_store(self, weights_dir, tmp_path):
        self._refused(
            weights_dir,
            tmp_path,
            r"tree.store names a zarr store, which only data.format='zarr' "
            r"reads. A file run names its file in tree.filename.",
            tree={"filename": "damages.nc4"},
            format="netcdf",
            subtract_col=None,
            level_coords=None,
        )

    def test_a_store_run_needs_weights(self, weights_dir, tmp_path):
        """A gap, not a rule. The refusal says so."""
        raw = _raw(weights_dir, tmp_path, tmp_path / "out")
        raw.pop("weights")
        with pytest.raises(
            ValueError,
            match=r"data.format = 'zarr' needs \[weights\]. A store run without "
            r"weights has no name for its leaf files yet, so it is refused.",
        ):
            MonteCarloPipelineConfig.model_validate(raw)


def test_23_the_zarr_extra_absent(weights_dir, tmp_path, monkeypatch):
    """Refused before the tree is walked, the dry run included."""
    monkeypatch.setitem(sys.modules, "zarr", None)
    with pytest.raises(
        ImportError,
        match=r"data.format = 'zarr' needs xarray and zarr, which the \[zarr\] extra "
        r"installs and this environment does not have. Install "
        r"cil_regionalization\[zarr\] before the run.",
    ):
        run_pipeline(_cfg(weights_dir, tmp_path, tmp_path / "out"), dry_run=True)


def _one_store(weights_dir, tmp_path, ds=None, *, windows=None, **data):
    """The dry run of a run over one store of one member."""
    root = tmp_path / "stores"
    if ds is not None:
        write_store(root / "damages_batch0.zarr", ds)
    cfg = _cfg(
        weights_dir,
        root,
        tmp_path / "out",
        expect={
            "batch": ["batch0"],
            "rcp": ["rcp85"],
            "gcm": ["g0"],
            "iam": ["IIASA GDP"],
        },
        windows=windows or [[2050, 2050]],
        **data,
    )
    return cfg, run_pipeline(cfg, dry_run=True)


def test_a_store_of_one_member_passes(weights_dir, tmp_path):
    """The metadata fixtures below each change this one store."""
    _, plan = _one_store(weights_dir, tmp_path, _tiny())
    assert plan.refusals == () and plan.missing == []


def _refusal(plan) -> str:
    assert len(plan.refusals) >= 1, plan.summary()
    return "\n".join(plan.refusals)


class TestDryRun:
    """Each store is checked against the declaration once, before any
    leaf is read."""

    def test_6_store_absent(self, weights_dir, tmp_path):
        root = tmp_path / "stores"
        write_store(root / "damages_batch0.zarr", _tiny())
        cfg = _cfg(
            weights_dir,
            root,
            tmp_path / "out",
            expect={
                "batch": ["batch0", "batch1"],
                "rcp": ["rcp85"],
                "gcm": ["g0"],
                "iam": ["IIASA GDP"],
            },
            windows=[[2050, 2050]],
        )
        plan = run_pipeline(cfg, dry_run=True)
        assert [leaf.values[0] for leaf in plan.missing] == ["batch1"]
        assert (
            "store damages_batch1.zarr is not there (tree.store with "
            "batch='batch1'), so 1 declared leaf is missing" in plan.summary()
        )
        with pytest.raises(ValueError, match=r"1 of 2 declared leaves are missing"):
            run_pipeline(cfg)

    def test_7_an_hdf5_file(self, weights_dir, tmp_path):
        """Said from its bytes, not its name."""
        xr = pytest.importorskip("xarray")
        pytest.importorskip("netCDF4")
        root = tmp_path / "stores"
        root.mkdir()
        xr.Dataset({"x": ("a", [1.0])}).to_netcdf(
            root / "damages_batch0.zarr", engine="netcdf4"
        )
        _, plan = _one_store(weights_dir, tmp_path)
        assert (
            "store damages_batch0.zarr is a file beginning b'\\x89HDF\\r\\n\\x1a\\n', "
            "an HDF5 file such as NetCDF-4. data.format='zarr' reads a zarr store, "
            "a folder holding zarr.json or .zgroup." in _refusal(plan)
        )

    def test_7_a_folder_with_no_metadata(self, weights_dir, tmp_path):
        (tmp_path / "stores" / "damages_batch0.zarr").mkdir(parents=True)
        _, plan = _one_store(weights_dir, tmp_path)
        assert (
            "store damages_batch0.zarr is a folder with no zarr.json or .zgroup."
            in _refusal(plan)
        )

    def test_7_a_store_that_does_not_open(self, weights_dir, tmp_path):
        store = write_store(tmp_path / "stores" / "damages_batch0.zarr", _tiny())
        (store / "deaths" / ".zarray").write_text("{")
        _, plan = _one_store(weights_dir, tmp_path)
        assert "store damages_batch0.zarr does not open as zarr: " in _refusal(plan)

    def test_7_format_3_where_zarr_reads_format_2_only(self, weights_dir, tmp_path):
        import zarr

        if not zarr.__version__.startswith("2."):
            pytest.skip("zarr 3 reads format 3")
        store = tmp_path / "stores" / "damages_batch0.zarr"
        store.mkdir(parents=True)
        (store / "zarr.json").write_text(
            json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}})
        )
        _, plan = _one_store(weights_dir, tmp_path)
        assert (
            f"store damages_batch0.zarr is zarr format 3, which zarr "
            f"{zarr.__version__} does not read. zarr 3 reads it, and needs "
            f"Python 3.11 or later." in _refusal(plan)
        )

    def test_8_a_declared_value_not_in_its_coordinate(self, weights_dir, tmp_path):
        root = tmp_path / "stores"
        write_store(root / "damages_batch0.zarr", _tiny())
        cfg = _cfg(
            weights_dir,
            root,
            tmp_path / "out",
            expect={
                "batch": ["batch0"],
                "rcp": ["rcp85"],
                "gcm": ["g0", "CCSM-4"],
                "iam": ["IIASA GDP", "low"],
            },
            windows=[[2050, 2050]],
        )
        plan = run_pipeline(cfg, dry_run=True)
        assert len(plan.missing) == 3
        summary = plan.summary()
        assert "MISSING 3 declared leaves:" in summary
        assert (
            "store damages_batch0.zarr has no gcm 'CCSM-4', which tree.expect.gcm "
            "declares. Its coordinate gcm holds 1 value, 'g0', so 2 declared "
            "leaves are not in it." in summary
        )
        assert (
            "store damages_batch0.zarr has no iam 'low', which tree.expect.iam "
            "declares. Its coordinate model holds 1 value, 'IIASA GDP', so 2 "
            "declared leaves are not in it." in summary
        )

    def test_9_a_level_with_no_coordinate(self, weights_dir, tmp_path):
        _, plan = _one_store(
            weights_dir, tmp_path, _tiny(), level_coords={"iam": "scenario"}
        )
        assert (
            "store damages_batch0.zarr has no coordinate 'scenario' for tree level "
            "iam (coordinates: ['gcm', 'model', 'rcp', 'region', 'year']). "
            "data.level_coords maps a level to the coordinate that holds it when "
            "the names differ." in _refusal(plan)
        )

    def test_10_a_coordinate_holding_a_value_twice(self, weights_dir, tmp_path):
        ds = _dataset(
            0,
            rcps=("rcp85",),
            gcms=("g0", "g0"),
            models=("IIASA GDP",),
            regions=("u1",),
            years=(2050,),
        )
        _, plan = _one_store(weights_dir, tmp_path, ds)
        assert (
            "store damages_batch0.zarr: coordinate gcm holds 'g0' twice, so a "
            "selection by it is not one member." in _refusal(plan)
        )

    def test_11_a_variable_that_is_absent(self, weights_dir, tmp_path):
        _, plan = _one_store(
            weights_dir, tmp_path, _tiny().drop_vars("histclim_deaths")
        )
        assert (
            "store damages_batch0.zarr has no variable 'histclim_deaths', which "
            "data.subtract_col names (variables: ['deaths'])." in _refusal(plan)
        )

    def test_11_an_added_variable_that_is_absent(self, weights_dir, tmp_path):
        _, plan = _one_store(weights_dir, tmp_path, _tiny(), add_col="costs")
        assert (
            "store damages_batch0.zarr has no variable 'costs', which data.add_col "
            "names (variables: ['deaths', 'histclim_deaths'])." in _refusal(plan)
        )

    def test_15_an_added_variable_of_other_dimensions(self, weights_dir, tmp_path):
        ds = _with_costs(_tiny())
        ds["costs"] = ds["costs"].isel(model=0, drop=True)
        _, plan = _one_store(weights_dir, tmp_path, ds, add_col="costs")
        assert (
            "data.add_col adds one variable to another of the same dimensions."
            in _refusal(plan)
        )

    def test_16_an_added_variable_in_another_unit(self, weights_dir, tmp_path):
        ds = _with_costs(_tiny())
        ds["costs"].attrs["units"] = "2005 USD"
        _, plan = _one_store(weights_dir, tmp_path, ds, add_col="costs")
        assert (
            "deaths is in '2019 USD' and costs in '2005 USD' in damages_batch0.zarr. "
            "A sum needs one unit, and no setting can treat two units as the same. "
            "Run it again once both variables state the same units." in _refusal(plan)
        )

    def test_18_an_added_variable_with_no_value(self, weights_dir, tmp_path):
        """The value is NaN everywhere once a variable of no value is
        added, and the refusal names both."""
        ds = _with_costs(_tiny())
        ds["costs"][:] = np.nan
        root = tmp_path / "stores"
        write_store(root / "damages_batch0.zarr", ds)
        cfg = _cfg(
            weights_dir,
            root,
            tmp_path / "out",
            expect={
                "batch": ["batch0"],
                "rcp": ["rcp85"],
                "gcm": ["g0"],
                "iam": ["IIASA GDP"],
            },
            windows=[[2050, 2050]],
            add_col="costs",
        )
        with pytest.raises(ValueError) as error:
            run_pipeline(cfg)
        assert (
            "deaths with costs added in damages_batch0.zarr is NaN in all 1 cells"
            in str(error.value)
        )

    def test_12_region_not_a_dimension(self, weights_dir, tmp_path):
        _, plan = _one_store(weights_dir, tmp_path, _tiny().rename(region="place"))
        assert (
            "deaths in damages_batch0.zarr has no dimension 'region', which "
            "data.region_dim names (dims: ['rcp', 'gcm', 'model', 'place', "
            "'year'])." in _refusal(plan)
        )

    def test_12_time_not_a_dimension(self, weights_dir, tmp_path):
        _, plan = _one_store(weights_dir, tmp_path, _tiny().rename(year="time"))
        assert (
            "deaths in damages_batch0.zarr has no dimension 'year', which "
            "stats.time_col names (dims: ['rcp', 'gcm', 'model', 'region', "
            "'time'])." in _refusal(plan)
        )

    def test_13_a_dimension_no_level_selects(self, weights_dir, tmp_path):
        _, plan = _one_store(weights_dir, tmp_path, _tiny().expand_dims(age=["old"]))
        assert (
            "deaths in damages_batch0.zarr has dimension 'age' of length 1, which "
            "no tree level selects. A dimension of several values is a tree level, "
            "and one of one value is an axis, in data.axis_values." in _refusal(plan)
        )

    def test_13_an_axis_of_one_value_declared(self, weights_dir, tmp_path):
        _, plan = _one_store(
            weights_dir,
            tmp_path,
            _tiny().expand_dims(valuation=["vsl"]),
            axis_values={"valuation": "vsl"},
        )
        assert plan.refusals == ()

    def test_14_an_undeclared_label(self, weights_dir, tmp_path):
        ds = _tiny().assign_coords(trading_group=("region", ["g"]))
        _, plan = _one_store(weights_dir, tmp_path, ds)
        assert (
            "store damages_batch0.zarr has label 'trading_group' along "
            "('region',), which data.dropped_labels does not name." in _refusal(plan)
        )

    def test_14_a_declared_label(self, weights_dir, tmp_path):
        ds = _tiny().assign_coords(trading_group=("region", ["g"]))
        _, plan = _one_store(
            weights_dir, tmp_path, ds, dropped_labels=["trading_group"]
        )
        assert plan.refusals == ()

    def test_14_an_undeclared_coordinate_of_one_value(self, weights_dir, tmp_path):
        _, plan = _one_store(
            weights_dir, tmp_path, _tiny().assign_coords(batch="batch0")
        )
        assert (
            "store damages_batch0.zarr has coordinate 'batch' of one value, "
            "'batch0', which no key declares. data.level_coords takes it if it "
            "holds a tree level, data.axis_values otherwise." in _refusal(plan)
        )

    def test_14_a_level_held_as_one_value_under_another_name(
        self, weights_dir, tmp_path
    ):
        """The refusal tells the user to declare the coordinate in
        data.level_coords, and the declaration then reads the store."""
        ds = _tiny().isel(rcp=0, drop=True).assign_coords(scenario="rcp85")
        _, plan = _one_store(weights_dir, tmp_path, ds)
        assert (
            "store damages_batch0.zarr has coordinate 'scenario' of one value, "
            "'rcp85', which no key declares. data.level_coords takes it if it "
            "holds a tree level, data.axis_values otherwise." in _refusal(plan)
        )
        _, plan = _one_store(
            weights_dir,
            tmp_path / "declared",
            ds,
            level_coords={"iam": "model", "rcp": "scenario"},
        )
        assert plan.refusals == ()

    def test_14_a_level_of_one_value_reads_as_a_dimension_of_one(
        self, weights_dir, tmp_path
    ):
        """A store that holds rcp as a coordinate of one value gives the
        leaves a store with rcp as a dimension of length one gives, and a
        declared rcp it does not hold is missing."""
        ds = _dataset(0, rcps=("rcp85",))
        expect = {
            "batch": ["batch0"],
            "rcp": ["rcp85"],
            "gcm": ["g0", "g1", "g2"],
            "iam": MODELS,
        }
        write_store(tmp_path / "dim" / "damages_batch0.zarr", ds)
        held = ds.isel(rcp=0, drop=True).assign_coords(scenario="rcp85")
        write_store(tmp_path / "held" / "damages_batch0.zarr", held)
        want = run_pipeline(
            _cfg(weights_dir, tmp_path / "dim", tmp_path / "out_dim", expect=expect)
        )
        coords = {"iam": "model", "rcp": "scenario"}
        got = run_pipeline(
            _cfg(
                weights_dir,
                tmp_path / "held",
                tmp_path / "out_held",
                expect=expect,
                level_coords=coords,
            )
        )
        pd.testing.assert_frame_equal(got.stats, want.stats, check_exact=True)
        by_dim = _leaf_frames(tmp_path / "out_dim", "deaths")
        by_held = _leaf_frames(tmp_path / "out_held", "deaths")
        assert list(by_held) == list(by_dim) and len(by_dim) == 6
        for leaf, frame in by_dim.items():
            pd.testing.assert_frame_equal(by_held[leaf], frame, check_exact=True)
        plan = run_pipeline(
            _cfg(
                weights_dir,
                tmp_path / "held",
                tmp_path / "out_more",
                expect={**expect, "rcp": ["rcp85", "rcp45"]},
                level_coords=coords,
            ),
            dry_run=True,
        )
        assert {leaf.values[1] for leaf in plan.missing} == {"rcp45"}

    def test_14_a_coordinate_of_several_values_along_a_level(
        self, weights_dir, tmp_path
    ):
        """No key declares it, and the refusal sends the user to none."""
        ds = _dataset(
            0,
            rcps=("rcp85",),
            gcms=("g0", "g1"),
            models=("IIASA GDP",),
            regions=("u1",),
            years=(2050,),
        )
        ds = ds.assign_coords(gcm_name=("gcm", ["G-0", "G-1"]))
        _, plan = _one_store(weights_dir, tmp_path, ds)
        assert (
            "store damages_batch0.zarr has coordinate 'gcm_name' along ('gcm',), "
            "holding several values. No key declares such a coordinate, so a "
            "store that holds one is refused." in _refusal(plan)
        )

    def test_13_a_dimension_with_no_coordinate(self, weights_dir, tmp_path):
        """A level selects along a coordinate and data.axis_values names
        one, so the refusal does not send the user to either."""
        _, plan = _one_store(weights_dir, tmp_path, _tiny().expand_dims("age"))
        assert (
            "deaths in damages_batch0.zarr has dimension 'age' of length 1 with "
            "no coordinate, which no tree level selects. A level selects along a "
            "coordinate and data.axis_values names one, so no key declares it, "
            "and a store that holds it is refused." in _refusal(plan)
        )

    def test_14_a_coordinate_of_the_store_level(self, weights_dir, tmp_path):
        """batch picks the store, and data.level_coords checks the store's
        own coordinate against it."""
        level_coords = {"iam": "model", "batch": "batch"}
        _, plan = _one_store(
            weights_dir,
            tmp_path,
            _tiny().assign_coords(batch="batch0"),
            level_coords=level_coords,
        )
        assert plan.refusals == ()
        _, plan = _one_store(
            weights_dir,
            tmp_path / "other",
            _tiny().assign_coords(batch="batch3"),
            level_coords=level_coords,
        )
        assert (
            "store damages_batch0.zarr: coordinate 'batch' holds 'batch3' and the "
            "store's level batch is 'batch0'. The store and its place in the tree "
            "disagree." in _refusal(plan)
        )

    def test_14_the_store_level_along_a_dimension_of_one_value(
        self, weights_dir, tmp_path
    ):
        """A store of one batch may hold batch as a dimension of length
        one. data.level_coords checks its one value against the level
        that picked the store, and the dimension is then no refusal.
        Without that key it is one, and a value that is not the level's
        is refused for the value alone."""
        level_coords = {"iam": "model", "batch": "batch"}
        store = _tiny().expand_dims(batch=["batch0"])
        _, plan = _one_store(weights_dir, tmp_path, store, level_coords=level_coords)
        assert plan.refusals == () and plan.missing == []

        _, plan = _one_store(weights_dir, tmp_path / "undeclared", store)
        assert (
            "deaths in damages_batch0.zarr has dimension 'batch' of length 1, "
            "which no tree level selects." in _refusal(plan)
        )

        _, plan = _one_store(
            weights_dir,
            tmp_path / "other",
            _tiny().expand_dims(batch=["batch3"]),
            level_coords=level_coords,
        )
        assert (
            "store damages_batch0.zarr: coordinate 'batch' holds 'batch3' and the "
            "store's level batch is 'batch0'. The store and its place in the tree "
            "disagree." in _refusal(plan)
        )
        assert "which no tree level selects" not in _refusal(plan)

    def test_14_the_store_level_along_a_dimension_of_two_values(
        self, weights_dir, tmp_path
    ):
        """A store holds one value of the level that picks it, so a
        dimension of two is refused for its values and as a dimension."""
        two = _tiny().expand_dims(batch=["batch0", "batch1"])
        _, plan = _one_store(
            weights_dir,
            tmp_path,
            two,
            level_coords={"iam": "model", "batch": "batch"},
        )
        said = _refusal(plan)
        assert (
            "store damages_batch0.zarr: coordinate 'batch', which data.level_coords "
            "says holds level 'batch', holds 2 values, and a store holds one value "
            "of a level in tree.store." in said
        )
        assert "has dimension 'batch' of length 2, which no tree level selects" in said

    def test_15_two_sets_of_dimensions(self, weights_dir, tmp_path):
        ds = _tiny()
        ds["histclim_deaths"] = ds["histclim_deaths"].isel(model=0, drop=True)
        _, plan = _one_store(weights_dir, tmp_path, ds)
        assert (
            "histclim_deaths in damages_batch0.zarr has dims ('rcp', 'gcm', "
            "'region', 'year') and deaths has ('rcp', 'gcm', 'model', 'region', "
            "'year'). data.subtract_col takes one variable off another of the "
            "same dimensions." in _refusal(plan)
        )

    def test_15_another_order_is_the_same_layout(self, weights_dir, tmp_path):
        """A variable stored transposed, and chunked otherwise, gives the
        leaves and statistics of the same values stored aligned. The
        selection is by dimension name, so only the order of a frame's
        rows differs, and the subtraction pairs rows by key. Both
        manifests record the order each variable is stored in."""
        ds = _dataset(0)
        chunks = (1, 2, 1, 1, 2)
        write_store(
            tmp_path / "aligned" / "damages_batch0.zarr",
            ds,
            chunks={"deaths": chunks, "histclim_deaths": chunks},
        )
        order = ["year", "region", "model", "gcm", "rcp"]
        turned = ds.copy()
        turned["histclim_deaths"] = turned["histclim_deaths"].transpose(*order)
        write_store(
            tmp_path / "turned" / "damages_batch0.zarr",
            turned,
            chunks={"deaths": chunks, "histclim_deaths": (2, 1, 1, 2, 1)},
        )
        want = run_pipeline(_cfg(weights_dir, tmp_path / "aligned", tmp_path / "a"))
        got = run_pipeline(_cfg(weights_dir, tmp_path / "turned", tmp_path / "t"))
        pd.testing.assert_frame_equal(got.stats, want.stats, check_exact=True)
        by_aligned = _leaf_frames(tmp_path / "a", "deaths")
        by_turned = _leaf_frames(tmp_path / "t", "deaths")
        assert list(by_turned) == list(by_aligned) and len(by_aligned) == 12
        for leaf, frame in by_aligned.items():
            pd.testing.assert_frame_equal(by_turned[leaf], frame, check_exact=True)
        for document in (_leaves_manifest(tmp_path / "t"), _manifest(tmp_path / "t")):
            assert document["stores"][0]["dims"] == {
                "deaths": DIMS,
                "histclim_deaths": order,
            }

    def test_16_two_units(self, weights_dir, tmp_path):
        ds = _tiny()
        ds["histclim_deaths"].attrs["units"] = "2015 USD"
        _, plan = _one_store(weights_dir, tmp_path, ds)
        assert (
            "deaths is in '2019 USD' and histclim_deaths in '2015 USD' in "
            "damages_batch0.zarr. A difference needs one unit, and no setting "
            "can treat two units as the same. Run it again once both variables "
            "state the same units." in _refusal(plan)
        )

    def test_16_units_on_one_variable_only(self, weights_dir, tmp_path):
        ds = _tiny()
        del ds["histclim_deaths"].attrs["units"]
        _, plan = _one_store(weights_dir, tmp_path, ds)
        assert (
            "deaths is in '2019 USD' and histclim_deaths in no unit in "
            "damages_batch0.zarr. A difference needs one unit, and no setting "
            "can treat two units as the same. Run it again once both variables "
            "state the same units." in _refusal(plan)
        )

    def test_22_units_with_a_percent_sign(self, weights_dir, tmp_path):
        ds = _tiny()
        for name in ("deaths", "histclim_deaths"):
            ds[name].attrs["units"] = "%"
        _, plan = _one_store(weights_dir, tmp_path, ds)
        assert (
            "deaths in damages_batch0.zarr has units '%', a ratio, and summing "
            "it across regions under kind='extensive' would be meaningless."
            in _refusal(plan)
        )

    def test_17_a_window_the_years_do_not_cover(self, weights_dir, tmp_path):
        _, plan = _one_store(weights_dir, tmp_path, _tiny(), windows=[[2050, 2051]])
        assert (
            "store damages_batch0.zarr has years 2050 to 2050, and the window 2050 "
            "to 2051 needs 2051. A window over fewer years than its span is "
            "refused." in _refusal(plan)
        )

    def test_a_run_refuses_at_its_start_with_nothing_written(
        self, weights_dir, tmp_path
    ):
        cfg, _ = _one_store(weights_dir, tmp_path, _tiny().drop_vars("histclim_deaths"))
        with pytest.raises(ValueError, match=r"no variable 'histclim_deaths'"):
            run_pipeline(cfg)
        assert not (tmp_path / "out").exists()

    def test_the_dry_run_exits_1(self, weights_dir, tmp_path, monkeypatch, capsys):
        cfg, _ = _one_store(weights_dir, tmp_path, _tiny().drop_vars("histclim_deaths"))
        monkeypatch.setattr(montecarlo, "load_pipeline_config", lambda path: cfg)
        assert montecarlo.main([str(tmp_path / "run.toml"), "--dry-run"]) == 1
        assert "no variable 'histclim_deaths'" in capsys.readouterr().out
