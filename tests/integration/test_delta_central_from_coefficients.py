"""A delta run that reads no tree of point estimates and takes each
region's central value as the regression's coefficients times its
gradient, which holds where the response is linear in them. The config
declares that under ``[tree.central_from_coefficients]``.

The first tests are over a regression of the energy models' shape, drawn
here: 80 coefficients and an 80 x 80 gammavcv, gradient files in the plan
tests' layout whose vcv is that gammavcv as float32, and beside them the
central files the projection system writes, gamma times each file's
gradient as float32. A csvv whose gammavcv is the files' vcv as float32
is taken: the run's gradients and weight shares are the central tree's
run's bit for bit, its central values lie within the central files'
float32 roundings of that run's, and each is the coefficients times its
gradient. A csvv a float32 rounding away in one cell is refused. The
next tests are over the plan tests' trees, with a csvv written for them.

The last run the library's electricity example, 33 models of both trees,
whose files hold the release csvv's gammavcv, with that csvv. The
library holds no copy: the release's coefficients are CC BY-NC-SA. They
read it from RELEASE_CSVV, where the cluster holds it unless
CIL_ENERGY_RELEASE_CSVV names another path, and are skipped where it is
absent."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.pipelines import delta
from tests import ROOTS
from tests.integration.test_delta_plan import (
    FILENAME,
    LEVELS,
    N_COEFFICIENTS,
    SUBTRACT,
    UNITS,
    YEARS,
    build,
    covariance,
    planned,
)

netCDF4 = pytest.importorskip("netCDF4")

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples" / "energy_percentiles" / "data"
)
RELEASE_CSVV = Path(
    os.environ.get(
        "CIL_ENERGY_RELEASE_CSVV",
        "/project/cil/home_dirs/egrenier/repos/energy-code-release-2020/"
        "projection_inputs/csvv/TINV_clim/FD_FGLS_inter_OTHERIND_electricity_TINV_clim.csvv",
    )
)
with_the_release_csvv = pytest.mark.skipif(
    not RELEASE_CSVV.is_file(),
    reason=f"the release csvv is not at {RELEASE_CSVV}: a check where the cluster "
    f"holds it, or where CIL_ENERGY_RELEASE_CSVV names it",
)
STEM = "FD_FGLS_inter_OTHERIND_electricity_TINV_clim"
N_ENERGY = 80
GCMS = sorted(p.name for p in (EXAMPLE / "delta_method").iterdir() if p.is_dir())
WINDOWS = [[2020, 2039], [2080, 2099]]
ROUNDING = 2.0**-24
# the SMME table's rows of the 33 models, as labor's rcp85 configs name them
NAMES = {
    "ACCESS1-0": "access1-0*",
    "BNU-ESM": "bnu-esm*",
    "CanESM2": "canesm2*",
    "CCSM4": "ccsm4",
    "CESM1-BGC": "cesm1-bgc*",
    "CNRM-CM5": "cnrm-cm5",
    "CSIRO-Mk3-6-0": "csiro-mk3-6-0",
    "GFDL-CM3": "gfdl-cm3*",
    "GFDL-ESM2G": "gfdl-esm2g*",
    "GFDL-ESM2M": "gfdl-esm2m",
    "inmcm4": "inmcm4*",
    "IPSL-CM5A-LR": "ipsl-cm5a-lr",
    "IPSL-CM5A-MR": "ipsl-cm5a-mr*",
    "MIROC-ESM": "miroc-esm*",
    "MIROC-ESM-CHEM": "miroc-esm-chem*",
    "MIROC5": "miroc5*",
    "MPI-ESM-LR": "mpi-esm-lr",
    "MPI-ESM-MR": "mpi-esm-mr*",
    "MRI-CGCM3": "mri-cgcm3*",
    "NorESM1-M": "noresm1-m*",
    "surrogate_CanESM2_89": "canesm2_89",
    "surrogate_CanESM2_94": "canesm2_94",
    "surrogate_CanESM2_99": "canesm2_99",
    "surrogate_GFDL-CM3_89": "gfdl-cm3_89",
    "surrogate_GFDL-CM3_94": "gfdl-cm3_94",
    "surrogate_GFDL-CM3_99": "gfdl-cm3_99",
    "surrogate_GFDL-ESM2G_01": "gfdl-esm2g_01",
    "surrogate_GFDL-ESM2G_06": "gfdl-esm2g_06",
    "surrogate_GFDL-ESM2G_11": "gfdl-esm2g_11",
    "surrogate_MRI-CGCM3_01": "mri-cgcm3_01",
    "surrogate_MRI-CGCM3_06": "mri-cgcm3_06",
    "surrogate_MRI-CGCM3_11": "mri-cgcm3_11",
}
DECLARED = {
    "response": "linear",
    "response_source": "the model's terms, each a coefficient times weather and covariates",
}


def config(raw: dict) -> delta.DeltaPipelineConfig:
    return delta.DeltaPipelineConfig.model_validate(raw)


def read(path: Path, name: str) -> np.ndarray:
    with netCDF4.Dataset(path) as ds:
        return np.asarray(np.ma.filled(ds.variables[name][:], np.nan), dtype="float64")


def labels(path: Path) -> list[str]:
    with netCDF4.Dataset(path) as ds:
        return [str(r) for r in ds.variables["regions"][:]]


def energy_covariance() -> np.ndarray:
    """An 80 x 80 covariance with mass off its diagonal, in float64 as a
    csvv holds one."""
    lower = np.tril(
        np.random.default_rng(80).normal(scale=0.2, size=(N_ENERGY,) * 2), -1
    )
    lower += np.eye(N_ENERGY)
    return lower @ lower.T


def energy_gamma() -> np.ndarray:
    return np.random.default_rng(81).normal(size=N_ENERGY)


def write_energy_files(gradient: Path, central: Path, seed: int) -> None:
    """A gradient file of 80 coefficients over the plan tests' units and
    years, its vcv the covariance as float32 and its stored variance g V
    g', and the central file the projection system writes beside it:
    gamma times the gradient, as float32."""
    values = np.random.default_rng(seed).normal(size=(N_ENERGY, len(YEARS), len(UNITS)))
    values = values.astype("float32")
    held = energy_covariance().astype("float32")
    for path, central_file in ((gradient, False), (central, True)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with netCDF4.Dataset(path, "w") as ds:
            ds.createDimension("year", len(YEARS))
            ds.createDimension("region", len(UNITS))
            ds.createVariable("year", "i4", ("year",))[:] = YEARS
            names = ds.createVariable("regions", str, ("region",))
            for i, name in enumerate(UNITS):
                names[i] = name
            value = ds.createVariable("rebased", "f4", ("year", "region"))
            value.units = "kWh/pc"
            g = values.astype("float64")
            if central_file:
                value[:] = np.einsum("c,cyr->yr", energy_gamma(), g)
                continue
            ds.createDimension("coefficient", N_ENERGY)
            ds.createVariable("rebased_bcde", "f4", ("coefficient", "year", "region"))[
                :
            ] = values
            ds.createVariable("vcv", "f4", ("coefficient", "coefficient"))[:] = held
            value[:] = np.einsum("cyr,cd,dyr->yr", g, held.astype("float64"), g)


def energy_runs(root: Path, *, moved: bool = False) -> tuple[dict, dict]:
    """The plan tests' trees with 80 coefficients, and the configs of the
    run that reads their central tree and of the run that takes the
    coefficients of a csvv written for them. Its gammavcv is the files'
    vcv as float32, or under ``moved`` a float32 rounding away in one
    cell."""
    two = build(root)
    for i, values in enumerate(itertools.product(*LEVELS.values())):
        for k, name in enumerate((FILENAME, SUBTRACT)):
            write_energy_files(
                root.joinpath("gradient", *values, name),
                root.joinpath("central", *values, name),
                10 * i + k,
            )
    matrix = energy_covariance()
    if moved:
        matrix[3, 3] = float(np.nextafter(np.float32(matrix[3, 3]), np.float32(np.inf)))
    gamma_line = ", ".join(repr(float(x)) for x in energy_gamma())
    path = csvv(root / "energy.csvv", gamma_line, matrix)
    two["output"]["dir"] = str(root / "two")
    one = copy.deepcopy(two)
    del one["tree"]["central"]
    for key in ("value_col", "units_stated"):
        del one["data"][key]
    one["tree"]["central_from_coefficients"] = {"csvv": str(path), **DECLARED}
    one["output"]["dir"] = str(root / "one")
    return two, one


def energy_bound(root: Path, leaf: str, frame: pd.DataFrame) -> np.ndarray:
    """How far apart the two runs' central values of each row of a leaf
    may lie: four float32 roundings of each central file's cell, of
    max(sum |gamma g|, |m|), valued and taken to the target as the run
    takes the cell."""
    size = np.zeros((len(YEARS), len(UNITS)))
    for name in (FILENAME, SUBTRACT):
        gradient = read(
            root.joinpath("gradient", *leaf.split("/"), name), "rebased_bcde"
        )
        central = read(root.joinpath("central", *leaf.split("/"), name), "rebased")
        terms = np.einsum("c,cyr->yr", np.abs(energy_gamma()), np.abs(gradient))
        size += 4 * ROUNDING * np.maximum(terms, np.abs(central))

    def by_year(name: str, value: str) -> np.ndarray:
        table = pd.read_parquet(root / f"{name}.parquet")
        wide = table.pivot(index="year", columns="region", values=value)
        return wide.loc[YEARS, UNITS]

    size *= (by_year("pop", "pop") * by_year("price", "usd")).to_numpy()
    size *= 1.273526 / 0.0036
    weights = pd.read_parquet(root / "weights_out" / "weights.parquet")
    out = []
    for row in frame.itertuples(index=False):
        first, *rest = (int(y) for y in row.window.split("-"))
        years = [YEARS.index(y) for y in range(first, (rest or [first])[0] + 1)]
        held = weights[weights["target_id"] == row.target_id]
        out.append(
            sum(
                share * size[years, UNITS.index(unit)].mean()
                for unit, share in zip(held["unit_id"], held["areawt"])
            )
        )
    return np.array(out)


@pytest.fixture(scope="module")
def energy(tmp_path_factory) -> tuple[Path, delta.DeltaResult, delta.DeltaResult]:
    root = tmp_path_factory.mktemp("energy")
    two, one = energy_runs(root)
    return (
        root,
        delta.run_delta(config(two), stage="all"),
        delta.run_delta(config(one), stage="all"),
    )


def test_a_csvv_whose_gammavcv_is_the_files_vcv_is_taken(tmp_path):
    """The pair that matches: the files' vcv is the csvv's gammavcv as
    float32, bit for bit, and the plan takes the coefficients."""
    _, one = energy_runs(tmp_path)
    plan = planned(one)
    assert plan.refusals == [], plan.summary()
    lines = (tmp_path / "energy.csvv").read_text().splitlines()
    start = lines.index("gammavcv") + 1
    held = np.array(
        [[float(x) for x in lines[start + k].split(",")] for k in range(80)]
    )
    for leaf in plan.leaves:
        for path in (leaf.gradient, leaf.gradient_subtract):
            assert (
                read(path, "vcv").astype("float32").tobytes()
                == held.astype("float32").tobytes()
            )


def test_a_csvv_a_rounding_away_from_the_files_vcv_is_refused(tmp_path):
    """The pair that does not: one cell of the gammavcv a float32 rounding
    from the files' vcv, and each gradient file of each leaf is refused."""
    _, one = energy_runs(tmp_path, moved=True)
    plan = planned(one)
    assert len(plan.refusals) == 6, plan.summary()
    assert all(
        "holds a covariance that is not the csvv's gammavcv as float32" in refusal
        for refusal in plan.refusals
    )


def test_the_coefficients_give_the_central_tree_s_leaves(energy):
    """Gradients, targets, windows and weight shares are the same bit for
    bit, and each central value lies within the central files' roundings
    of the central tree's run's."""
    root, with_tree, with_coefficients = energy
    leaves = sorted(with_tree.leaf_paths)
    assert sorted(with_coefficients.leaf_paths) == leaves and len(leaves) == 3
    widest = 0.0
    for leaf in leaves:
        ours = delta.read_delta_leaf(with_coefficients.leaf_paths[leaf])
        theirs = delta.read_delta_leaf(with_tree.leaf_paths[leaf])
        pd.testing.assert_frame_equal(
            ours.frame.drop(columns="value"),
            theirs.frame.drop(columns="value"),
            check_exact=True,
        )
        assert ours.gradient.shape[1] == N_ENERGY
        assert ours.gradient.tobytes() == theirs.gradient.tobytes()
        apart = np.abs(
            ours.frame["value"].to_numpy() - theirs.frame["value"].to_numpy()
        )
        allowed = energy_bound(root, leaf, ours.frame)
        assert (apart <= allowed).all(), leaf
        widest = max(widest, float((apart / allowed).max()))
    # the bound is not so wide that it says nothing
    assert widest > 1e-3


def test_a_central_value_is_the_coefficients_times_its_gradient(energy):
    """At the target too, since every step and the weights are linear:
    within 1e-12 of the size of the terms."""
    _, _, with_coefficients = energy
    g = energy_gamma()
    for path in with_coefficients.leaf_paths.values():
        table = delta.read_delta_leaf(path)
        value = table.frame["value"].to_numpy()
        terms = np.abs(table.gradient) @ np.abs(g)
        assert (np.abs(value - table.gradient @ g) <= 1e-12 * terms).all()


def test_the_manifests_say_where_the_central_value_comes_from(energy):
    root, with_tree, with_coefficients = energy
    said = with_coefficients.manifest
    assert said["trees"]["central_from_coefficients"]["response"] == "linear"
    assert sorted(said["trees"]) == ["central_from_coefficients", "gradient"]
    assert said["csvv"] == {
        "sha256": hashlib.sha256((root / "energy.csvv").read_bytes()).hexdigest(),
        "coefficients": N_ENERGY,
        "gammavcv_float32_sha256": said["covariances"][0]["sha256"],
    }
    assert "value_col" not in said["data"] and "units_stated" not in said["data"]
    assert sorted(with_tree.manifest["trees"]) == ["central", "gradient"]
    assert with_tree.manifest["data"]["value_col"] == "rebased"
    assert with_tree.manifest["units"]["stated"] == "kWh/pc"
    assert "csvv" not in with_tree.manifest
    assert with_coefficients.stats_manifest["complete"]


def csvv(path: Path, gamma_line: str | None = None, matrix=None) -> Path:
    """A csvv for the plan tests' trees, whose gammavcv rounds to the
    files' covariance as float32."""
    matrix = covariance() if matrix is None else matrix
    rows = [", ".join(repr(float(x)) for x in row) for row in matrix]
    gamma_line = gamma_line or ", ".join(str(0.5 + k) for k in range(N_COEFFICIENTS))
    path.write_text(
        "\n".join(
            [
                "oneline: a test",
                "gamma",
                gamma_line,
                "gammavcv",
                *rows,
                "residvcv",
                "1.0",
            ]
        )
        + "\n"
    )
    return path


def coefficient_run(root: Path, **declared) -> dict:
    """The plan tests' config with the coefficients of a csvv in place of
    its central tree."""
    raw = build(root)
    del raw["tree"]["central"]
    for key in ("value_col", "units_stated"):
        del raw["data"][key]
    raw["tree"]["central_from_coefficients"] = {
        "csvv": str(declared.pop("path", None) or csvv(root / "model.csvv")),
        **DECLARED,
        **declared,
    }
    return raw


def test_a_run_from_the_coefficients_is_planned_from_the_gradient_tree(tmp_path):
    plan = planned(coefficient_run(tmp_path))
    assert plan.refusals == []
    assert "the central value the coefficients of" in plan.summary()
    assert all(
        leaf.central is None and leaf.central_subtract is None for leaf in plan.leaves
    )


def _another_covariance(root: Path) -> dict:
    moved = covariance().copy()
    moved[0, 0] = np.nextafter(moved[0, 0], np.float32(10))
    return {"path": csvv(root / "other.csvv", matrix=moved)}


def _three_coefficients(root: Path) -> dict:
    return {"path": csvv(root / "three.csvv", "0.5, 1.5, 2.5", covariance()[:3, :3])}


@pytest.mark.parametrize(
    "change, said, count",
    [
        (
            _another_covariance,
            "holds a covariance that is not the csvv's gammavcv as float32",
            6,
        ),
        (_three_coefficients, "holds 4 coefficients, and the csvv's gamma has 3", 6),
    ],
)
def test_a_leaf_of_another_regression_is_refused_in_the_plan(
    tmp_path, change, said, count
):
    """Each gradient file of each leaf, which is the other fuel's csvv
    against these files, say."""
    plan = planned(coefficient_run(tmp_path, **change(tmp_path)))
    assert len(plan.refusals) == count, plan.summary()
    assert all(said in refusal for refusal in plan.refusals)
    assert plan.refusals[0].startswith(
        "leaf rcp85/m1/low/SSP3: the gradient tree's file, "
    )


@pytest.mark.parametrize(
    "write, said",
    [
        (
            lambda p: csvv(p, "0.5, nan, 2.5, 3.5"),
            "its gamma is not finite in 1 of its 4 coefficients",
        ),
        (lambda p: p.write_text("gammavcv\n1\n"), "it has 0 lines 'gamma' and not one"),
        (lambda p: csvv(p, "0.5, x, 2.5, 3.5"), "holds a value that is not a number"),
        (lambda p: None, "No such file"),
    ],
)
def test_a_csvv_that_gives_no_coefficients_is_refused(tmp_path, write, said):
    path = tmp_path / "bad.csvv"
    write(path)
    plan = planned(coefficient_run(tmp_path, path=path))
    (refusal,) = [
        r for r in plan.refusals if r.startswith("tree.central_from_coefficients.csvv")
    ]
    assert said in refusal


@pytest.mark.parametrize(
    "edit, said",
    [
        (
            lambda raw: raw["tree"].update(
                central=raw["tree"]["gradient"] | {"root": "/x"}
            ),
            "or neither",
        ),
        (lambda raw: raw["tree"].pop("central_from_coefficients"), "or neither"),
        (
            lambda raw: raw["data"].update(value_col="rebased"),
            "data declares value_col",
        ),
        (
            lambda raw: raw["tree"]["central_from_coefficients"].update(
                response="quadratic"
            ),
            "linear",
        ),
        (
            lambda raw: raw["tree"]["central_from_coefficients"].update(
                response_source=""
            ),
            "response_source",
        ),
    ],
)
def test_a_config_declares_one_source_of_its_central_value(tmp_path, edit, said):
    raw = coefficient_run(tmp_path)
    edit(raw)
    with pytest.raises(ValueError) as error:
        config(raw)
    assert said in str(error.value)


def test_a_central_tree_needs_what_its_files_state(tmp_path):
    raw = build(tmp_path)
    del raw["data"]["units_stated"]
    with pytest.raises(ValueError) as error:
        config(raw)
    assert "a run that reads tree.central declares both" in str(error.value)


def test_a_leaf_is_refused_where_the_csvv_changed_after_the_plan(tmp_path, monkeypatch):
    raw = coefficient_run(tmp_path)
    planning = delta.plan_delta

    def then_changed(cfg):
        plan = planning(cfg)
        _another_covariance(tmp_path)["path"].replace(
            raw["tree"]["central_from_coefficients"]["csvv"]
        )
        return plan

    monkeypatch.setattr(delta, "plan_delta", then_changed)
    with pytest.raises(delta.DeltaRefused) as error:
        delta.run_delta(config(raw), stage="aggregate")
    assert (
        "its gradient files hold a covariance that is not the csvv's gammavcv"
        in str(error.value)
    )


def test_a_reduce_is_refused_where_the_declaration_is_not_the_leaves(tmp_path):
    raw = coefficient_run(tmp_path)
    delta.run_delta(config(raw), stage="aggregate")
    raw["tree"]["central_from_coefficients"]["response_source"] = "another"
    with pytest.raises(delta.DeltaRefused) as error:
        delta.run_delta(config(raw), stage="reduce")
    assert "and the config differ in 'trees'" in str(error.value)


def test_a_total_names_the_regression_and_not_where_its_csvv_was(tmp_path):
    runs = []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        raw = coefficient_run(tmp_path / name)
        runs.append(
            delta.run_delta(config(raw), stage="aggregate").leaves_manifest_path
        )
    total = delta.DeltaTotalConfig.model_validate(
        {
            "roots": ROOTS,
            "total": {
                "runs": [str(p) for p in runs],
                "cross_covariance": "zero",
                "cross_covariance_source": "a test",
            },
            "stats": {
                "include_mean": True,
                "quantiles": [0.5],
                "model_weights": str(tmp_path / "one" / "models.tsv"),
                "model_weight_level": "gcm",
                "model_weight_names": {"m3": "model_three"},
            },
            "output": {"dir": str(tmp_path / "total"), "stem": "total"},
        }
    )
    said = delta.run_total(total).stats_manifest
    for run in said["runs"]:
        assert run["trees"]["central_from_coefficients"] == DECLARED
    assert json.dumps(said).count("model.csvv") == 0


def gamma() -> np.ndarray:
    lines = [line.strip() for line in RELEASE_CSVV.read_text().splitlines()]
    return np.array([float(x) for x in lines[lines.index("gamma") + 1].split(",")])


def cut_medians(folder: Path) -> None:
    """The example's median files cut to the regions of its gradient
    files, in their order, so that a leaf's four files are taken region
    for region. The values are copied as the files hold them."""
    for gcm in GCMS:
        for tail in ("", "-histclim"):
            gradient = EXAMPLE / "delta_method" / gcm / f"{STEM}{tail}.nc4"
            median = EXAMPLE / "median" / gcm / f"{STEM}{tail}.nc4"
            regions = labels(gradient)
            with netCDF4.Dataset(median) as ds:
                held = [str(r) for r in ds.variables["regions"][:]]
                years = np.asarray(ds.variables["year"][:])
                values = np.asarray(ds.variables["rebased"][:])
            out = folder / gcm / f"{STEM}{tail}.nc4"
            out.parent.mkdir(parents=True, exist_ok=True)
            with netCDF4.Dataset(out, "w") as ds:
                ds.createDimension("year", len(years))
                ds.createDimension("region", len(regions))
                ds.createVariable("year", "i4", ("year",))[:] = years
                names = ds.createVariable("regions", str, ("region",))
                for i, name in enumerate(regions):
                    names[i] = name
                value = ds.createVariable("rebased", "f4", ("year", "region"))
                value[:] = values[:, [held.index(r) for r in regions]]
                value.units = "kWh/pc"


def example(tmp_path: Path) -> tuple[dict, dict]:
    """The example's run with its median tree, and with the coefficients."""
    cut_medians(tmp_path / "central")
    table = pd.read_csv(EXAMPLE / "smme_weights_rcp85.csv")
    table.to_csv(tmp_path / "models.tsv", sep="\t", index=False)
    files = {"filename": f"{STEM}.nc4", "subtract_filename": f"{STEM}-histclim.nc4"}
    base = {
        "roots": ROOTS,
        "delta": {
            "gradient_col": "rebased_bcde",
            "coefficient_dim": "coefficient",
            "covariance_col": "vcv",
            "stored_variance_col": "rebased",
            "gradient_units_stated": False,
        },
        "tree": {
            "levels": ["gcm"],
            "expect": {"gcm": GCMS},
            "gradient": {"root": str(EXAMPLE / "delta_method"), **files},
        },
        "data": {
            "format": "netcdf",
            "region_dim": "region",
            "region_labels": "regions",
            "kind": "extensive",
            "version": "world-combo-201710",
            "units": "kWh",
        },
        "weights": {
            "dir": str(EXAMPLE / "weights" / "gadm20_adm1_per_source"),
            "weight": "pop",
        },
        # the table holds Chile's and Austria's regions too, and the leaves
        # Qatar's and Iceland's alone
        "policies": {"on_absent_from_data": "skip"},
        "join": [
            {
                "name": "pop",
                "path": str(EXAMPLE / "population.parquet"),
                "format": "parquet",
                "value": "pop",
                "keys": {"hierid": "hierid", "year": "year"},
                "at": "source",
            }
        ],
        "step": [{"op": "multiply", "by": "pop", "at": "source"}],
        "targets": {"people": "pop", "no_people": "leave out", "no_people_by": "join"},
        "stats": {
            "sample_dims": ["gcm"],
            "time_col": "year",
            "windows": WINDOWS,
            "include_mean": True,
            "quantiles": [0.05, 0.5, 0.95],
            "model_weights": str(tmp_path / "models.tsv"),
            "model_weight_level": "gcm",
            "model_weight_names": NAMES,
        },
        "output": {"dir": "", "stem": "electricity"},
    }
    two = copy.deepcopy(base)
    two["tree"]["central"] = {"root": str(tmp_path / "central"), **files}
    two["data"].update(value_col="rebased", units_stated="kWh/pc")
    two["output"]["dir"] = str(tmp_path / "two")
    one = copy.deepcopy(base)
    one["tree"]["central_from_coefficients"] = {"csvv": str(RELEASE_CSVV), **DECLARED}
    one["output"]["dir"] = str(tmp_path / "one")
    return two, one


def bound(leaf: str, frame: pd.DataFrame) -> np.ndarray:
    """How far apart the two runs' central values of each row of a leaf
    may lie: four float32 roundings of each median file's cell, of
    max(sum |gamma g|, |m|), valued and taken to the target as the run
    takes the cell."""
    g = gamma()
    weights = pd.read_parquet(
        EXAMPLE / "weights" / "gadm20_adm1_per_source" / "weights.parquet"
    )
    pop = pd.read_parquet(EXAMPLE / "population.parquet").pivot(
        index="year", columns="hierid", values="pop"
    )
    regions = labels(EXAMPLE / "delta_method" / leaf / f"{STEM}.nc4")
    with netCDF4.Dataset(EXAMPLE / "delta_method" / leaf / f"{STEM}.nc4") as ds:
        years = [int(y) for y in ds.variables["year"][:]]
    size = np.zeros((len(years), len(regions)))
    for tail in ("", "-histclim"):
        gradient = read(
            EXAMPLE / "delta_method" / leaf / f"{STEM}{tail}.nc4", "rebased_bcde"
        )
        median = read(EXAMPLE / "median" / leaf / f"{STEM}{tail}.nc4", "rebased")
        held = labels(EXAMPLE / "median" / leaf / f"{STEM}{tail}.nc4")
        median = median[:, [held.index(r) for r in regions]]
        terms = np.einsum("c,cyr->yr", np.abs(g), np.abs(gradient))
        size += 4 * ROUNDING * np.maximum(terms, np.abs(median))
    size *= pop.loc[years, regions].to_numpy()
    ids = [c for c in frame.columns if c not in ("window", "value", "weight_share")]
    out = []
    for row in frame.itertuples(index=False):
        key = tuple(getattr(row, c) for c in ids)
        lo, hi = (int(y) for y in row.window.split("-"))
        rows = [years.index(y) for y in range(lo, hi + 1)]
        held = weights[
            (weights[ids].apply(tuple, axis=1) == key) & weights["hierid"].isin(regions)
        ]
        out.append(
            sum(
                share * size[rows, regions.index(region)].mean()
                for region, share in zip(held["hierid"], held["popwt"])
            )
        )
    return np.array(out)


@pytest.fixture(scope="module")
def both(tmp_path_factory) -> tuple[delta.DeltaResult, delta.DeltaResult]:
    tmp_path = tmp_path_factory.mktemp("example")
    two, one = example(tmp_path)
    return (
        delta.run_delta(config(two), stage="all"),
        delta.run_delta(config(one), stage="all"),
    )


@with_the_release_csvv
def test_the_example_s_files_are_of_the_csvv(both):
    """What the run is checked against: every gradient file of the
    example holds the csvv's gammavcv as float32, bit for bit."""
    lines = [line.strip() for line in RELEASE_CSVV.read_text().splitlines()]
    start = lines.index("gammavcv") + 1
    held = np.array(
        [[float(x) for x in lines[start + k].split(",")] for k in range(80)]
    )
    for gcm in GCMS:
        for tail in ("", "-histclim"):
            with netCDF4.Dataset(
                EXAMPLE / "delta_method" / gcm / f"{STEM}{tail}.nc4"
            ) as ds:
                vcv = np.asarray(ds.variables["vcv"][:])
            assert vcv.dtype == np.float32
            assert vcv.tobytes() == held.astype("float32").tobytes()


@with_the_release_csvv
def test_the_coefficients_give_the_example_s_median_leaves(both):
    """Gradients, targets, windows and weight shares are the same bit for
    bit, and each central value lies within the median files' roundings
    of the median tree's."""
    with_tree, with_coefficients = both
    assert sorted(with_tree.leaf_paths) == sorted(with_coefficients.leaf_paths) == GCMS
    widest = 0.0
    for leaf in GCMS:
        ours = delta.read_delta_leaf(with_coefficients.leaf_paths[leaf])
        theirs = delta.read_delta_leaf(with_tree.leaf_paths[leaf])
        pd.testing.assert_frame_equal(
            ours.frame.drop(columns="value"),
            theirs.frame.drop(columns="value"),
            check_exact=True,
        )
        assert ours.gradient.tobytes() == theirs.gradient.tobytes()
        apart = np.abs(
            ours.frame["value"].to_numpy() - theirs.frame["value"].to_numpy()
        )
        allowed = bound(leaf, ours.frame)
        assert (apart <= allowed).all(), leaf
        widest = max(widest, float((apart / allowed).max()))
        assert len(ours.frame) > 0
    # the bound is not so wide that it says nothing
    assert widest > 1e-3


@with_the_release_csvv
def test_an_example_central_value_is_the_coefficients_times_its_gradient(both):
    """At the target too, since every step and the weights are linear:
    within 1e-12 of the size of the terms."""
    _, with_coefficients = both
    g = gamma()
    for leaf in GCMS:
        table = delta.read_delta_leaf(with_coefficients.leaf_paths[leaf])
        value = table.frame["value"].to_numpy()
        terms = np.abs(table.gradient) @ np.abs(g)
        assert (np.abs(value - table.gradient @ g) <= 1e-12 * terms).all()


@with_the_release_csvv
def test_the_example_s_manifests_say_where_the_central_value_comes_from(both):
    with_tree, with_coefficients = both
    said = with_coefficients.manifest
    assert said["trees"]["central_from_coefficients"]["response"] == "linear"
    assert sorted(said["trees"]) == ["central_from_coefficients", "gradient"]
    assert said["csvv"] == {
        "sha256": hashlib.sha256(RELEASE_CSVV.read_bytes()).hexdigest(),
        "coefficients": 80,
        "gammavcv_float32_sha256": said["covariances"][0]["sha256"],
    }
    assert "value_col" not in said["data"] and "units_stated" not in said["data"]
    assert said["units"] == {"declared": "kWh", "gradient_stated": False}
    assert sorted(with_tree.manifest["trees"]) == ["central", "gradient"]
    assert with_tree.manifest["data"]["value_col"] == "rebased"
    assert with_tree.manifest["units"]["stated"] == "kWh/pc"
    assert "csvv" not in with_tree.manifest
    assert with_coefficients.stats_manifest["complete"]
