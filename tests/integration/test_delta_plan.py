"""A delta run is planned, and refused for what its files and tables
state before any leaf is aggregated. The trees are three models of one
scenario over the pipeline tests' two units, with four coefficients and
the years 2018 to 2026, in the layout the delta-method files have: the
covariance over one dimension twice, and the variance beside the
gradient."""

from __future__ import annotations

import copy
import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.pipelines import delta
from cil_regionalization.pipelines.montecarlo import main as pipeline_main
from cil_regionalization.schema import SourceUnits
from tests.integration import test_montecarlo_pipeline as pipeline_tests
from tests import ROOTS

netCDF4 = pytest.importorskip("netCDF4")

UNITS = ["u1", "u2"]
YEARS = list(range(2018, 2027))
N_COEFFICIENTS = 4
LEVELS = {"rcp": ["rcp85"], "gcm": ["m1", "m2", "m3"], "iam": ["low"], "ssp": ["SSP3"]}
FILENAME, SUBTRACT = "impact.nc4", "impact-histclim.nc4"
LEAF = "rcp85/m2/low/SSP3"


def covariance() -> np.ndarray:
    """A covariance with mass off its diagonal, held as the files hold
    theirs."""
    root = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 1.0, 0.0, 0.0],
            [0.2, 0.3, 1.0, 0.0],
            [0.1, 0.0, 0.4, 1.0],
        ]
    )
    return (root @ root.T).astype("float32")


def write_gradient(
    path: Path,
    seed: int,
    *,
    years=YEARS,
    regions=UNITS,
    gradient_units=None,
    matrix=None,
    coefficient_dim="coefficient",
    covariance_dims=None,
    stored_name="rebased",
) -> None:
    """A gradient file: the gradient, the covariance over the coefficient
    dimension twice, and the variance the two give, all as float32."""
    matrix = covariance() if matrix is None else matrix
    values = np.random.default_rng(seed).normal(
        size=(N_COEFFICIENTS, len(years), len(regions))
    )
    values = values.astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("year", len(years))
        ds.createDimension("region", len(regions))
        ds.createDimension(coefficient_dim, N_COEFFICIENTS)
        ds.createDimension("other", N_COEFFICIENTS - 1)
        ds.createVariable("year", "i4", ("year",))[:] = years
        labels = ds.createVariable("regions", str, ("region",))
        for i, name in enumerate(regions):
            labels[i] = name
        gradient = ds.createVariable(
            "rebased_bcde", "f4", (coefficient_dim, "year", "region")
        )
        gradient[:] = values
        if gradient_units is not None:
            gradient.units = gradient_units
        covariance_dims = covariance_dims or (coefficient_dim, coefficient_dim)
        held = ds.createVariable("vcv", "f4", covariance_dims)
        held[:] = matrix[: held.shape[0], : held.shape[1]]
        stored = ds.createVariable(stored_name, "f4", ("year", "region"))
        stored[:] = np.einsum(
            "cyr,cd,dyr->yr",
            values.astype("float64"),
            matrix.astype("float64"),
            values.astype("float64"),
        )
        stored.units = "kWh/pc"


def write_central(
    path: Path, seed: int, *, years=YEARS, regions=UNITS, units="kWh/pc"
) -> None:
    """A central file: the point estimate by year and region."""
    values = np.random.default_rng(seed).normal(
        loc=5.0, size=(len(years), len(regions))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("year", len(years))
        ds.createDimension("region", len(regions))
        ds.createVariable("year", "i4", ("year",))[:] = years
        labels = ds.createVariable("regions", str, ("region",))
        for i, name in enumerate(regions):
            labels[i] = name
        value = ds.createVariable("rebased", "f4", ("year", "region"))
        value[:] = values.astype("float32")
        if units is not None:
            value.units = units


def build(root: Path) -> dict:
    """The two trees, the weights, the two join tables and the model
    weights under ``root``, and the config that reads them, as a dict."""
    weights = pipeline_tests._weights_artifact(root, ["T1", "T2"])
    for i, values in enumerate(itertools.product(*LEVELS.values())):
        write_gradient(root.joinpath("gradient", *values, FILENAME), 10 * i)
        write_gradient(root.joinpath("gradient", *values, SUBTRACT), 10 * i + 1)
        write_central(root.joinpath("central", *values, FILENAME), 10 * i + 2)
        write_central(root.joinpath("central", *values, SUBTRACT), 10 * i + 3)
    pd.DataFrame(
        [
            {
                "region": u,
                "year": y,
                "ssp": "SSP3",
                "pop": 100.0 * (1 + int(u[1])) + y - 2018,
            }
            for u in UNITS
            for y in YEARS
        ]
    ).to_parquet(root / "pop.parquet", index=False)
    pd.DataFrame(
        [
            {"region": u, "year": y, "usd": 0.05 * int(u[1]) + 0.001 * (y - 2018)}
            for u in UNITS
            for y in YEARS
        ]
    ).to_parquet(root / "price.parquet", index=False)
    (root / "models.tsv").write_text(
        "model\tweight\nm1\t0.2\nm2\t0.5\nmodel_three\t0.3\n"
    )
    return {
        "delta": {
            "gradient_col": "rebased_bcde",
            "coefficient_dim": "coefficient",
            "covariance_col": "vcv",
            "stored_variance_col": "rebased",
            "gradient_units_stated": False,
        },
        "roots": ROOTS,
        "tree": {
            "levels": list(LEVELS),
            "expect": copy.deepcopy(LEVELS),
            "gradient": {
                "root": str(root / "gradient"),
                "filename": FILENAME,
                "subtract_filename": SUBTRACT,
            },
            "central": {
                "root": str(root / "central"),
                "filename": FILENAME,
                "subtract_filename": SUBTRACT,
            },
        },
        "data": {
            "format": "netcdf",
            "region_dim": "region",
            "region_labels": "regions",
            "value_col": "rebased",
            "kind": "extensive",
            "version": pipeline_tests.SOURCE_VERSION,
            "units_stated": "kWh/pc",
            "units": "GJ per capita",
        },
        "weights": {"dir": str(weights), "weight": "area"},
        "join": [
            {
                "name": "pop",
                "path": str(root / "pop.parquet"),
                "format": "parquet",
                "value": "pop",
                "keys": {"region": "unit_id", "year": "year", "ssp": "ssp"},
                "at": "source",
            },
            {
                "name": "price",
                "path": str(root / "price.parquet"),
                "format": "parquet",
                "value": "usd",
                "keys": {"region": "unit_id", "year": "year"},
                "at": "source",
            },
        ],
        "step": [
            {"op": "multiply", "by": "pop", "at": "source"},
            {"op": "divide", "constant": 0.0036, "at": "source"},
            {"op": "multiply", "by": "price", "at": "source"},
            {"op": "multiply", "constant": 1.273526, "at": "source"},
        ],
        "targets": {"people": "pop", "no_people": "leave out", "no_people_by": "join"},
        "stats": {
            "sample_dims": ["gcm"],
            "time_col": "year",
            "windows": [[2020, 2022], [2024, 2025], [2025, 2025]],
            "include_mean": True,
            "quantiles": [0.05, 0.5, 0.95],
            "model_weights": str(root / "models.tsv"),
            "model_weight_level": "gcm",
            "model_weight_names": {"m3": "model_three"},
        },
        "output": {"dir": str(root / "out"), "stem": "delta"},
    }


def planned(raw: dict) -> delta.DeltaPlan:
    return delta.plan_delta(delta.DeltaPipelineConfig.model_validate(raw))


def leaf_file(root: Path, tree: str, name: str = FILENAME) -> Path:
    return root.joinpath(tree, *LEAF.split("/"), name)


class TestAPlan:
    def test_a_run_whose_files_and_tables_agree_is_planned(self, tmp_path):
        plan = planned(build(tmp_path))
        assert plan.refusals == []
        assert [leaf.name for leaf in plan.leaves] == [
            "rcp85/m1/low/SSP3",
            "rcp85/m2/low/SSP3",
            "rcp85/m3/low/SSP3",
        ]
        assert plan.years == [2020, 2021, 2022, 2024, 2025]
        assert not (tmp_path / "out").exists()

    def test_the_plan_says_what_it_read(self, tmp_path):
        said = planned(build(tmp_path)).summary()
        assert said.startswith("3 leaves, 5 years\n")
        assert (
            "2 regions, coefficients [4], 1 covariance over the gradient files" in said
        )
        assert "per_source, 2 targets, source key unit_id" in said
        assert "rows the run takes and the table lacks: 0" in said
        assert (
            "3 members of gcm, rescaled to sum to one in each target and window" in said
        )

    def test_a_run_that_takes_no_difference_reads_two_files_a_leaf(self, tmp_path):
        raw = build(tmp_path)
        for tree in ("gradient", "central"):
            del raw["tree"][tree]["subtract_filename"]
            for path in (tmp_path / tree).rglob(SUBTRACT):
                path.unlink()
        plan = planned(raw)
        assert plan.refusals == []
        assert plan.leaves[0].gradient_subtract is None


def _no_central_file(root, raw):
    leaf_file(root, "central").unlink()


def _no_gradient_histclim(root, raw):
    leaf_file(root, "gradient", SUBTRACT).unlink()


def _a_year_short(root, raw):
    write_gradient(leaf_file(root, "gradient", SUBTRACT), 7, years=YEARS[:-2])


def _other_regions(root, raw):
    write_central(leaf_file(root, "central"), 7, regions=UNITS[::-1])


def _another_covariance(root, raw):
    matrix = covariance()
    matrix[0, 0] *= 2
    write_gradient(leaf_file(root, "gradient", SUBTRACT), 7, matrix=matrix)


def _other_units_stated(root, raw):
    write_central(leaf_file(root, "central"), 7, units="GJ/pc")


def _no_units_stated(root, raw):
    write_central(leaf_file(root, "central"), 7, units=None)


def _the_gradient_states_units(root, raw):
    write_gradient(leaf_file(root, "gradient"), 7, gradient_units="GJ/pc")


def _a_year_twice(root, raw):
    write_central(leaf_file(root, "central"), 7, years=[2018, *YEARS[:-1]])


def _a_year_missing_its_value(root, raw):
    with netCDF4.Dataset(leaf_file(root, "central"), "a") as ds:
        ds.variables["year"][0] = np.ma.masked


def _a_file_that_is_no_netcdf(root, raw):
    leaf_file(root, "central").write_bytes(b"not a NetCDF file")


def _a_value_under_another_name(root, raw):
    raw["data"]["value_col"] = "impact"


def _coefficients_under_another_name(root, raw):
    for path in (root / "gradient").rglob("*.nc4"):
        write_gradient(path, 7, coefficient_dim="coef")


def _a_gradient_over_other_dimensions(root, raw):
    raw["delta"]["gradient_col"] = "vcv"


def _a_covariance_that_is_not_square(root, raw):
    for name in (FILENAME, SUBTRACT):
        write_gradient(
            leaf_file(root, "gradient", name),
            7,
            covariance_dims=("coefficient", "other"),
        )


def _a_leaf_over_other_regions(root, raw):
    for i, (tree, name) in enumerate(
        itertools.product(("gradient", "central"), (FILENAME, SUBTRACT))
    ):
        write = write_gradient if tree == "gradient" else write_central
        write(leaf_file(root, tree, name), 7 + i, regions=["u1", "u3"])


def _no_people_under_a_level(root, raw):
    table = pd.read_parquet(root / "pop.parquet")
    table.loc[table["year"] == 2025, "ssp"] = "SSP2"
    table.to_parquet(root / "pop.parquet", index=False)


def _no_price_in_a_year(root, raw):
    table = pd.read_parquet(root / "price.parquet")
    table[table["year"] != 2025].to_parquet(root / "price.parquet", index=False)


def _no_price_for_a_source(root, raw):
    table = pd.read_parquet(root / "price.parquet")
    table[table["region"] != "u2"].to_parquet(root / "price.parquet", index=False)


def _a_model_with_no_weight(root, raw):
    del raw["stats"]["model_weight_names"]["m3"]


def _weights_of_the_other_kind(root, raw):
    raw["data"]["kind"] = "intensive"


def _sources_of_another_version(root, raw):
    raw["data"]["version"] = "another"


def _a_weight_the_table_does_not_have(root, raw):
    raw["weights"]["weight"] = "pop"


def _no_weights_at_the_path(root, raw):
    raw["weights"]["dir"] = str(root / "no_weights")


def _no_table_at_a_join_s_path(root, raw):
    raw["join"][1]["path"] = str(root / "no_price.parquet")


def _no_model_weights_at_the_path(root, raw):
    raw["stats"]["model_weights"] = str(root / "no_models.tsv")


def _a_weighted_row_no_model_takes(root, raw):
    (root / "models.tsv").write_text(
        "model\tweight\nm1\t0.2\nm2\t0.5\nmodel_three\t0.2\nm4\t0.1\n"
    )


def _a_join_on_what_only_a_leaf_holds(root, raw):
    table = pd.read_parquet(root / "price.parquet").assign(sector="all")
    table.to_parquet(root / "price.parquet", index=False)
    raw["join"][1]["keys"]["sector"] = "sector"


def _every_source_left_out(root, raw):
    raw["sources"] = {"left_out": [{"id": u, "why": "no price"} for u in UNITS]}


def _a_source_the_leaves_do_not_hold(root, raw):
    raw["sources"] = {"left_out": [{"id": "u9", "why": "no price"}]}


def _a_gradient_file_in_the_central_tree(root, raw):
    write_gradient(leaf_file(root, "central"), 7)


def _a_central_file_in_the_gradient_tree(root, raw):
    write_central(leaf_file(root, "gradient", SUBTRACT), 7)


def _a_central_file_that_holds_the_gradient_too(root, raw):
    """The point estimate stays as it was written, and the file gains a
    variable under the gradient's name."""
    with netCDF4.Dataset(leaf_file(root, "central"), "a") as ds:
        ds.createDimension("coefficient", N_COEFFICIENTS)
        held = ds.createVariable(
            "rebased_bcde", "f4", ("coefficient", "year", "region")
        )
        held[:] = 0.0


def _a_point_estimate_and_the_gradient_under_two_names(root, raw):
    """The stored variance goes under a name of its own, so what the
    central file holds under the point estimate's name can only be a
    point estimate, and the file gains the gradient."""
    raw["delta"]["stored_variance_col"] = "variance"
    for path in (root / "gradient").rglob("*.nc4"):
        write_gradient(path, 7, stored_name="variance")
    _a_central_file_that_holds_the_gradient_too(root, raw)


def _the_central_tree_is_the_gradient_tree(root, raw):
    raw["tree"]["central"]["root"] = raw["tree"]["gradient"]["root"]


def _the_gradient_tree_is_the_central_tree(root, raw):
    raw["tree"]["gradient"]["root"] = raw["tree"]["central"]["root"]


def _the_two_trees_exchanged(root, raw):
    tree = raw["tree"]
    tree["central"]["root"], tree["gradient"]["root"] = (
        tree["gradient"]["root"],
        tree["central"]["root"],
    )


NO_SETTING = (
    r"No setting reads a file that holds the gradient as a file of point "
    r"estimates, whatever else it holds\. tree\.central has to name files of "
    r"point estimates that do not hold it\.$"
)
A_GRADIENT_FILE = (
    r"holds rebased_bcde, which delta\.gradient_col names as the gradient, so it "
    r"is a gradient file\. delta\.stored_variance_col says the rebased of a "
    r"gradient file is the variance it stores, and not a point estimate\. " + NO_SETTING
)
NO_GRADIENT_FILE = (
    r"holds no variable rebased_bcde, which delta\.gradient_col names as the "
    r"gradient\. Either tree\.gradient names files that are not gradient files, "
    r"or the gradient goes under another name in them\."
)


REFUSED = {
    "a leaf the central tree lacks": (
        _no_central_file,
        rf"leaf {LEAF}: the central tree's file is not at .*central/{LEAF}/{FILENAME}\. "
        r"Every leaf tree\.expect declares has to be in the central tree\.",
    ),
    "a histclim file the gradient tree lacks": (
        _no_gradient_histclim,
        rf"leaf {LEAF}: the gradient tree's histclim file is not at .* in the gradient tree\.",
    ),
    "a window year a leaf lacks": (
        _a_year_short,
        rf"leaf {LEAF}: the gradient tree's histclim file, .*, lacks the years \[2025\] "
        r"that the windows take\. Its years run 2018 to 2024\.",
    ),
    "regions in another order": (
        _other_regions,
        rf"leaf {LEAF}: the central tree's file holds other regions, or the same in another order",
    ),
    "two covariances in one leaf": (
        _another_covariance,
        rf"leaf {LEAF}: its two gradient files hold different covariances",
    ),
    "units stated that are not the ones declared": (
        _other_units_stated,
        r"states 'GJ/pc' for rebased, and data\.units_stated declares 'kWh/pc'",
    ),
    "units no longer stated": (
        _no_units_stated,
        r"states no units for rebased, and data\.units_stated declares 'kWh/pc'",
    ),
    "a gradient that starts stating units": (
        _the_gradient_states_units,
        r"states 'GJ/pc' for rebased_bcde, and delta\.gradient_units_stated declares no units",
    ),
    "a year twice in a file": (
        _a_year_twice,
        rf"leaf {LEAF}: the central tree's file, .*, holds a year twice\.",
    ),
    "a year with no value": (
        _a_year_missing_its_value,
        rf"leaf {LEAF}: the central tree's file, .*, is refused, since its year has a missing value\.",
    ),
    "a file that is no NetCDF": (
        _a_file_that_is_no_netcdf,
        rf"leaf {LEAF}: the central tree's file, .*, is refused, since it cannot be read",
    ),
    "a people count lacking under a level": (
        _no_people_under_a_level,
        r"join 'pop': .*pop\.parquet has no value for 2 rows the run takes \(first: "
        r"\{'region': 'u1', 'year': 2025, 'ssp': 'SSP3'\}\)",
    ),
    "a price lacking for a year the run takes": (
        _no_price_in_a_year,
        r"join 'price': .*price\.parquet has no value for 2 rows the run takes \(first: "
        r"\{'region': 'u1', 'year': 2025\}\)\. Add them to the table, or name the source in "
        r"\[\[sources\.left_out\]\] with its reason\.",
    ),
    "a source with no price that is not named": (
        _no_price_for_a_source,
        r"join 'price': .* has no value for 5 rows the run takes \(first: "
        r"\{'region': 'u2', 'year': 2020\}\)",
    ),
    "a model with no row in the weights": (
        _a_model_with_no_weight,
        r"the model weights at .*models\.tsv: .*m3",
    ),
    "weights of the other kind": (
        _weights_of_the_other_kind,
        r"the weights at .*weights_out: ",
    ),
    "sources of another version": (
        _sources_of_another_version,
        r"the weights at .*weights_out: .*another",
    ),
    "a weight the table does not have": (
        _a_weight_the_table_does_not_have,
        r"the weights at .*weights_out: weight 'pop' is not in the weights at .* "
        r"\(it has \['area'\]\)",
    ),
    "no weights at the path": (
        _no_weights_at_the_path,
        r"the weights at .*no_weights: ",
    ),
    "no table at a join's path": (
        _no_table_at_a_join_s_path,
        r"join 'price': .*no_price\.parquet",
    ),
    "no model weights at the path": (
        _no_model_weights_at_the_path,
        r"the model weights at .*no_models\.tsv: ",
    ),
    "a row with weight that no model takes": (
        _a_weighted_row_no_model_takes,
        r"the model weights at .*models\.tsv: 1 row of the model weights file "
        r".*models\.tsv is taken by no member: 'm4' with weight 0\.1\.",
    ),
    "a join on what only a leaf holds": (
        _a_join_on_what_only_a_leaf_holds,
        r"join 'price': its keys .* name a dimension the run does not know before a leaf is read",
    ),
    "every source left out": (
        _every_source_left_out,
        r"sources\.left_out names every region the leaves hold, which leaves the run no source\.",
    ),
    "a source left out that the leaves do not hold": (
        _a_source_the_leaves_do_not_hold,
        r"sources\.left_out names \['u9'\], which the leaves do not hold",
    ),
    "a gradient file in the central tree": (
        _a_gradient_file_in_the_central_tree,
        rf"leaf {LEAF}: the central tree's file, .*central/{LEAF}/{FILENAME}, "
        + A_GRADIENT_FILE,
    ),
    "a central file in the gradient tree": (
        _a_central_file_in_the_gradient_tree,
        rf"leaf {LEAF}: the gradient tree's histclim file, "
        rf".*gradient/{LEAF}/{SUBTRACT}, " + NO_GRADIENT_FILE,
    ),
    "a central file that holds the gradient too": (
        _a_central_file_that_holds_the_gradient_too,
        rf"leaf {LEAF}: the central tree's file, .*central/{LEAF}/{FILENAME}, "
        + A_GRADIENT_FILE,
    ),
    "a point estimate and the gradient under two names in one file": (
        _a_point_estimate_and_the_gradient_under_two_names,
        rf"leaf {LEAF}: the central tree's file, .*central/{LEAF}/{FILENAME}, "
        r"holds rebased_bcde, which delta\.gradient_col names as the gradient, so "
        r"it is a gradient file\. " + NO_SETTING,
    ),
}


class TestRefusedBeforeALeafIsRead:
    @pytest.mark.parametrize("case", list(REFUSED))
    def test_the_plan_names_what_it_refuses(self, tmp_path, case):
        change, match = REFUSED[case]
        raw = build(tmp_path)
        change(tmp_path, raw)
        plan = planned(raw)
        assert len(plan.refusals) == 1, plan.refusals
        assert pd.Series(plan.refusals).str.contains(match, regex=True).all(), (
            plan.refusals
        )
        assert "REFUSED: " + plan.refusals[0] in plan.summary()

    @pytest.mark.parametrize(
        "change, match, refused",
        [
            (
                _a_value_under_another_name,
                r"is refused, since it has no variable \['impact'\]\.",
                6,
            ),
            (
                _coefficients_under_another_name,
                r"is refused, since it has no dimension 'coefficient'\.",
                6,
            ),
            (
                _a_gradient_over_other_dimensions,
                r"holds vcv over \['coefficient', 'coefficient'\], not over "
                r"\['coefficient', 'region', 'year'\]\.",
                6,
            ),
        ],
    )
    def test_a_name_the_files_do_not_have_is_refused_in_each(
        self, tmp_path, change, match, refused
    ):
        raw = build(tmp_path)
        change(tmp_path, raw)
        refusals = planned(raw).refusals
        assert len(refusals) == refused, refusals
        assert pd.Series(refusals).str.contains(match, regex=True).all(), refusals

    def test_a_covariance_that_is_not_square_is_refused_in_each_file(self, tmp_path):
        raw = build(tmp_path)
        _a_covariance_that_is_not_square(tmp_path, raw)
        refusals = planned(raw).refusals
        assert len(refusals) == 2, refusals
        assert all(
            r.startswith(f"leaf {LEAF}: the gradient tree's")
            and r.endswith("holds a covariance of shape [4, 3] for 4 coefficients.")
            for r in refusals
        )

    @pytest.mark.parametrize(
        "change, match, refused",
        [
            (_the_central_tree_is_the_gradient_tree, A_GRADIENT_FILE, 6),
            (_the_gradient_tree_is_the_central_tree, NO_GRADIENT_FILE, 6),
        ],
    )
    def test_a_tree_named_for_the_other_is_refused_in_each_file(
        self, tmp_path, change, match, refused
    ):
        """In these trees, as in energy's, the point estimate and the
        variance a gradient file stores go under one name with the same
        dimensions and units. Only the gradient tells the files apart."""
        raw = build(tmp_path)
        change(tmp_path, raw)
        refusals = planned(raw).refusals
        assert len(refusals) == refused, refusals
        assert pd.Series(refusals).str.contains(match, regex=True).all(), refusals

    def test_the_two_trees_exchanged_are_refused_in_every_file(self, tmp_path):
        raw = build(tmp_path)
        _the_two_trees_exchanged(tmp_path, raw)
        refusals = pd.Series(planned(raw).refusals)
        assert len(refusals) == 12, list(refusals)
        of_central = refusals.str.contains("the central tree's")
        assert of_central.sum() == 6
        assert refusals[of_central].str.contains(A_GRADIENT_FILE, regex=True).all()
        assert refusals[~of_central].str.contains(NO_GRADIENT_FILE, regex=True).all()

    def test_one_path_named_in_both_trees_is_asked_as_each(self, tmp_path):
        """A file is described once for each thing it is in its leaf,
        by one reader and by several, whichever answers last."""
        raw = build(tmp_path)
        _the_central_tree_is_the_gradient_tree(tmp_path, raw)
        alone = planned(raw)
        assert [r.split(":")[1].split(",")[0].strip() for r in alone.refusals] == [
            "the central tree's file",
            "the central tree's histclim file",
        ] * 3
        raw["run"] = {"n_workers": 2}
        assert planned(raw).summary() == alone.summary()

    def test_a_gradient_file_is_refused_as_a_central_one_whatever_it_stores(
        self, tmp_path
    ):
        """Where the stored variance goes under a name of its own, the
        refusal does not say what the point estimate's name holds."""
        raw = build(tmp_path)
        raw["delta"]["stored_variance_col"] = "variance"
        for path in (tmp_path / "gradient").rglob("*.nc4"):
            write_gradient(path, 7, stored_name="variance")
        assert planned(raw).refusals == []
        _the_central_tree_is_the_gradient_tree(tmp_path, raw)
        refusals = planned(raw).refusals
        assert len(refusals) == 6, refusals
        assert all(
            r.endswith(
                "holds rebased_bcde, which delta.gradient_col names as the "
                "gradient, so it is a gradient file. No setting reads a file "
                "that holds the gradient as a file of point estimates, whatever "
                "else it holds. tree.central has to name files of point "
                "estimates that do not hold it."
            )
            for r in refusals
        )

    def test_a_covariance_the_files_do_not_hold_is_refused_in_each(self, tmp_path):
        raw = build(tmp_path)
        raw["delta"]["covariance_col"] = "absent"
        refusals = planned(raw).refusals
        assert len(refusals) == 6, refusals
        assert all(
            r.endswith("is refused, since it has no variable ['absent'].")
            for r in refusals
        )

    def test_weights_whose_source_is_two_columns_are_refused(
        self, tmp_path, monkeypatch
    ):
        """A region of a leaf is one value, so a grid's weights do not
        fit. The pipeline tests' weights have one key, and this gives
        them two."""
        raw = build(tmp_path)
        load = delta._load_hashed

        def two_keys(cls, directory, stem):
            artifact, hashes = load(cls, directory, stem)
            schema = dataclasses.replace(
                artifact.schema,
                source_units=SourceUnits.from_string_ids(["lat", "lon"]),
            )
            return dataclasses.replace(artifact, schema=schema), hashes

        monkeypatch.setattr(delta, "_load_hashed", two_keys)
        (refusal,) = planned(raw).refusals
        assert "the source key of" in refusal and "is ['lat', 'lon']" in refusal

    def test_a_leaf_over_other_regions_than_the_first_is_refused(self, tmp_path):
        raw = build(tmp_path)
        _a_leaf_over_other_regions(tmp_path, raw)
        (refusal,) = planned(raw).refusals
        assert refusal.startswith(
            f"leaf {LEAF} holds other regions than leaf rcp85/m1/low/SSP3. "
        )

    def test_the_same_regions_in_another_order_are_one_set(self, tmp_path):
        """Across leaves, where no file is taken off another."""
        raw = build(tmp_path)
        for i, (tree, name) in enumerate(
            itertools.product(("gradient", "central"), (FILENAME, SUBTRACT))
        ):
            write = write_gradient if tree == "gradient" else write_central
            write(leaf_file(tmp_path, tree, name), 7 + i, regions=UNITS[::-1])
        assert planned(raw).refusals == []

    def test_the_files_are_read_alike_by_several_readers(self, tmp_path, monkeypatch):
        raw = build(tmp_path)
        _a_year_short(tmp_path, raw)
        alone = planned(raw)
        started = []
        waves = delta.run_in_waves

        def counted(*args, **kwargs):
            started.append(kwargs["n_workers"])
            return waves(*args, **kwargs)

        monkeypatch.setattr(delta, "run_in_waves", counted)
        raw["run"] = {"n_workers": 2}
        assert planned(raw).summary() == alone.summary()
        # the readers were started, or the two plans are one path twice
        assert started == [2]
        assert len(alone.refusals) == 1

    def test_a_source_with_no_price_passes_once_it_is_named(self, tmp_path):
        """The refusal's own instruction, followed."""
        raw = build(tmp_path)
        _no_price_for_a_source(tmp_path, raw)
        raw["sources"] = {"left_out": [{"id": "u2", "why": "no price"}]}
        plan = planned(raw)
        assert plan.refusals == []
        assert "source u2 is left out: no price" in plan.summary()

    def test_every_leaf_that_lacks_a_year_is_named(self, tmp_path):
        raw = build(tmp_path)
        raw["stats"]["windows"] = [[2025, 2027]]
        refusals = planned(raw).refusals
        of_leaves = [r for r in refusals if r.startswith("leaf ")]
        assert len(of_leaves) == 12
        assert all("lacks the years [2027]" in r for r in of_leaves)
        assert {r.split(":")[0] for r in of_leaves} == {
            f"leaf rcp85/{m}/low/SSP3" for m in ("m1", "m2", "m3")
        }
        # the two tables stop in 2026 as the files do, and each says so
        assert sorted(r.split(":")[0] for r in refusals if r not in of_leaves) == [
            "join 'pop'",
            "join 'price'",
        ]


def _step(**step):
    def change(raw):
        raw["step"] = [{"at": "source", **step}]

    return change


def _set(*keys, value):
    def change(raw):
        block = raw
        for key in keys[:-1]:
            block = block[key]
        block[keys[-1]] = value

    return change


def _drop(*keys):
    def change(raw):
        block = raw
        for key in keys[:-1]:
            block = block[key]
        del block[keys[-1]]

    return change


NOT_A_CONFIG = {
    "a point estimate under the gradient's name": (
        _set("delta", "gradient_col", value="rebased"),
        r"delta\.gradient_col and data\.value_col are both 'rebased'\. A delta run "
        r"tells a gradient file from a file of point estimates by the name of the "
        r"gradient, so the point estimate cannot go under it\.",
    ),
    "a step that takes an exponential": (
        _step(op="exp"),
        r"step 1 \(exp at source\) is not one a gradient passes through",
    ),
    "a step that adds": (
        _step(op="add", constant=1.0),
        r"step 1 \(add at source\) is not one a gradient",
    ),
    "a step that bounds": (
        _step(op="min", constant=1.0),
        r"step 1 \(min at source\) is not one a gradient",
    ),
    "a step that recentres": (
        _step(op="recentre", window=[2020, 2021]),
        r"step 1 \(recentre at source\) is not one",
    ),
    "a step that divides by a column": (
        _step(op="divide", by="pop"),
        r"step 1 \(divide at source\) is not one",
    ),
    "a step at the file": (
        lambda raw: raw.__setitem__(
            "step", [{"op": "multiply", "constant": 2.0, "at": "file"}]
        ),
        r"step 1 \(multiply at file\) is not one a gradient passes through",
    ),
    "a step that reads no join": (
        _step(op="multiply", by="gdp"),
        r"reads 'gdp', which is not a join",
    ),
    "a join that lets a NaN through": (
        lambda raw: raw["join"][1].__setitem__("on_missing", "nan"),
        r"join 'price' declares on_missing = 'nan'\. A cell with no factor has no value",
    ),
    "a join at the file": (
        lambda raw: raw["join"][1].__setitem__("at", "file"),
        r"join 'price' is made at 'file'\. A delta run joins at 'source'",
    ),
    "a key of the statistics a mixture does not have": (
        _set("stats", "quantile_method", value="inverted_cdf"),
        r"stats\.quantile_method\s+Extra inputs are not permitted",
    ),
    "a level mixed that the weights are not of": (
        _set("stats", "sample_dims", value=["ssp"]),
        r"stats\.sample_dims \['ssp'\] is not \[stats\.model_weight_level\] \('gcm'\)",
    ),
    "a level of the weights the tree does not have": (
        lambda raw: raw["stats"].update(
            sample_dims=["model"], model_weight_level="model"
        ),
        r"stats\.model_weight_level 'model' is not one of tree\.levels",
    ),
    "no measure of a target's people": (
        _drop("targets", "no_people_by"),
        r"targets\.no_people_by\s+Field required",
    ),
    "another policy for a target with no people": (
        _set("targets", "no_people", value="keep"),
        r"targets\.no_people\s+Input should be 'leave out'",
    ),
    "people counted by no join": (
        _set("targets", "people", value="gdp"),
        r"targets\.people 'gdp' is not a join",
    ),
    "a difference in one tree only": (
        _drop("tree", "central", "subtract_filename"),
        r"tree\.gradient and tree\.central have to both name a subtract_filename or both name none",
    ),
    "levels declared for one tree": (
        _set("tree", "central", "levels", value=["rcp"]),
        r"tree\.central\.levels\s+Extra inputs are not permitted",
    ),
    "what the gradient states left unsaid": (
        _drop("delta", "gradient_units_stated"),
        r"delta\.gradient_units_stated\s+Field required",
    ),
    "no word on the mean": (
        _drop("stats", "include_mean"),
        r"stats\.include_mean\s+Field required",
    ),
    "a window that ends before it starts": (
        _set("stats", "windows", value=[[2025, 2020]]),
        r"stats\.windows: \[2025, 2020\] starts after it ends",
    ),
    "a file taken off itself": (
        _set("tree", "gradient", "subtract_filename", value=FILENAME),
        r"subtract_filename equals filename",
    ),
    "values declared for a level the tree does not have": (
        _set("tree", "expect", "model", value=["m1"]),
        r"tree\.expect keys .* must match tree\.levels",
    ),
    "a level with no value": (
        _set("tree", "expect", "iam", value=[]),
        r"tree\.expect\.iam must list at least one value",
    ),
    "a value of a level twice": (
        _set("tree", "expect", "gcm", value=["m1", "m1"]),
        r"tree\.expect\.gcm lists a value twice",
    ),
    "a window twice": (
        _set("stats", "windows", value=[[2020, 2021], [2020, 2021]]),
        r"stats\.windows lists a window twice",
    ),
    "a quantile that is not between 0 and 1": (
        _set("stats", "quantiles", value=[0.5, 1.0]),
        r"stats\.quantiles \[1\.0\] are not between 0 and 1",
    ),
    "a quantile twice": (
        _set("stats", "quantiles", value=[0.5, 0.5]),
        r"stats\.quantiles lists a quantile twice",
    ),
    "two joins of one name": (
        lambda raw: raw["join"][1].__setitem__("name", "pop"),
        r"join names \['pop'\] are used twice",
    ),
    "a source left out twice": (
        _set(
            "sources",
            value={"left_out": [{"id": "u2", "why": "a"}, {"id": "u2", "why": "b"}]},
        ),
        r"sources\.left_out names \['u2'\] twice",
    ),
    "a policy for a source with no weight": (
        _set("policies", value={"on_zero_weight": "skip"}),
        r"policies\.on_zero_weight is not a key of a delta run\. A source with no "
        r"weight in any row has no say in a rate, and is listed in the manifest\. "
        r"In a total its value reaches no target, and the run names it in "
        r"\[\[sources\.left_out\]\] with its reason\.",
    ),
    "the same policy with the value it has elsewhere by default": (
        _set("policies", value={"on_zero_weight": "error"}),
        r"policies\.on_zero_weight is not a key of a delta run",
    ),
}


class TestTheConfig:
    @pytest.mark.parametrize("case", list(NOT_A_CONFIG))
    def test_a_config_that_does_not_fit_is_refused_as_it_is_read(self, tmp_path, case):
        change, match = NOT_A_CONFIG[case]
        raw = build(tmp_path)
        change(raw)
        with pytest.raises(ValueError, match=match):
            delta.DeltaPipelineConfig.model_validate(raw)

    def test_the_two_policies_a_delta_run_has_are_read(self, tmp_path):
        raw = build(tmp_path)
        raw["policies"] = {"on_unmatched": "skip", "on_absent_from_data": "skip"}
        cfg = delta.DeltaPipelineConfig.model_validate(raw)
        assert cfg.policies.model_dump() == {
            "on_unmatched": "skip",
            "on_absent_from_data": "skip",
        }

    def test_a_config_that_names_no_policy_refuses_both(self, tmp_path):
        cfg = delta.DeltaPipelineConfig.model_validate(build(tmp_path))
        assert cfg.policies.model_dump() == {
            "on_unmatched": "error",
            "on_absent_from_data": "error",
        }


def _toml(raw: dict, path: Path) -> Path:
    tomlkit = pytest.importorskip("tomlkit")
    path.write_text(tomlkit.dumps(raw))
    return path


class TestTheCommandLine:
    def test_a_dry_run_prints_the_plan(self, tmp_path, capsys):
        config = _toml(build(tmp_path), tmp_path / "delta.toml")
        assert delta.is_delta_config(config)
        assert pipeline_main([str(config), "--dry-run"]) == 0
        assert capsys.readouterr().out.startswith("3 leaves, 5 years\n")

    def test_a_dry_run_of_a_refused_plan_exits_1(self, tmp_path, capsys):
        raw = build(tmp_path)
        _no_central_file(tmp_path, raw)
        config = _toml(raw, tmp_path / "delta.toml")
        assert pipeline_main([str(config), "--dry-run"]) == 1
        assert "REFUSED: leaf rcp85/m2/low/SSP3" in capsys.readouterr().out

    @pytest.mark.parametrize("flag", ["--read-every-leaf", "--verify-leaves"])
    def test_a_flag_of_another_pipeline_is_refused(self, tmp_path, capsys, flag):
        config = _toml(build(tmp_path), tmp_path / "delta.toml")
        with pytest.raises(SystemExit):
            pipeline_main([str(config), "--dry-run", flag])
        assert "a delta run plans from what its files state" in capsys.readouterr().err

    def test_a_relative_path_is_read_from_the_config_s_folder(self, tmp_path):
        raw = build(tmp_path)
        raw["tree"]["gradient"]["root"] = "gradient"
        raw["weights"]["dir"] = "weights_out"
        raw["join"][0]["path"] = "pop.parquet"
        cfg = delta.load_delta_config(_toml(raw, tmp_path / "delta.toml"))
        assert cfg.tree.gradient.root == str((tmp_path / "gradient").resolve())
        assert cfg.weights.dir == str((tmp_path / "weights_out").resolve())
        assert cfg.join[0].path == str((tmp_path / "pop.parquet").resolve())


def test_what_a_delta_run_reads_under_no_declared_root_is_refused(tmp_path):
    raw = build(tmp_path)
    raw.pop("roots")
    with pytest.raises(ValueError, match=r"weights.dir is \S+, which is under no root"):
        delta.DeltaPipelineConfig.model_validate(raw)
