"""Delta-method gradients: aggregation, quadratic form, and the reader.

The synthetic cases are small enough to compute by hand. The point the
module exists for is pinned directly: the variance of a sum through
the quadratic form differs from the sum of variances whenever the
covariance matrix has off-diagonal mass.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.apply import WeightsArtifact, apply_weights
from cil_regionalization import gradients
from cil_regionalization.gradients import (
    aggregate_gradient,
    delta_method,
    read_gradient_leaf,
    window_gradient,
)
from cil_regionalization.schema import OutputSchema, SourceUnits


def _artifact(rows: list[dict]) -> WeightsArtifact:
    frame = pd.DataFrame(rows)
    schema = OutputSchema(
        id_fields=("ISO", "ID_1"),
        weight_names=("pop",),
        source_units=SourceUnits.from_string_ids(["hierid"]),
        normalization="per_source",
    )
    return WeightsArtifact(
        frame=frame,
        schema=schema,
        regions_version="test-targets",
        source_version="test-regions",
        partial_coverage={},
    )


def _two_region_setup():
    # two regions, two targets: region a split 0.75/0.25, region b whole
    art = _artifact(
        [
            {"ISO": "T", "ID_1": 1, "hierid": "a", "popwt": 0.75},
            {"ISO": "T", "ID_1": 2, "hierid": "a", "popwt": 0.25},
            {"ISO": "T", "ID_1": 2, "hierid": "b", "popwt": 1.0},
        ]
    )
    regions = ["a", "b"]
    gradient = np.array([[1.0, 3.0], [2.0, 4.0]])  # coeff x region
    return art, regions, gradient


class TestAggregateGradient:
    def test_the_region_column_is_the_artifact_s_source_key(self):
        """Not a column called hierid, which the code named. It went red on
        that, with a KeyError."""
        art, regions, gradient = _two_region_setup()
        renamed = _artifact(
            art.frame.rename(columns={"hierid": "region"}).to_dict("records")
        )
        renamed = WeightsArtifact(
            frame=renamed.frame,
            schema=OutputSchema(
                id_fields=("ISO", "ID_1"),
                weight_names=("pop",),
                source_units=SourceUnits.from_string_ids(["region"]),
                normalization="per_source",
            ),
            regions_version="test-targets",
            source_version="test-regions",
            partial_coverage={},
        )
        want = aggregate_gradient(art, regions, gradient, weight="pop")
        got = aggregate_gradient(renamed, regions, gradient, weight="pop")
        pd.testing.assert_frame_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])

    def test_the_weight_has_no_default(self):
        """Which weight splits a region is a choice. It went red on the
        default of population."""
        art, regions, gradient = _two_region_setup()
        with pytest.raises(TypeError, match="weight"):
            aggregate_gradient(art, regions, gradient)

    def test_a_source_key_of_two_columns_is_refused(self):
        art, regions, gradient = _two_region_setup()
        two = WeightsArtifact(
            frame=art.frame.assign(part="x"),
            schema=OutputSchema(
                id_fields=("ISO", "ID_1"),
                weight_names=("pop",),
                source_units=SourceUnits.from_string_ids(["hierid", "part"]),
                normalization="per_source",
            ),
            regions_version="test-targets",
            source_version="test-regions",
            partial_coverage={},
        )
        with pytest.raises(ValueError, match=r"source key is \['hierid', 'part'\]"):
            aggregate_gradient(two, regions, gradient, weight="pop")

    def test_extensive_shares_split_the_gradient(self):
        art, regions, gradient = _two_region_setup()
        targets, agg = aggregate_gradient(art, regions, gradient, weight="pop")
        got = {tuple(t): agg[i] for i, t in enumerate(targets.itertuples(index=False))}
        assert np.allclose(got[("T", 1)], [0.75 * 1.0, 0.75 * 2.0])
        assert np.allclose(got[("T", 2)], [0.25 * 1.0 + 3.0, 0.25 * 2.0 + 4.0])

    def test_targets_sum_to_the_total(self):
        art, regions, gradient = _two_region_setup()
        _, agg = aggregate_gradient(art, regions, gradient, weight="pop")
        assert np.allclose(agg.sum(axis=0), gradient.sum(axis=1))

    def test_rate_normalization_is_weighted_mean(self):
        art, regions, gradient = _two_region_setup()
        pop = np.array([100.0, 300.0])
        targets, agg = aggregate_gradient(
            art, regions, gradient, weight="pop", scale=pop, normalize=True
        )
        got = {tuple(t): agg[i] for i, t in enumerate(targets.itertuples(index=False))}
        # target 2: weights a=0.25*100=25, b=1.0*300=300
        expect = (25 * gradient[:, 0] + 300 * gradient[:, 1]) / 325
        assert np.allclose(got[("T", 2)], expect)
        # target 1 has only region a, so the mean is region a's gradient
        assert np.allclose(got[("T", 1)], gradient[:, 0])

    def test_region_without_weight_rows_raises(self):
        art, regions, gradient = _two_region_setup()
        with pytest.raises(ValueError, match="no weight rows"):
            aggregate_gradient(
                art,
                regions + ["c"],
                np.hstack([gradient, [[5.0], [6.0]]]),
                weight="pop",
            )

    def test_wrong_scale_shape_raises(self):
        art, regions, gradient = _two_region_setup()
        with pytest.raises(ValueError, match="scale has shape"):
            aggregate_gradient(
                art, regions, gradient, weight="pop", scale=np.ones(3), normalize=True
            )


def _with_a_weightless_target():
    """Region a goes whole to target 1 and has a row in target 3 with no
    weight. Region b is split between 2 and 3, its row in 3 without a
    weight. So target 3 has rows and no weight at all, and target 2 has
    a row with no weight beside one with."""
    art = _artifact(
        [
            {"ISO": "T", "ID_1": 1, "hierid": "a", "popwt": 1.0},
            {"ISO": "T", "ID_1": 3, "hierid": "a", "popwt": 0.0},
            {"ISO": "T", "ID_1": 2, "hierid": "b", "popwt": 1.0},
            {"ISO": "T", "ID_1": 2, "hierid": "a", "popwt": float("nan")},
            {"ISO": "T", "ID_1": 3, "hierid": "b", "popwt": float("nan")},
        ]
    )
    return art, ["a", "b"], np.array([[1.0, 3.0], [2.0, 4.0]])


class TestATargetWithNoWeight:
    def test_it_is_left_out(self):
        """It went red with target 3 returned as a row of zeros, which a
        variance takes for certainty."""
        art, regions, gradient = _with_a_weightless_target()
        targets, agg = aggregate_gradient(art, regions, gradient, weight="pop")
        assert [tuple(t) for t in targets.itertuples(index=False)] == [
            ("T", 1),
            ("T", 2),
        ]
        assert agg.shape == (2, 2)

    def test_a_row_with_no_weight_takes_nothing_from_its_target(self):
        """It went red with target 2 all NaN, from region a's row there."""
        art, regions, gradient = _with_a_weightless_target()
        targets, agg = aggregate_gradient(art, regions, gradient, weight="pop")
        got = {tuple(t): agg[i] for i, t in enumerate(targets.itertuples(index=False))}
        assert got[("T", 1)].tolist() == [1.0, 2.0]
        assert got[("T", 2)].tolist() == [3.0, 4.0]

    def test_its_targets_and_sums_are_those_apply_weights_gives(self):
        """Each coefficient taken as a value through `apply_weights`. It
        went red with one target more in the gradient's."""
        art, regions, gradient = _with_a_weightless_target()
        targets, agg = aggregate_gradient(art, regions, gradient, weight="pop")
        long = pd.DataFrame(
            {
                "hierid": regions * 2,
                "coefficient": [0, 0, 1, 1],
                "value": gradient.reshape(-1),
            }
        )
        applied = apply_weights(
            art, long, kind="extensive", weight="pop", data_version="test-regions"
        ).frame
        wide = applied.pivot(
            index=["ISO", "ID_1"], columns="coefficient", values="value"
        )
        ours = pd.DataFrame(agg, index=pd.MultiIndex.from_frame(targets))
        assert sorted(wide.index) == sorted(ours.index)
        assert wide.loc[ours.index].to_numpy().tolist() == ours.to_numpy().tolist()


class TestWindowGradient:
    def _stack(self):
        years = np.array([2040, 2041, 2042, 2043])
        # year x coefficient x region, value = year offset * 10 + c + r
        g = np.array(
            [[[10 * k + c + r for r in range(3)] for c in range(2)] for k in range(4)],
            dtype=float,
        )
        return years, g

    def test_bounds_are_inclusive(self):
        years, g = self._stack()
        out = window_gradient(g, years, (2041, 2042))
        assert out.shape == (2, 3)
        assert np.allclose(out, (g[1] + g[2]) / 2)

    def test_single_year_window_is_that_year(self):
        years, g = self._stack()
        assert np.allclose(window_gradient(g, years, (2043, 2043)), g[3])

    def test_commutes_with_aggregation(self):
        art, regions, _ = _two_region_setup()
        years = np.array([2000, 2001, 2002])
        rng = np.random.default_rng(0)
        g = rng.normal(size=(3, 2, 2))
        first = aggregate_gradient(
            art, regions, window_gradient(g, years, (2000, 2002)), weight="pop"
        )[1]
        stacked = np.stack(
            [aggregate_gradient(art, regions, gy, weight="pop")[1] for gy in g]
        )
        after = window_gradient(stacked, years, (2000, 2002))
        assert np.allclose(first, after)

    def test_nan_drops_out_of_the_mean(self):
        years = np.array([1, 2])
        g = np.array([[1.0, np.nan], [np.nan, np.nan]])
        out = window_gradient(g, years, (1, 2))
        assert out[0] == pytest.approx(1.0)
        assert np.isnan(out[1])

    def test_empty_window_raises(self):
        years, g = self._stack()
        with pytest.raises(ValueError, match="selects no years"):
            window_gradient(g, years, (2050, 2059))

    def test_reversed_window_raises(self):
        years, g = self._stack()
        with pytest.raises(ValueError, match="after window end"):
            window_gradient(g, years, (2043, 2040))

    def test_misaligned_years_raise(self):
        years, g = self._stack()
        with pytest.raises(ValueError, match="years were given"):
            window_gradient(g, years[:3], (2040, 2043))
        with pytest.raises(ValueError, match="duplicates"):
            window_gradient(g, [2040, 2040, 2041, 2042], (2040, 2043))


class TestDeltaMethod:
    def test_variance_is_quadratic_form(self):
        G = np.array([[1.0, 2.0], [3.0, 0.0]])
        V = np.array([[2.0, 1.0], [1.0, 4.0]])
        out = delta_method(G, V)
        # g=(1,2): 1*2*1 + 2*1*2*1 + 4*4 = 22
        assert out["sd"].iloc[0] == pytest.approx(np.sqrt(22.0))
        assert out["sd"].iloc[1] == pytest.approx(np.sqrt(9.0 * 2.0))

    def test_mean_is_gradient_times_coefficients(self):
        G = np.array([[1.0, 2.0]])
        out = delta_method(G, np.eye(2), coefficients=np.array([10.0, -1.0]))
        assert out["mean"].iloc[0] == pytest.approx(8.0)

    def test_correlation_changes_the_aggregate_spread(self):
        # two regions with identical gradients: the correct aggregate sd
        # is twice the per-region sd, not sqrt(2) times it
        art = _artifact(
            [
                {"ISO": "T", "ID_1": 1, "hierid": "a", "popwt": 1.0},
                {"ISO": "T", "ID_1": 1, "hierid": "b", "popwt": 1.0},
            ]
        )
        g = np.array([[1.0, 1.0]])
        V = np.array([[1.0]])
        _, agg = aggregate_gradient(art, ["a", "b"], g, weight="pop")
        correct = float(delta_method(agg, V)["sd"].iloc[0])
        per_region_var = np.einsum("cr,cd,dr->r", g, V, g)
        naive = float(np.sqrt(per_region_var.sum()))
        assert correct == pytest.approx(2.0)
        assert naive == pytest.approx(np.sqrt(2.0))
        assert correct > naive

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="covariance matrix"):
            delta_method(np.ones((1, 3)), np.eye(2))
        with pytest.raises(ValueError, match="coefficient vector"):
            delta_method(np.ones((1, 2)), np.eye(2), coefficients=np.ones(3))


class TestReader:
    def test_roundtrip_with_duplicate_vcv_dimension(self, tmp_path):
        netCDF4 = pytest.importorskip("netCDF4")
        p = tmp_path / "leaf.nc4"
        with netCDF4.Dataset(p, "w") as ds:
            ds.createDimension("coefficient", 2)
            ds.createDimension("year", 3)
            ds.createDimension("region", 2)
            regions = ds.createVariable("regions", str, ("region",))
            regions[0], regions[1] = "r1", "r2"
            year = ds.createVariable("year", "i4", ("year",))
            year[:] = [2000, 2001, 2002]
            bcde = ds.createVariable(
                "rebased_bcde", "f4", ("coefficient", "year", "region")
            )
            bcde[:] = np.arange(12).reshape(2, 3, 2)
            vcv = ds.createVariable("vcv", "f8", ("coefficient", "coefficient"))
            vcv[:] = np.array([[1.0, 0.5], [0.5, 2.0]])
            reb = ds.createVariable("rebased", "f4", ("year", "region"))
            reb[:] = np.arange(6).reshape(3, 2)
        leaf = read_gradient_leaf(p, year=2001)
        assert leaf.regions == ["r1", "r2"]
        assert leaf.gradient.shape == (2, 2)
        assert np.allclose(leaf.gradient, [[2, 3], [8, 9]])
        assert np.allclose(leaf.vcv, [[1.0, 0.5], [0.5, 2.0]])
        assert np.allclose(leaf.stored_variance, [2, 3])

    def test_missing_year_raises(self, tmp_path):
        netCDF4 = pytest.importorskip("netCDF4")
        p = tmp_path / "leaf.nc4"
        with netCDF4.Dataset(p, "w") as ds:
            ds.createDimension("coefficient", 1)
            ds.createDimension("year", 1)
            ds.createDimension("region", 1)
            regions = ds.createVariable("regions", str, ("region",))
            regions[0] = "r1"
            ds.createVariable("year", "i4", ("year",))[:] = [2000]
            ds.createVariable("rebased_bcde", "f4", ("coefficient", "year", "region"))[
                :
            ] = [[[1.0]]]
            ds.createVariable("vcv", "f8", ("coefficient", "coefficient"))[:] = [[1.0]]
        with pytest.raises(ValueError, match="no year"):
            read_gradient_leaf(p, year=1999)


def _leaf_file(path, *, dims=("coefficient", "year", "region"), fill=None):
    """A gradient file of two coefficients, three years and two regions,
    its gradient laid over ``dims``."""
    netCDF4 = pytest.importorskip("netCDF4")
    sizes = {"coefficient": 2, "year": 3, "region": 2}
    with netCDF4.Dataset(path, "w") as ds:
        for name, size in sizes.items():
            ds.createDimension(name, size)
        regions = ds.createVariable("regions", str, ("region",))
        regions[0], regions[1] = "r1", "r2"
        ds.createVariable("year", "i4", ("year",))[:] = [2000, 2001, 2002]
        bcde = ds.createVariable("rebased_bcde", "f8", dims, fill_value=fill)
        values = np.arange(12.0).reshape(2, 3, 2)
        order = [("coefficient", "year", "region").index(d) for d in dims]
        bcde[:] = np.transpose(values, order)
        ds.createVariable("vcv", "f4", ("coefficient", "coefficient"))[:] = np.array(
            [[1.0, 0.5], [0.5, 2.0]]
        )
        reb = ds.createVariable("rebased", "f8", ("region", "year"), fill_value=fill)
        reb[:] = np.arange(6.0).reshape(3, 2).T
    return path


NAMES = dict(
    variable="rebased_bcde",
    vcv_variable="vcv",
    value_variable="rebased",
    coefficient_dim="coefficient",
    time="year",
    region_labels="regions",
)


class TestOneReading:
    """`read_gradient_leaf` is one year of a `GradientFile`, which a run
    over many years holds open."""

    def test_the_dimensions_are_read_by_name_in_any_order(self, tmp_path):
        first = read_gradient_leaf(_leaf_file(tmp_path / "a.nc4"), year=2001)
        other = read_gradient_leaf(
            _leaf_file(tmp_path / "b.nc4", dims=("region", "year", "coefficient")),
            year=2001,
        )
        assert first.gradient.tolist() == [[2.0, 3.0], [8.0, 9.0]]
        assert other.gradient.tolist() == first.gradient.tolist()
        assert other.stored_variance.tolist() == [2.0, 3.0]

    def test_a_value_the_file_marks_missing_is_nan(self, tmp_path):
        netCDF4 = pytest.importorskip("netCDF4")
        path = _leaf_file(tmp_path / "a.nc4", fill=-9999.0)
        with netCDF4.Dataset(path, "a") as ds:
            ds.variables["rebased_bcde"][1, 1, 0] = np.ma.masked
            ds.variables["rebased"][1, 1] = np.ma.masked
        leaf = read_gradient_leaf(path, year=2001)
        assert np.isnan(leaf.gradient[1, 0]) and leaf.gradient[0].tolist() == [2.0, 3.0]
        assert np.isnan(leaf.stored_variance[1]) and leaf.stored_variance[0] == 2.0

    def test_a_gradient_over_other_dimensions_is_refused(self, tmp_path):
        netCDF4 = pytest.importorskip("netCDF4")
        path = _leaf_file(tmp_path / "a.nc4")
        with netCDF4.Dataset(path, "a") as ds:
            ds.createVariable("flat", "f8", ("coefficient", "year"))[:] = 0.0
        with pytest.raises(
            ValueError,
            match=r"gradient variable 'flat' is over \('coefficient', 'year'\)\. A "
            r"gradient is over 'coefficient', 'year' and the regions\.",
        ):
            read_gradient_leaf(path, year=2001, variable="flat")

    def test_several_years_are_read_from_one_opening(self, tmp_path):
        """The years are read one opening each first. A NetCDF file is
        not opened again while it is held open."""
        path = _leaf_file(tmp_path / "a.nc4")
        apart = {
            year: read_gradient_leaf(path, year=year) for year in (2000, 2001, 2002)
        }
        with gradients.GradientFile(path, **NAMES) as held:
            assert held.years == [2000, 2001, 2002]
            assert held.regions == ["r1", "r2"]
            assert held.region_dim == "region"
            assert held.covariance.dtype == np.float32
            for year in held.years:
                ours, theirs = held.leaf(year), apart[year]
                assert ours.regions == theirs.regions
                assert ours.gradient.tolist() == theirs.gradient.tolist()
                assert ours.vcv.tolist() == theirs.vcv.tolist()
                assert ours.vcv.dtype == np.float64
                assert ours.stored_variance.tolist() == theirs.stored_variance.tolist()
            with pytest.raises(ValueError, match="has no year 1999"):
                held.leaf(1999)

    def test_a_file_with_no_stored_variance_gives_none(self, tmp_path):
        path = _leaf_file(tmp_path / "a.nc4")
        with gradients.GradientFile(
            path, **{**NAMES, "value_variable": "absent"}
        ) as held:
            assert held.leaf(2000).stored_variance is None


class TestOneQuadraticForm:
    def test_the_form_is_g_v_g_of_each_row(self):
        G = np.array([[1.0, 2.0], [3.0, 0.0], [0.0, 0.0]])
        V = np.array([[2.0, 1.0], [1.0, 4.0]])
        assert gradients._quadratic_form(G, V).tolist() == [22.0, 18.0, 0.0]

    def test_delta_method_is_its_square_root(self):
        rng = np.random.default_rng(7)
        G = rng.normal(size=(5, 4))
        root = rng.normal(size=(4, 4))
        V = root @ root.T
        assert (
            delta_method(G, V)["sd"].to_numpy().tolist()
            == np.sqrt(gradients._quadratic_form(G, V)).tolist()
        )


def _at_a_right_angle():
    """A gradient at a right angle to a covariance of rank one, whose
    quadratic form is a rounding below zero, with the covariance and
    the vector it is the outer product of."""
    for seed in range(200):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=6)
        covariance = np.outer(a, a).astype("float32").astype("float64")
        g = rng.normal(size=6)
        g -= a * (g @ a) / (a @ a)
        if float(g @ covariance @ g) < 0:
            return g, a, covariance
    raise AssertionError("no seed gives a form below zero")


class TestAVarianceBelowZero:
    """One rule, in the one function a variance is formed by."""

    def test_a_rounding_below_zero_is_zero_and_its_row_is_marked(self):
        g, a, covariance = _at_a_right_angle()
        assert gradients._quadratic_form(g[None], covariance)[0] < 0
        variances, raised = gradients.variances_at_targets(np.stack([g, a]), covariance)
        assert variances[0] == 0.0 and raised.tolist() == [True, False]
        assert variances[1] == pytest.approx(float(a @ covariance @ a), rel=1e-12)

    def test_one_further_below_zero_is_refused_and_names_its_threshold(self):
        with pytest.raises(gradients.NegativeVariance) as caught:
            gradients.variances_at_targets(
                np.array([[0.0, 0.0], [1.0, 2.0]]), -np.eye(2)
            )
        assert caught.value.row == 1
        assert str(caught.value) == (
            "g V g' is -5, which is below zero by more than the threshold of "
            "5e-06, that is 1e-06 of |g| |V| |g| = 5"
        )

    def test_the_threshold_is_a_share_of_the_form_s_size(self):
        """The same covariance with a negative part passes or not by
        the size of that part beside the whole."""
        g = np.array([[1.0, 1.0]])
        just_inside = np.diag([1.0, -1.0 - 0.9e-6])
        just_outside = np.diag([1.0, -1.0 - 3e-6])
        variances, raised = gradients.variances_at_targets(g, just_inside)
        assert variances.tolist() == [0.0] and raised.tolist() == [True]
        with pytest.raises(gradients.NegativeVariance):
            gradients.variances_at_targets(g, just_outside)

    def test_float32_rounds_a_form_no_further_below_zero_than_its_share(self):
        """The reason of the tolerance: each entry of a covariance held
        as float32 is within 2**-24 of the entry it rounds."""
        lowest = 0.0
        for seed in range(200):
            rng = np.random.default_rng(seed)
            a = rng.normal(size=6)
            covariance = np.outer(a, a).astype("float32").astype("float64")
            g = rng.normal(size=6)
            g -= a * (g @ a) / (a @ a)
            form = float(gradients._quadratic_form(g[None], covariance)[0])
            bound = float(np.abs(g) @ np.abs(covariance) @ np.abs(g))
            lowest = min(lowest, form / bound)
        assert -(2.0**-24) < lowest < 0
        assert gradients.NEGATIVE_VARIANCE_TOLERANCE > 10 * 2.0**-24

    def test_delta_method_gives_a_standard_deviation_of_zero_for_it(self):
        g, a, covariance = _at_a_right_angle()
        with pytest.warns(gradients.VarianceGivenAsZero):
            out = delta_method(np.stack([g, a]), covariance)
        assert out["sd"].iloc[0] == 0.0
        assert out["sd"].iloc[1] == pytest.approx(float(a @ a), rel=1e-6)

    def test_delta_method_says_how_many_it_gave_as_zero(self):
        g, a, covariance = _at_a_right_angle()
        with pytest.warns(gradients.VarianceGivenAsZero) as said:
            delta_method(np.stack([g, a, g]), covariance)
        (warning,) = said
        assert str(warning.message) == (
            "2 of 3 variances came out below zero by a rounding and are given as "
            "zero, each within 1e-06 of its |g| |V| |g|. "
            "gradients.variances_at_targets gives which."
        )

    def test_delta_method_refuses_one_further_below_zero(self):
        with pytest.raises(gradients.NegativeVariance):
            delta_method(np.array([[1.0, 2.0]]), -np.eye(2))


class TestAZeroThatIsNoMissingValue:
    """A variance is given as zero where the form of a gradient that is
    all there comes out a rounding below zero. A gradient of zero and a
    gradient with a missing value do not go that way."""

    def test_a_gradient_of_zero_has_a_variance_of_zero_and_is_not_marked(self):
        _, a, covariance = _at_a_right_angle()
        variances, raised = gradients.variances_at_targets(
            np.stack([np.zeros(6), a]), covariance
        )
        assert variances[0] == 0.0 and raised.tolist() == [False, False]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = delta_method(np.stack([np.zeros(6), a]), covariance)
        assert out["sd"].iloc[0] == 0.0

    def test_a_gradient_with_a_missing_value_has_no_variance(self):
        g, a, covariance = _at_a_right_angle()
        missing = a.copy()
        missing[2] = np.nan
        variances, raised = gradients.variances_at_targets(
            np.stack([missing, g]), covariance
        )
        assert np.isnan(variances[0]) and variances[1] == 0.0
        assert raised.tolist() == [False, True]
        with pytest.warns(gradients.VarianceGivenAsZero, match="1 of 2 variances"):
            out = delta_method(np.stack([missing, g]), covariance)
        assert np.isnan(out["sd"].iloc[0]) and out["sd"].iloc[1] == 0.0

    def test_a_gradient_that_is_all_missing_has_no_variance(self):
        _, _, covariance = _at_a_right_angle()
        variances, raised = gradients.variances_at_targets(
            np.full((1, 6), np.nan), covariance
        )
        assert np.isnan(variances[0]) and raised.tolist() == [False]

    def test_a_region_with_no_gradient_leaves_its_targets_with_none(self):
        """Through the aggregation. Region b has no gradient and feeds
        target 2 alone, so target 2 has no standard deviation and
        target 1 has its own."""
        art, regions, gradient = _two_region_setup()
        gradient = gradient.copy()
        gradient[:, regions.index("b")] = np.nan
        targets, aggregated = aggregate_gradient(art, regions, gradient, weight="pop")
        assert targets["ID_1"].tolist() == [1, 2]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = delta_method(aggregated, np.eye(2))
        assert out["sd"].iloc[0] == pytest.approx(0.75 * np.hypot(1.0, 2.0))
        assert np.isnan(out["sd"].iloc[1])
