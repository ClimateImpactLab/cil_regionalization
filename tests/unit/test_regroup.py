"""`regroup` takes a reduced frame to coarser targets, a sum or a mean
weighted by each target's basis, before the statistics are pooled."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.apply import SHARE_COLUMN, WeightsArtifact
from cil_regionalization.regroup import regroup, target_basis
from cil_regionalization.schema import OutputSchema, SourceUnits
from cil_regionalization.stats import pooled_statistics

ID = ["ISO", "ID_1"]


def _reduced() -> pd.DataFrame:
    """Two states of A and one of B, two models of two batches, one
    window. The values name their row."""
    rows = []
    for (iso, state), base in {("A", 1): 10.0, ("A", 2): 20.0, ("B", 1): 40.0}.items():
        for b in ("b0", "b1"):
            for g, gcm in enumerate(["CCSM4", "MIROC5"]):
                rows.append(
                    {
                        "ISO": iso,
                        "ID_1": state,
                        "window": "2080-2099",
                        "batch": b,
                        "gcm": gcm,
                        "value": base + g + (0.5 if b == "b1" else 0.0),
                    }
                )
    return pd.DataFrame(rows)


BASIS = pd.DataFrame(
    {"ISO": ["A", "A", "B"], "ID_1": [1, 2, 1], "basis": [1.0, 3.0, 2.0]}
)


class TestRegroup:
    def test_an_extensive_value_is_the_sum_of_the_states(self):
        out = regroup(
            _reduced(),
            id_fields=ID,
            by=["ISO"],
            kind="extensive",
            value_col="value",
            summation="fast",
        )
        assert list(out.columns) == ["ISO", "window", "batch", "gcm", "value"]
        a = out[(out["ISO"] == "A") & (out["batch"] == "b0") & (out["gcm"] == "CCSM4")]
        assert a["value"].item() == 10.0 + 20.0
        assert len(out) == 2 * 2 * 2

    def test_an_intensive_value_is_the_mean_weighted_by_the_basis(self):
        out = regroup(
            _reduced(),
            id_fields=ID,
            by=["ISO"],
            kind="intensive",
            value_col="value",
            summation="exact",
            basis=BASIS,
        )
        a = out[(out["ISO"] == "A") & (out["batch"] == "b0") & (out["gcm"] == "CCSM4")]
        assert a["value"].item() == (1.0 * 10.0 + 3.0 * 20.0) / 4.0

    def test_a_state_with_no_value_is_left_out_of_the_mean(self):
        frame = _reduced()
        frame.loc[(frame["ID_1"] == 2) & (frame["ISO"] == "A"), "value"] = np.nan
        out = regroup(
            frame,
            id_fields=ID,
            by=["ISO"],
            kind="intensive",
            value_col="value",
            summation="fast",
            basis=BASIS,
        )
        a = out[(out["ISO"] == "A") & (out["batch"] == "b0") & (out["gcm"] == "CCSM4")]
        assert a["value"].item() == 10.0
        b_only = _reduced()
        b_only.loc[b_only["ISO"] == "B", "value"] = np.nan
        summed = regroup(
            b_only,
            id_fields=ID,
            by=["ISO"],
            kind="extensive",
            value_col="value",
            summation="fast",
        )
        assert summed.loc[summed["ISO"] == "B", "value"].isna().all()

    def test_the_exact_sum_does_not_depend_on_the_order_of_the_rows(self):
        frame = _reduced()
        frame["value"] = frame["value"] * 0.1 + 1e-17
        options = dict(
            id_fields=ID, by=["ISO"], kind="intensive", value_col="value", basis=BASIS
        )
        one = regroup(frame, summation="exact", **options)
        two = regroup(
            frame.iloc[::-1].reset_index(drop=True), summation="exact", **options
        )
        keys = ["ISO", "window", "batch", "gcm"]
        one, two = (f.sort_values(keys).reset_index(drop=True) for f in (one, two))
        assert one["value"].to_numpy().tobytes() == two["value"].to_numpy().tobytes()

    def test_a_target_without_a_basis_is_refused(self):
        with pytest.raises(ValueError, match="have a target with no basis"):
            regroup(
                _reduced(),
                id_fields=ID,
                by=["ISO"],
                kind="intensive",
                value_col="value",
                summation="fast",
                basis=BASIS.iloc[:2],
            )

    def test_statistics_are_not_regrouped(self):
        """A reduced frame holds draws and passes, as every other test of
        this class shows. It went red with the check not called."""
        with pytest.raises(ValueError, match=r"^The data holds statistics"):
            regroup(
                _reduced().assign(statistic="q50"),
                id_fields=ID,
                by=["ISO"],
                kind="extensive",
                value_col="value",
                summation="fast",
            )

    def test_what_does_not_fit_is_refused(self):
        options = dict(id_fields=ID, value_col="value", summation="fast")
        with pytest.raises(ValueError, match="has to name some of the id fields"):
            regroup(_reduced(), by=["window"], kind="extensive", **options)
        with pytest.raises(ValueError, match="weighted by each target's basis"):
            regroup(_reduced(), by=["ISO"], kind="intensive", **options)

    def test_regrouped_then_pooled_is_the_country_statistics(self):
        """The order the recipe scripts follow, the regroup before the
        statistics, since a quantile of a sum is not the sum of the
        quantiles."""
        country = regroup(
            _reduced(),
            id_fields=ID,
            by=["ISO"],
            kind="extensive",
            value_col="value",
            summation="fast",
        )
        stats = pooled_statistics(
            country,
            sample_dims=["batch", "gcm"],
            quantiles=[0.5],
            quantile_method="linear",
            summation="fast",
        )
        a = stats[(stats["ISO"] == "A") & (stats["statistic"] == "mean")]
        # each state's batch offset counts twice in A's sum, so A is 30,
        # 32, 31 and 33 over the two batches of two models
        assert a["value"].item() == 31.5


class TestAStateWithNoValue:
    """A sum over fewer states is not the country's total, so under
    "extensive" a country is NaN in a member and window where a state of
    it has no value, and only there."""

    KEYS = ["ISO", "window", "batch", "gcm"]

    @staticmethod
    def _of(frame, summation):
        return regroup(
            frame,
            id_fields=ID,
            by=["ISO"],
            kind="extensive",
            value_col="value",
            summation=summation,
        )

    @pytest.mark.parametrize("summation", ["fast", "exact"])
    def test_the_country_is_nan_in_that_member_and_window(self, summation):
        """It went red with A the value of its other state, 10."""
        frame = _reduced()
        hole = (
            (frame["ISO"] == "A")
            & (frame["ID_1"] == 2)
            & (frame["batch"] == "b0")
            & (frame["gcm"] == "CCSM4")
        )
        frame.loc[hole, "value"] = np.nan
        out = self._of(frame, summation).set_index(self.KEYS)["value"]
        assert np.isnan(out[("A", "2080-2099", "b0", "CCSM4")])
        assert out[("A", "2080-2099", "b1", "CCSM4")] == 10.5 + 20.5
        assert out[("B", "2080-2099", "b0", "CCSM4")] == 40.0

    @pytest.mark.parametrize("summation", ["fast", "exact"])
    def test_a_country_whose_states_all_have_values_is_unchanged(self, summation):
        """To the bit, beside a country that has a NaN. B has three states
        of values whose sum depends on the order they are added in."""
        rng = np.random.default_rng(0)
        rows = [
            {
                "ISO": iso,
                "ID_1": state,
                "window": "2080-2099",
                "batch": f"b{b}",
                "gcm": gcm,
                "value": float(rng.normal()) * 10.0 ** int(rng.integers(-3, 4)),
            }
            for iso, states in (("A", 2), ("B", 3))
            for state in range(1, states + 1)
            for b in range(3)
            for gcm in ("CCSM4", "MIROC5")
        ]
        frame = pd.DataFrame(rows)
        frame.loc[(frame["ISO"] == "A") & (frame["ID_1"] == 1), "value"] = np.nan
        got = self._of(frame, summation)
        got_b = got[got["ISO"] == "B"].reset_index(drop=True)
        alone = self._of(frame[frame["ISO"] == "B"], summation).reset_index(drop=True)
        pd.testing.assert_frame_equal(got_b, alone, check_exact=True)
        b = frame[frame["ISO"] == "B"]
        if summation == "fast":
            want = b.groupby(self.KEYS, sort=False)["value"].sum(min_count=1)
        else:
            want = b.groupby(self.KEYS, sort=False)["value"].agg(
                lambda part: math.fsum(part)
            )
        assert got_b["value"].to_numpy().tobytes() == want.to_numpy().tobytes()
        assert got.loc[got["ISO"] == "A", "value"].isna().all()


class TestTheShareOfAnIntensiveGroup:
    """An intensive country is the mean over its states with a value, and
    weight_share says how much of its basis that is. A's states hold 1
    and 3 of its basis of 4, and B's one state all of its."""

    KEYS = ["ISO", "window", "batch", "gcm"]

    @staticmethod
    def _of(frame, summation="exact", kind="intensive"):
        return regroup(
            frame,
            id_fields=ID,
            by=["ISO"],
            kind=kind,
            value_col="value",
            summation=summation,
            basis=BASIS if kind == "intensive" else None,
        )

    @staticmethod
    def _hole(frame, states=(2,)):
        at = (
            (frame["ISO"] == "A")
            & frame["ID_1"].isin(states)
            & (frame["batch"] == "b0")
            & (frame["gcm"] == "CCSM4")
        )
        frame.loc[at, "value"] = np.nan
        return frame

    @pytest.mark.parametrize("summation", ["fast", "exact"])
    def test_a_complete_group_rests_on_exactly_all_of_it(self, summation):
        """It went red with no column."""
        out = self._of(_reduced(), summation)
        assert list(out.columns) == self.KEYS + ["value", SHARE_COLUMN]
        assert out[SHARE_COLUMN].tolist() == [1.0] * len(out)

    @pytest.mark.parametrize("summation", ["fast", "exact"])
    def test_a_state_with_no_value_takes_its_basis_out(self, summation):
        """Without state 2, A is state 1 and rests on a quarter of its
        basis, and only in that member."""
        out = self._of(self._hole(_reduced()), summation).set_index(self.KEYS)
        hole = ("A", "2080-2099", "b0", "CCSM4")
        assert out.loc[hole, "value"] == 10.0
        assert out.loc[hole, SHARE_COLUMN] == 0.25
        assert out.loc[("A", "2080-2099", "b1", "CCSM4"), SHARE_COLUMN] == 1.0

    def test_a_group_with_no_value_rests_on_none_of_it(self):
        out = self._of(self._hole(_reduced(), states=(1, 2))).set_index(self.KEYS)
        hole = ("A", "2080-2099", "b0", "CCSM4")
        assert np.isnan(out.loc[hole, "value"])
        assert out.loc[hole, SHARE_COLUMN] == 0.0

    def test_an_extensive_group_has_no_share(self):
        """Its NaN is the record."""
        out = self._of(_reduced(), kind="extensive")
        assert SHARE_COLUMN not in out.columns

    def test_pooled_after_it_a_country_is_one_row_with_its_smallest_share(self):
        """The statistics are those of the frame without the share, and A
        carries the quarter its one partial member rests on."""
        out = self._of(self._hole(_reduced()))
        options = dict(
            sample_dims=["batch", "gcm"],
            value_col="value",
            quantiles=[0.5],
            quantile_method="inverted_cdf",
            summation="exact",
        )
        stats = pooled_statistics(out, **options)
        plain = pooled_statistics(out.drop(columns=SHARE_COLUMN), **options)
        pd.testing.assert_frame_equal(
            stats.drop(columns=SHARE_COLUMN), plain, check_exact=True
        )
        shares = stats.groupby("ISO")[SHARE_COLUMN].unique()
        assert shares["A"].tolist() == [0.25] and shares["B"].tolist() == [1.0]


class TestAnIncomingShare:
    """A reduced frame of the pipeline carries each target's
    'weight_share'. State 1 of A, a quarter of A's basis, rests on half
    of itself in batch b0 under CCSM4, and every other row on all."""

    KEYS = ["ISO", "window", "batch", "gcm"]
    AT = ("A", "2080-2099", "b0", "CCSM4")

    @classmethod
    def _shared(cls) -> pd.DataFrame:
        frame = _reduced()
        at = (
            (frame["ISO"] == "A")
            & (frame["ID_1"] == 1)
            & (frame["batch"] == "b0")
            & (frame["gcm"] == "CCSM4")
        )
        return frame.assign(**{SHARE_COLUMN: np.where(at, 0.5, 1.0)})

    @staticmethod
    def _of(frame, kind, basis=None, summation="exact"):
        return regroup(
            frame,
            id_fields=ID,
            by=["ISO"],
            kind=kind,
            value_col="value",
            summation=summation,
            basis=basis,
        )

    @pytest.mark.parametrize(
        ("kind", "basis"),
        [("intensive", BASIS), ("extensive", BASIS), ("extensive", None)],
        ids=["intensive", "extensive with a basis", "extensive"],
    )
    def test_it_is_no_key_and_moves_no_value(self, kind, basis):
        """It went red with A split into a group of each share."""
        got = self._of(self._shared(), kind, basis)
        plain = self._of(_reduced(), kind, BASIS if kind == "intensive" else None)
        assert list(got.columns) == self.KEYS + ["value", SHARE_COLUMN]
        pd.testing.assert_frame_equal(
            got[self.KEYS + ["value"]], plain[self.KEYS + ["value"]], check_exact=True
        )

    @pytest.mark.parametrize("kind", ["intensive", "extensive"])
    def test_with_a_basis_it_is_the_basis_behind_the_value(self, kind):
        """State 1 brings half its basis of 1 and state 2 all of its 3."""
        got = self._of(self._shared(), kind, BASIS).set_index(self.KEYS)
        assert got.loc[self.AT, SHARE_COLUMN] == (1.0 * 0.5 + 3.0 * 1.0) / 4.0
        assert (got.drop(index=[self.AT])[SHARE_COLUMN] == 1.0).all()

    def test_an_extensive_one_without_a_basis_takes_the_smallest(self):
        got = self._of(self._shared(), "extensive").set_index(self.KEYS)
        assert got.loc[self.AT, SHARE_COLUMN] == 0.5
        assert (got.drop(index=[self.AT])[SHARE_COLUMN] == 1.0).all()

    def test_a_small_target_at_a_low_share_moves_a_group_by_its_basis_alone(self):
        """C holds a target at a tenth of itself and a thousandth of C's
        basis. With the basis C rests on nearly all of itself, and
        without one on a tenth, which is conservative."""
        frame = pd.DataFrame(
            {
                "ISO": "C",
                "ID_1": [1, 2],
                "window": "2080-2099",
                "value": [5.0, 7.0],
                SHARE_COLUMN: [1.0, 0.1],
            }
        )
        basis = pd.DataFrame({"ISO": "C", "ID_1": [1, 2], "basis": [999.0, 1.0]})
        with_basis = self._of(frame, "extensive", basis)[SHARE_COLUMN].item()
        assert with_basis == math.fsum([999.0 * 1.0, 1.0 * 0.1]) / 1000.0
        assert self._of(frame, "extensive")[SHARE_COLUMN].item() == 0.1

    def test_a_state_with_no_value_brings_none_of_its_basis(self):
        """State 2 has no value where state 1 rests on half itself, so
        A has no total there."""
        frame = self._shared()
        frame.loc[
            (frame["ISO"] == "A")
            & (frame["ID_1"] == 2)
            & (frame["batch"] == "b0")
            & (frame["gcm"] == "CCSM4"),
            "value",
        ] = np.nan
        with_basis = self._of(frame, "extensive", BASIS).set_index(self.KEYS)
        assert np.isnan(with_basis.loc[self.AT, "value"])
        assert with_basis.loc[self.AT, SHARE_COLUMN] == 1.0 * 0.5 / 4.0
        without = self._of(frame, "extensive").set_index(self.KEYS)
        assert without.loc[self.AT, SHARE_COLUMN] == 0.0

    # A has no basis, as a country fed by the area fallback alone has
    # none of the raster's. State 1 weighs 1 and state 2 weighs 3.
    NO_BASIS = BASIS.assign(basis=[0.0, 0.0, 2.0], weights=[1.0, 3.0, 1.0])

    def test_an_intensive_group_with_no_basis_is_refused(self):
        """A target's share of the fallback basis is in neither its raw
        column nor its per-destination weights, so nothing can weight
        the mean. It went red with NaN."""
        with pytest.raises(
            ValueError,
            match=r"intensive regroup cannot measure group \{'ISO': 'A'\}.*straight",
        ):
            self._of(self._shared(), "intensive", self.NO_BASIS)

    @pytest.mark.parametrize("summation", ["fast", "exact"])
    def test_an_extensive_group_with_no_basis_is_measured_by_its_weights(
        self, summation
    ):
        """As `apply_weights` measures a target fed by the area fallback
        alone, and the frame says so. It went red with NaN."""
        got = self._of(self._shared(), "extensive", self.NO_BASIS, summation)
        assert got.attrs["measured_by_weights"] == {"count": 1, "ids": [["A"]]}
        got = got.set_index(self.KEYS)
        assert got.loc[self.AT, SHARE_COLUMN] == (1.0 * 0.5 + 3.0 * 1.0) / 4.0
        assert (got.drop(index=[self.AT])[SHARE_COLUMN] == 1.0).all()

    def test_a_group_measured_by_its_weights_is_named_in_a_warning(self, caplog):
        with caplog.at_level("WARNING"):
            self._of(self._shared(), "extensive", self.NO_BASIS)
        said = " ".join(record.getMessage() for record in caplog.records)
        assert "1 group has no basis and is measured by its weights" in said
        assert "['A']" in said

    def test_with_a_basis_behind_every_group_the_frame_names_none(self, caplog):
        with caplog.at_level("WARNING"):
            got = self._of(self._shared(), "extensive", BASIS)
        assert got.attrs["measured_by_weights"] == {"count": 0, "ids": []}
        assert "measured by" not in caplog.text

    def test_a_group_with_no_basis_and_no_weights_is_refused(self):
        """A basis frame made without `target_basis` may lack them. It
        went red with NaN."""
        basis = BASIS.assign(basis=[0.0, 0.0, 2.0])
        with pytest.raises(ValueError, match="'ISO': 'A'.*no 'weights' column"):
            self._of(self._shared(), "extensive", basis)

    @pytest.mark.parametrize("summation", ["fast", "exact"])
    def test_an_extensive_one_with_a_basis_and_no_share_writes_none(self, summation):
        """Its NaN says a group is short of a target. It went red with
        the basis refused."""
        got = self._of(_reduced(), "extensive", BASIS, summation)
        plain = self._of(_reduced(), "extensive", None, summation)
        pd.testing.assert_frame_equal(got, plain, check_exact=True)
        assert SHARE_COLUMN not in got.columns

    def test_pooled_after_it_a_country_carries_its_smallest_member(self):
        out = self._of(self._shared(), "intensive", BASIS)
        stats = pooled_statistics(
            out,
            sample_dims=["batch", "gcm"],
            value_col="value",
            quantiles=[0.5],
            quantile_method="inverted_cdf",
            summation="exact",
        )
        shares = stats.groupby("ISO")[SHARE_COLUMN].unique()
        assert shares["A"].tolist() == [(1.0 * 0.5 + 3.0 * 1.0) / 4.0]
        assert shares["B"].tolist() == [1.0]


class TestTargetBasis:
    @staticmethod
    def _artifact(frame) -> WeightsArtifact:
        schema = OutputSchema(
            id_fields=("ISO", "ID_1"),
            weight_names=("croparea",),
            source_units=SourceUnits.from_string_ids(["hierid"]),
            normalization="per_destination",
        )
        return WeightsArtifact(
            frame=frame, schema=schema, regions_version="t", source_version="s"
        )

    def test_it_is_the_raw_column_summed_by_target(self):
        frame = pd.DataFrame(
            {
                "ISO": ["A", "A", "A", "B"],
                "ID_1": [1, 1, 2, 1],
                "hierid": ["r1", "r2", "r3", "r4"],
                "croparea_raw": [2.0, 3.0, np.nan, 4.0],
                "cropareawt": [0.4, 0.6, np.nan, 1.0],
            }
        )
        got = target_basis(self._artifact(frame), "croparea")
        assert got[["ISO", "ID_1", "basis"]].to_dict("records") == [
            {"ISO": "A", "ID_1": 1, "basis": 5.0},
            {"ISO": "A", "ID_1": 2, "basis": 0.0},
            {"ISO": "B", "ID_1": 1, "basis": 4.0},
        ]

    def test_it_gives_each_target_its_weights_summed(self):
        """What a group with no basis is measured by. It went red with
        no such column."""
        frame = pd.DataFrame(
            {
                "ISO": ["A", "A", "A", "B"],
                "ID_1": [1, 1, 2, 1],
                "hierid": ["r1", "r2", "r3", "r4"],
                "croparea_raw": [0.0, 0.0, np.nan, 4.0],
                "cropareawt": [0.25, 0.5, np.nan, 1.0],
            }
        )
        got = target_basis(self._artifact(frame), "croparea")
        assert got["weights"].tolist() == [0.75, 0.0, 1.0]

    def test_an_artifact_without_the_raw_column_is_refused(self):
        frame = pd.DataFrame(
            {"ISO": ["A"], "ID_1": [1], "hierid": ["r1"], "cropareawt": [1.0]}
        )
        with pytest.raises(ValueError, match="no column 'croparea_raw'"):
            target_basis(self._artifact(frame), "croparea")
