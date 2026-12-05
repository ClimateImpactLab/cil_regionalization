"""How the reduce groups one leaf's targets year by year, before its
window means, as a regroup stage reads it.

Targets 0 and 1 are country A, 2 and 3 country B, and 4 country C."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.reduce.base import RegroupSpec
from cil_regionalization.reduce.pandas_blocks import _regrouped

LEAD = (0, 0, 2, 2, 4)


def _spec(kind="ratio", basis=None, lead=LEAD, counted=None):
    return RegroupSpec(
        kind=kind,
        id_fields=("iso", "adm1"),
        lead=lead,
        counted=counted or (True,) * len(lead),
        basis=basis,
    )


def _ratio(rows):
    """A ratio leaf's frame from (ordinal, year, numerator, denominator,
    share) rows, its value the ratio where the denominator is not zero."""
    frame = pd.DataFrame(
        rows,
        columns=["target_ordinal", "year", "numerator", "denominator", "weight_share"],
    )
    frame["target_ordinal"] = frame["target_ordinal"].astype(np.int32)
    frame["value"] = frame["numerator"] / frame["denominator"].where(
        frame["denominator"] != 0.0
    )
    return frame[
        ["target_ordinal", "year", "value", "weight_share", "numerator", "denominator"]
    ]


def _total(rows):
    frame = pd.DataFrame(
        rows, columns=["target_ordinal", "year", "value", "weight_share"]
    )
    frame["target_ordinal"] = frame["target_ordinal"].astype(np.int32)
    return frame


def _run(frame, spec, summation="fast", drop=()):
    out, zero = _regrouped(
        frame, spec, value_col="value", summation=summation, drop=drop
    )
    return out.sort_values(["target_ordinal", "year"]).reset_index(drop=True), zero


def _values(out):
    return {
        (int(o), int(y)): v
        for o, y, v in out[["target_ordinal", "year", "value"]].itertuples(index=False)
    }


class TestRatio:
    def test_a_country_is_its_numerators_over_its_denominators(self):
        """It went red with no regroup in the reader."""
        out, zero = _run(
            _ratio([(0, 2050, 1.0, 4.0, 1.0), (1, 2050, 3.0, 4.0, 1.0)]), _spec()
        )
        assert list(out.columns) == ["target_ordinal", "year", "value", "weight_share"]
        assert out["target_ordinal"].dtype == np.int32
        assert _values(out) == {(0, 2050): 0.5}
        assert len(zero) == 0

    def test_a_state_missing_a_side_leaves_its_country_no_value_that_year(self):
        out, _ = _run(
            _ratio(
                [
                    (0, 2050, 1.0, 4.0, 1.0),
                    (1, 2050, 3.0, 4.0, 1.0),
                    (0, 2051, 1.0, 4.0, 1.0),
                    (1, 2051, 3.0, np.nan, 1.0),
                ]
            ),
            _spec(),
        )
        got = _values(out)
        assert got[(0, 2050)] == 0.5 and np.isnan(got[(0, 2051)])

    def test_a_state_with_no_row_in_a_year_leaves_its_country_no_value(self):
        out, _ = _run(
            _ratio(
                [
                    (2, 2050, 1.0, 2.0, 1.0),
                    (3, 2050, 1.0, 2.0, 1.0),
                    (2, 2051, 1.0, 2.0, 1.0),
                ]
            ),
            _spec(),
        )
        got = _values(out)
        assert got[(2, 2050)] == 0.5 and np.isnan(got[(2, 2051)])

    def test_a_state_whose_denominator_is_zero_still_counts(self):
        """Its own ratio has no value, and its numerator is the
        country's all the same."""
        out, _ = _run(
            _ratio([(2, 2050, 2.0, 0.0, 1.0), (3, 2050, 2.0, 4.0, 1.0)]), _spec()
        )
        assert _values(out) == {(2, 2050): 1.0}

    def test_a_country_whose_denominator_sums_to_zero_has_no_row(self):
        """And one with no row left for that reason is named."""
        out, zero = _run(
            _ratio(
                [
                    (4, 2050, 1.0, 0.0, 1.0),
                    (4, 2051, 1.0, 0.0, 1.0),
                    (2, 2050, 1.0, 0.0, 1.0),
                    (3, 2050, 1.0, 0.0, 1.0),
                    (2, 2051, 1.0, 2.0, 1.0),
                    (3, 2051, 1.0, 2.0, 1.0),
                ]
            ),
            _spec(),
        )
        assert _values(out) == {(2, 2051): 0.5}
        assert zero.tolist() == [4]

    def test_a_dropped_group_has_no_row(self):
        out, _ = _run(
            _ratio([(0, 2050, 1.0, 4.0, 1.0), (1, 2050, 3.0, 4.0, 1.0)]),
            _spec(),
            drop=(0,),
        )
        assert out.empty


class TestTotal:
    def test_a_country_is_the_sum_of_its_states(self):
        out, _ = _run(
            _total([(0, 2050, 1.5, 1.0), (1, 2050, 2.0, 1.0), (4, 2050, 7.0, 1.0)]),
            _spec("extensive"),
        )
        assert _values(out) == {(0, 2050): 3.5, (4, 2050): 7.0}

    def test_a_state_with_no_value_leaves_its_country_none(self):
        out, _ = _run(
            _total([(0, 2050, 1.5, 1.0), (1, 2050, np.nan, 1.0)]),
            _spec("extensive"),
        )
        assert np.isnan(_values(out)[(0, 2050)])

    def test_exact_sums_are_exactly_rounded(self):
        """0.1, 0.2 and 0.3 added in turn give 0.6000000000000001."""
        out, _ = _run(
            _total([(0, 2050, 0.1, 1.0), (1, 2050, 0.2, 1.0), (2, 2050, 0.3, 1.0)]),
            _spec("extensive", lead=(0, 0, 0)),
            summation="exact",
        )
        assert _values(out)[(0, 2050)] == math.fsum([0.1, 0.2, 0.3])


class TestShare:
    ROWS = [(0, 2050, 1.0, 0.5), (1, 2050, 2.0, 1.0)]

    def test_with_a_basis_it_is_the_basis_behind_the_value(self):
        """A1 rests on half of a basis of 1 and A2 on all of 3."""
        out, _ = _run(
            _total(self.ROWS),
            _spec("extensive", basis=(1.0, 3.0, 1.0, 1.0, 1.0)),
        )
        assert out["weight_share"].tolist() == [(0.5 + 3.0) / 4.0]

    def test_with_a_basis_a_whole_country_is_exactly_one(self):
        out, _ = _run(
            _total([(0, 2050, 1.0, 1.0), (1, 2050, 2.0, 1.0)]),
            _spec("extensive", basis=(0.1, 0.7, 1.0, 1.0, 1.0)),
        )
        assert out["weight_share"].tolist() == [1.0]

    def test_a_state_counted_as_zero_lowers_it_by_the_basis_it_holds(self):
        """A2 has no weight and half of A's basis, as a country run
        counts it. It went red with A at exactly 1."""
        out, _ = _run(
            _total([(0, 2050, 1.0, 1.0)]),
            _spec(
                "extensive",
                basis=(1.0, 1.0, 1.0, 1.0, 1.0),
                counted=(True, False, True, True, True),
            ),
        )
        assert _values(out) == {(0, 2050): 1.0}
        assert out["weight_share"].tolist() == [0.5]

    def test_a_state_counted_as_zero_with_no_basis_leaves_it_whole(self):
        out, _ = _run(
            _total([(0, 2050, 1.0, 1.0)]),
            _spec(
                "extensive",
                basis=(1.0, 0.0, 1.0, 1.0, 1.0),
                counted=(True, False, True, True, True),
            ),
        )
        assert out["weight_share"].tolist() == [1.0]

    def test_without_a_basis_it_is_the_smallest_of_its_states(self):
        out, _ = _run(_total(self.ROWS), _spec("extensive"))
        assert out["weight_share"].tolist() == [0.5]


def test_a_spec_with_another_kind_is_refused():
    with pytest.raises(ValueError, match="'intensive'"):
        _spec("intensive")
