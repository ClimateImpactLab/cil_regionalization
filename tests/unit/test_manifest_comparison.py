"""Two manifests compared with what their runs measured left out, and
the machine's own fields kept unless the comparison says it is across
machines."""

from __future__ import annotations

import math

import pytest

from cil_regionalization.leaves import canonical_digest
from cil_regionalization.manifest import (
    MACHINE_FIELDS,
    MEASURED_FIELDS,
    compare_manifests,
    judged,
)


def _run(peak: float, rows: int = 4, pandas: str = "3.0.3") -> dict:
    return {
        "leaf_runs": [{"leaf": ["k0"], "rows_reduced": rows, "worker_peak_gb": peak}],
        "package_versions": {"pandas": pandas, "numpy": "2.4.6"},
        "mass_balance_rel_error": math.nan,
    }


def test_a_measured_field_is_left_out():
    comparison = compare_manifests(_run(0.18), _run(0.31))
    assert comparison.equal
    assert comparison.differences == ()


def test_any_other_field_is_a_difference():
    comparison = compare_manifests(_run(0.18, rows=4), _run(0.18, rows=5))
    assert not comparison.equal
    assert comparison.differences == ("leaf_runs[0].rows_reduced",)


def test_a_machine_field_differs_on_one_machine():
    comparison = compare_manifests(_run(0.18), _run(0.18, pandas="3.1.2"))
    assert not comparison.equal
    assert comparison.differences == ("package_versions.pandas",)
    assert comparison.machine == ()


def test_across_machines_the_verdict_shows_both_sides():
    a, b = _run(0.18), _run(0.18, pandas="3.1.2")
    comparison = compare_manifests(a, b, across_machines=True)
    assert comparison.equal
    assert comparison.machine == (
        ("package_versions", a["package_versions"], b["package_versions"]),
    )
    report = comparison.report()
    assert "across machines" in report
    assert "3.0.3" in report and "3.1.2" in report


def test_lists_of_different_lengths_differ():
    a, b = _run(0.18), _run(0.18)
    b["leaf_runs"].append(dict(b["leaf_runs"][0]))
    assert compare_manifests(a, b).differences == ("leaf_runs",)


def test_the_two_kinds_share_no_field():
    assert not MEASURED_FIELDS & MACHINE_FIELDS


def _rooted(at: str, **run) -> dict:
    return {
        **_run(0.18, **run),
        "roots": {"cil": at},
        "paths": {"tree_root": {"root": "cil", "path": "gcp/outputs"}},
    }


def test_on_one_machine_the_roots_are_compared():
    comparison = compare_manifests(_rooted("/project/cil"), _rooted("/mnt/cil"))
    assert comparison.differences == ("roots.cil",)


def test_across_machines_the_roots_are_left_out_and_shown():
    """Went red with the table of roots judged like any field."""
    a, b = _rooted("/project/cil"), _rooted("/mnt/cil")
    comparison = compare_manifests(a, b, across_machines=True)
    assert comparison.equal
    assert ("roots", a["roots"], b["roots"]) in comparison.machine
    report = comparison.report()
    assert "/project/cil" in report and "/mnt/cil" in report


def test_the_roots_are_a_machine_field():
    """One list says what differs by machine, and the table of roots is
    on it. Went red with the table left out by a rule of its own."""
    assert "roots" in MACHINE_FIELDS


def test_what_is_judged_is_the_manifest_less_what_is_left_out():
    """Went red with no function that says what the comparison judges."""
    a = _rooted("/project/cil")
    before = canonical_digest(a)
    assert judged(a) == {
        "leaf_runs": [{"leaf": ["k0"], "rows_reduced": 4}],
        "package_versions": a["package_versions"],
        "mass_balance_rel_error": a["mass_balance_rel_error"],
        "roots": a["roots"],
        "paths": a["paths"],
    }
    assert judged(a, across_machines=True) == {
        "leaf_runs": [{"leaf": ["k0"], "rows_reduced": 4}],
        "mass_balance_rel_error": a["mass_balance_rel_error"],
        "paths": a["paths"],
    }
    assert canonical_digest(a) == before


@pytest.mark.parametrize("across_machines", [False, True])
@pytest.mark.parametrize(
    "a, b",
    [
        (_rooted("/project/cil"), _rooted("/project/cil")),
        (_rooted("/project/cil"), _rooted("/mnt/cil")),
        (_rooted("/project/cil"), _rooted("/project/cil", pandas="3.1.2")),
        (_rooted("/project/cil"), _rooted("/project/cil", rows=5)),
        (_run(0.18), _run(0.31)),
    ],
    ids=["the same", "other roots", "another pandas", "other rows", "another peak"],
)
def test_two_manifests_agree_where_what_is_judged_of_each_is_the_same(
    a, b, across_machines
):
    """The verdict and the function that says what is judged are one
    rule, NaN included."""
    one, other = (judged(m, across_machines=across_machines) for m in (a, b))
    assert compare_manifests(a, b, across_machines=across_machines).equal == (
        canonical_digest(one) == canonical_digest(other)
    )
