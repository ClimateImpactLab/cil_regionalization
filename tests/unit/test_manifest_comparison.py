"""Two manifests compared with what their runs measured left out, and
the machine's own fields kept unless the comparison says it is across
machines."""

from __future__ import annotations

import math

from cil_regionalization.manifest import (
    MACHINE_FIELDS,
    MEASURED_FIELDS,
    compare_manifests,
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
