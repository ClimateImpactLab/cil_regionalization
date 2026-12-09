"""The suite's summary names each module that could not be imported, read
from the skips it caused, with how many tests skipped on it. CI fails on
that line, so a module no environment installs cannot hide behind a
green count."""

from __future__ import annotations

from pathlib import Path

pytest_plugins = ["pytester"]

MISSING = "cilreg_no_such_module"
SUITE_CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"


def _with_suite_summary(pytester) -> None:
    # the inner run's summary is the suite's own, taken from its conftest
    pytester.makeconftest(
        "import importlib.util\n"
        "_spec = importlib.util.spec_from_file_location(\n"
        f"    'suite_conftest', {str(SUITE_CONFTEST)!r}\n"
        ")\n"
        "_suite = importlib.util.module_from_spec(_spec)\n"
        "_spec.loader.exec_module(_suite)\n"
        "pytest_terminal_summary = _suite.pytest_terminal_summary\n"
    )


def test_a_module_tests_skip_on_is_a_coverage_gap(pytester):
    _with_suite_summary(pytester)
    pytester.makepyfile(
        "import pytest\n"
        "@pytest.mark.parametrize('i', range(3))\n"
        "def test_it(i):\n"
        f"    pytest.importorskip({MISSING!r})\n"
    )
    result = pytester.runpytest()
    result.assert_outcomes(skipped=3)
    result.stdout.fnmatch_lines(
        [f"COVERAGE GAP: {MISSING} could not be imported, and 3 tests skipped on it*"]
    )


def test_needs_skips_each_test_on_its_own(pytester):
    _with_suite_summary(pytester)
    pytester.makepyfile(
        "from tests.conftest import needs\n"
        f"pytestmark = needs({MISSING!r})\n"
        "def test_a():\n"
        "    pass\n"
        "def test_b():\n"
        "    pass\n"
    )
    result = pytester.runpytest()
    result.assert_outcomes(skipped=2)
    result.stdout.fnmatch_lines(
        [f"COVERAGE GAP: {MISSING} could not be imported, and 2 tests skipped on it*"]
    )


def test_a_whole_file_skip_is_still_a_gap(pytester):
    _with_suite_summary(pytester)
    pytester.makepyfile(
        "import pytest\n"
        f"pytest.importorskip({MISSING!r})\n"
        "def test_a():\n"
        "    pass\n"
        "def test_b():\n"
        "    pass\n"
    )
    result = pytester.runpytest()
    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(
        [f"COVERAGE GAP: {MISSING} could not be imported, and 1 test skipped on it*"]
    )


def test_a_skip_for_another_reason_is_no_gap(pytester):
    _with_suite_summary(pytester)
    pytester.makepyfile(
        "import pytest\n"
        "def test_a():\n"
        "    pytest.skip('not on this platform')\n"
        "def test_b():\n"
        "    pytest.importorskip('json')\n"
    )
    result = pytester.runpytest()
    result.assert_outcomes(skipped=1, passed=1)
    assert "COVERAGE GAP" not in result.stdout.str()
