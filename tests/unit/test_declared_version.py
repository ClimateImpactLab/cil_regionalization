"""The version pyproject.toml declares is the last release.

A manifest records the version of the library that wrote it. The
v0.6.0 tag was put on a commit that declared 0.5.0, and nothing said
so. The version is raised in the commit that is tagged, so between two
tags it is the last release, and on the commit to be tagged it is the
release about to be made.

The checks that read tags need a git checkout that holds them. A
checkout with no release tag fails here and does not skip, since a
check that sees no tag has nothing to say the version is not below.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from cil_regionalization.pipelines.montecarlo import _read_toml
from tests.conftest import _git_repo_missing

ROOT = Path(__file__).resolve().parents[2]
_RELEASE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
_HEADING = re.compile(r"^## (v\d+\.\d+\.\d+)$", re.M)


def declared_version(root: Path) -> str:
    """The version pyproject.toml declares."""
    return _read_toml(root / "pyproject.toml")["project"]["version"]


def release_headings(changelog: str) -> list[str]:
    """The release headings of a changelog, newest first, as they stand."""
    return _HEADING.findall(changelog)


def _number(tag: str) -> tuple[int, int, int]:
    return tuple(int(part) for part in _RELEASE.match(tag).groups())


def what_the_tags_say(
    declared: str, reachable: list[str], here: list[str]
) -> str | None:
    """What is wrong with ``declared`` given the release tags a commit
    can reach and those on the commit itself, or None. Tags that are not
    of the form v1.2.3 are not releases and are left out."""
    name = f"v{declared}"
    if not _RELEASE.match(name):
        return f"the declared version {declared!r} is not of the form 1.2.3"
    reachable = [t for t in reachable if _RELEASE.match(t)]
    here = [t for t in here if _RELEASE.match(t)]
    if not reachable:
        return (
            "this checkout holds no release tag, so nothing says the declared "
            f"version {declared} is not below a release. Fetch the tags "
            "(git fetch --tags, or fetch-depth: 0 in a workflow)."
        )
    wrong = sorted(t for t in here if t != name)
    if wrong:
        return (
            f"this commit carries the tag {', '.join(wrong)} and declares "
            f"{declared}. A tag goes on the commit that declares its version."
        )
    newest = max(reachable, key=_number)
    if _number(newest) > _number(name):
        return (
            f"the declared version {declared} is below {newest}, a release this "
            f"commit can reach. A manifest written here would name {declared}."
        )
    return None


def _tags(*args: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "tag", "--list", "v*", *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return out.split()


def test_the_declared_version_is_the_newest_release_heading():
    headings = release_headings((ROOT / "CHANGELOG.md").read_text())
    assert headings[0] == f"v{declared_version(ROOT)}"


@pytest.mark.skipif(_git_repo_missing(), reason="needs a git checkout")
def test_no_tag_disagrees_with_the_declared_version():
    wrong = what_the_tags_say(
        declared_version(ROOT), _tags("--merged", "HEAD"), _tags("--points-at", "HEAD")
    )
    assert wrong is None, wrong


@pytest.mark.parametrize(
    "declared, reachable, here, says",
    [
        # the v0.6.0 tag, as it was cut
        ("0.5.0", ["v0.5.0", "v0.6.0"], ["v0.6.0"], "carries the tag v0.6.0"),
        # every commit after it
        ("0.5.0", ["v0.5.0", "v0.6.0"], [], "is below v0.6.0"),
        ("0.6.0", [], [], "holds no release tag"),
        ("0.6.0", ["nightly"], [], "holds no release tag"),
        ("0.6", ["v0.5.0"], [], "not of the form"),
        # 0.10.0 is above 0.9.0, which text order gets wrong
        ("0.9.0", ["v0.9.0", "v0.10.0"], [], "is below v0.10.0"),
    ],
)
def test_a_version_the_tags_contradict_is_named(declared, reachable, here, says):
    assert says in what_the_tags_say(declared, reachable, here)


@pytest.mark.parametrize(
    "declared, reachable, here",
    [
        # between two tags
        ("0.6.0", ["v0.5.0", "v0.6.0"], []),
        # the commit to be tagged, before and after its tag
        ("0.7.0", ["v0.5.0", "v0.6.0"], []),
        ("0.7.0", ["v0.6.0", "v0.7.0"], ["v0.7.0"]),
        ("0.10.0", ["v0.9.0", "v0.10.0"], ["v0.10.0", "nightly"]),
    ],
)
def test_a_version_the_tags_allow_passes(declared, reachable, here):
    assert what_the_tags_say(declared, reachable, here) is None


def test_release_headings_come_in_the_order_of_the_file():
    text = "# Changelog\n\n## Unreleased\n\n- x\n\n## v0.6.0\n\n- y\n\n## v0.5.0\n"
    assert release_headings(text) == ["v0.6.0", "v0.5.0"]
