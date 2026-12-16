"""The roots a config declares, and a path written as a root and the
part below it.

A config names where a machine keeps its files once, in a ``[roots]``
table of names and absolute paths. Every rooted path a setting names
has to lie under one of them. A path the config gives relative resolves
against the config file's folder. The root ``config`` is the folder that
holds the config file and every such path, so one that climbs out of
the config's folder is under it too. The loader adds it and nobody
declares it.

A path under two roots goes to the deeper one. Two declared roots may
not lie one inside the other, and ``config`` may lie inside a declared
one, as it does when the config is kept beside its data. Where
``config`` is the very folder of a declared root, the declared root
holds the path, since its name means the same on every machine and
``config`` is derived.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Optional

CONFIG_ROOT = "config"


def _remote(path: str) -> bool:
    return "://" in path


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def check_roots(roots: Mapping[str, str]) -> None:
    """Raise unless every root is an absolute path and no two declared
    roots lie one inside the other. ``config`` is left out of the second
    rule."""
    for name, value in roots.items():
        if not isinstance(value, str) or not value.startswith("/"):
            raise ValueError(
                f"roots.{name} is {value!r}, which is not an absolute path. A "
                f"root is where a machine keeps the files, so it starts at /."
            )
    declared = sorted(
        (name, os.path.normpath(value))
        for name, value in roots.items()
        if name != CONFIG_ROOT
    )
    for i, (a, at_a) in enumerate(declared):
        for b, at_b in declared[i + 1 :]:
            if _under(at_a, at_b) or _under(at_b, at_a):
                raise ValueError(
                    f"roots.{a} is {at_a} and roots.{b} is {at_b}, one inside "
                    f"the other, so a path under both would have two names. "
                    f"Keep one of them."
                )


def declare_config_root(data: dict, folder: Path, relative=()) -> None:
    """Add the root ``config`` to the roots of a config read from a
    file. It is the deepest folder that holds the config file's folder
    and every path in ``relative``, the resolved paths the file gave
    relative. Raises if the file declares a root of that name."""
    declared = data.get("roots")
    if isinstance(declared, dict) and CONFIG_ROOT in declared:
        raise ValueError(
            f"roots.{CONFIG_ROOT} cannot be declared. It is the name of the "
            f"folder that holds the config file and the paths it gives "
            f"relative. Give the root another name."
        )
    if declared is None:
        data["roots"] = declared = {}
    if isinstance(declared, dict):
        declared[CONFIG_ROOT] = os.path.commonpath(
            [str(folder), *(str(path) for path in relative if not _remote(str(path)))]
        )


def holder(path: str, roots: Mapping[str, str]) -> Optional[str]:
    """The name of the deepest root ``path`` is under, or None where it
    is under none. Of a declared root and ``config`` at one folder, the
    declared root."""
    path = os.path.normpath(path)
    held = [
        # declared before derived, where the two are one folder
        (len(os.path.normpath(value)), name != CONFIG_ROOT, name)
        for name, value in roots.items()
        if _under(path, os.path.normpath(value))
    ]
    return max(held)[2] if held else None


def check_paths(
    roots: Mapping[str, str], settings: Mapping[str, Optional[str]]
) -> None:
    """Raise at the first setting whose path is rooted and under no
    root. A setting left unset, a relative name and a path of another
    scheme, as ``gs://`` is, need no root."""
    for setting, path in settings.items():
        if path is None or _remote(path) or not path.startswith("/"):
            continue
        if holder(path, roots) is None:
            raise ValueError(
                f"{setting} is {path}, which is under no root the config "
                f"declares. Add under [roots] a name and a folder that holds "
                f'it, as in <name> = "{os.path.dirname(os.path.normpath(path))}".'
            )


def rooted(path: str, roots: Mapping[str, str]):
    """``path`` as a document writes it: the root that holds it and the
    part below, as ``{"root": name, "path": part}``. A path of another
    scheme is the same on every machine and comes back as it is, and so
    does a relative one. Raises for a rooted path under no root."""
    if _remote(path) or not path.startswith("/"):
        return path
    name = holder(path, roots)
    if name is None:
        raise ValueError(f"{path} is under no declared root")
    below = os.path.relpath(os.path.normpath(path), os.path.normpath(roots[name]))
    return {"root": name, "path": Path(below).as_posix()}


def named(records, roots: Mapping[str, str]) -> dict[str, str]:
    """The table of the roots ``records`` name, each with its value, in
    the order of their names. ``records`` is anything a document holds,
    and every ``{"root": ..., "path": ...}`` in it is counted."""
    used: set[str] = set()

    def walk(value) -> None:
        if isinstance(value, dict):
            if set(value) == {"root", "path"} and isinstance(value["root"], str):
                used.add(value["root"])
            for inner in value.values():
                walk(inner)
        elif isinstance(value, (list, tuple)):
            for inner in value:
                walk(inner)

    walk(records)
    unknown = sorted(used - set(roots))
    if unknown:
        raise ValueError(
            f"a record names the root {unknown[0]!r}, which is not among the "
            f"declared roots {sorted(roots)}"
        )
    return {name: roots[name] for name in sorted(used)}


class UnderNoRoot(ValueError):
    """A path from the root of the disk that no root holds, with where
    it stood, as ``at`` and ``path``."""

    def __init__(self, at: str, path: str):
        super().__init__(
            f"{at} is {path}, a path from the root of the disk under no "
            f"declared root, and a document holds no such path"
        )
        self.at, self.path = at, path


def under_roots(value, roots: Mapping[str, str]):
    """``value`` with every string in it that is a path from the root of
    the disk written as the root that holds it and the part below.
    Raises `UnderNoRoot` for such a path under no root, and for a key
    that is one."""

    def walk(value, at: str):
        if isinstance(value, dict):
            for key in value:
                if isinstance(key, str) and key.startswith("/"):
                    raise ValueError(
                        f"a key of {at or 'the document'} is {key}, a path from "
                        f"the root of the disk, and a key cannot be written as "
                        f"a root and the part below it"
                    )
            return {
                key: walk(inner, f"{at}.{key}" if at else str(key))
                for key, inner in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [walk(inner, f"{at}[{i}]") for i, inner in enumerate(value)]
        if isinstance(value, str) and value.startswith("/"):
            if holder(value, roots) is None:
                raise UnderNoRoot(at, value)
            return rooted(value, roots)
        return value

    return walk(value, "")


def with_roots(document: dict, roots: Mapping[str, str]) -> dict:
    """``document`` as it is written: what `under_roots` makes of it,
    with the roots it then names in a table under ``roots``. Raises as
    `under_roots` does, and for a document that has a table already."""
    if "roots" in document:
        raise ValueError(
            "the document already holds a table of roots, so its paths were "
            "written under them once and are not written again"
        )
    written = under_roots(document, roots)
    return {"roots": named(written, roots), **written}


def places(value, table: Mapping[str, str]):
    """``value`` with every root's name and part below it written as
    the whole path ``table`` gives it, which is what `under_roots`
    started from. A root the table does not have stays as it is."""
    if isinstance(value, dict):
        if set(value) == {"root", "path"} and value["root"] in table:
            return os.path.normpath(os.path.join(table[value["root"]], value["path"]))
        return {key: places(inner, table) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [places(inner, table) for inner in value]
    return value


def shown(value, table: Optional[Mapping[str, str]] = None) -> str:
    """A path a document holds, as a sentence says it. A root's name and
    the part below it come back as the whole path where ``table`` has
    the root, and as the part and the root's name where it does not."""
    if isinstance(value, dict) and set(value) == {"root", "path"}:
        whole = places(value, table or {})
        if isinstance(whole, str):
            return whole
        return f"{value['path']} under the root {value['root']}"
    return str(value)


def in_a_note(value, roots: Mapping[str, str]) -> str:
    """A path as a note a document keeps says it, by the part below its
    root and the root's name, since a document holds no path from the
    root of the disk. One under no root is said to be so and is not
    given."""
    if isinstance(value, str) and value.startswith("/"):
        if holder(value, roots) is None:
            return "a place under no root the config declares"
        value = rooted(value, roots)
    return repr(shown(value))
