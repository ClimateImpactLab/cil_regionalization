import os

# Every test config reads under the test's own temporary folder, wherever
# pytest puts it, so the tests declare the disk itself as their one root.
# The tests of roots declare their own.
ROOTS = {"disk": "/"}


def under_disk(path) -> dict:
    """A path as a document of such a config names it."""
    return {"root": "disk", "path": str(path).lstrip("/")}


def absolute(document, at: str = "") -> list[str]:
    """Where ``document`` holds a string that starts at the root of the
    disk, outside its table of roots."""
    if isinstance(document, dict):
        return [
            found
            for key, value in document.items()
            if not (at == "" and key == "roots")
            for found in absolute(value, f"{at}.{key}" if at else key)
        ]
    if isinstance(document, list):
        return [found for value in document for found in absolute(value, f"{at}[*]")]
    return [at] if isinstance(document, str) and document.startswith("/") else []


def from_the_disk(document: dict) -> dict:
    """``document`` as one written before a document named its roots:
    each root's name and part below it as the whole path its table
    gives, and no table."""
    table = document["roots"]

    def whole(value):
        if isinstance(value, dict):
            if set(value) == {"root", "path"}:
                return os.path.normpath(
                    os.path.join(table[value["root"]], value["path"])
                )
            return {key: whole(inner) for key, inner in value.items()}
        if isinstance(value, list):
            return [whole(inner) for inner in value]
        return value

    return whole({key: value for key, value in document.items() if key != "roots"})
