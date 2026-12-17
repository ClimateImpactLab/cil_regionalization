"""The run manifest, a small JSON file written next to a weights file.

It records the config hash, the input identifiers (file checksums or BQ
table ids), the package versions, the backend, the fallback counts of
each weight, the timing and the row counts, so that a reader of the
weights file can tell what produced it and how to produce it again.

It also names the fields, in any manifest the package writes, that a run
measures and that describe its machine, and compares two manifests with
those fields set apart.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from cil_regionalization.grid import GridSpec

from cil_regionalization.config import Config
from cil_regionalization.schema import OutputSchema


# The version of each kind of document the package writes, under the key
# "manifest_version". A document without the key was written before
# versions. A number moves when what its document holds changes.
#
# The statistics manifest, of stage "all", "reduce", "combine" or
# "regroup", and of a run refused at a leaf.
# 1: what made the leaves under "aggregation" with its hash, beside
# "paths" and "group_col", the statistics file under "statistics" by its
# size and sha256, every other file it names in the same form, the
# targets measured by their weights under "target_coverage", and what
# made the statistics under "statistics_identity" with its hash
# 2: under "units", the units a file run's leaves state, where the run
# subtracts NetCDF files and so compares them. A run that compares no
# units writes no key, so from version 2 an absent key means nothing was
# compared, and below it that nothing was recorded.
# 3: under "roots", the roots the document names, with every path the run
# read as a root's name and the part below it, the leaves manifest by its
# path from the document's own folder, and the leaves in the plan's order.
# A reduce copies no path from the leaves manifest it names. A combined
# and a regrouped run read their leaves manifests, so they name each by
# a root and the part below it.
STATISTICS_MANIFEST_VERSION = 3
# The weights manifest.
# 1: a gs:// write records each file's sha256 under "outputs", as a local
# write does
# 2: under "input_sets", every file behind each geometry input read from
# a local path, as `geometry_file_set` gives it
# 3: under "environment", the machine and the geometry libraries the run
# was made with, as `collect_environment` gives them
WEIGHTS_MANIFEST_VERSION = 3
# The manifest of the target layers `prepare_target_layers` writes.
# 1: each level's file by its size and sha256
# 2: every file of the source's set by its size and sha256, or as absent,
# under "source_set", the other files of the source's stem under
# "source_not_read" where the format's set is known, and the layer read
# from a GeoPackage with its feature count under "source_layer"
# 3: under "environment", the machine and the geometry libraries the
# layers were made with, and the Python under "python_version"
TARGETS_MANIFEST_VERSION = 3


_TRACKED_PACKAGES: tuple[str, ...] = (
    "cil_regionalization",
    "geopandas",
    "shapely",
    "pyproj",
    "exactextract",
    "rasterio",
    "pyarrow",
    "pydantic",
    "pandas",
    "numpy",
)


@dataclass
class Manifest:
    config_hash: str
    backend: str
    coverage: str
    # Grid fields are None in polygon mode (source_mode == "polygons").
    lon_convention: str | None
    grid_mode: str | None
    grid_resolution: float | None
    package_versions: dict[str, str]
    python_version: str
    # Which side of the intersection the weights sum to 1 within
    # (per_destination or per_source). Consumers check this against the
    # operation they intend via `schema.require_normalization`. A manifest
    # that does not record it is refused rather than read as either.
    normalization: str
    # "grid" or "polygons": which geometry supplied the source units.
    source_mode: str = "grid"
    # The config's project name and description, carried verbatim so a
    # weight file states what it is for in its own words (including any
    # compatibility statement the config author wrote).
    project_name: str | None = None
    project_description: str | None = None
    # Vintage labels from the config: regions.version (the target side,
    # required in polygon mode) and source.version (the polygon source
    # side). None for grid runs that do not declare them.
    regions_version: str | None = None
    source_version: str | None = None
    # Column roles of the written frame, filled in by the backends from
    # the OutputSchema. They make a weights artifact self-describing so
    # the application layer can reconstruct the schema from the manifest
    # alone. None only in manifests written before these fields existed.
    id_fields: list[str] | None = None
    source_key_columns: list[str] | None = None
    weight_names: list[str] | None = None
    # Coverage accounting for polygon-mode artifacts: threshold, count,
    # and the source units whose intersected area falls short of their
    # own total (each with its coverage_ratio), plus whether the target
    # set was filtered (a subset run). None on artifacts that predate
    # the accounting or on grid runs. The application layer refuses
    # artifacts whose count is nonzero unless explicitly allowed: a
    # partially covered unit's weights sum to 1 over a sliver, and
    # sum-to-one gives no warning.
    partial_coverage: dict[str, Any] | None = None
    inputs: dict[str, str] = field(default_factory=dict)
    # Every file behind each geometry input read from a local path, keyed
    # as in ``inputs``, as `geometry_file_set` gives it. A shapefile's
    # attributes, which hold its keys, are in a file ``inputs`` does not
    # name. Empty on a manifest written before version 2.
    input_sets: dict[str, Any] = field(default_factory=dict)
    # The machine and the geometry libraries the run was made with, as
    # `collect_environment` gives them. A segment's area comes out of
    # them, and two machines have given two areas for one segment. Empty
    # on a manifest written before version 3.
    environment: dict[str, Any] = field(default_factory=dict)
    # SHA256 of each written output file, keyed by filename, recorded by
    # the writer after the file lands. The fetch layer verifies a
    # downloaded weights file against this before loading it; a manifest
    # without the entry (written before the field existed, or by a gs://
    # write before manifest version 1) cannot be fetch-verified.
    outputs: dict[str, str] = field(default_factory=dict)
    fallback_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    # Per-case accounting of source units that could not flow through an
    # application run (unmatched / zero_weight / absent_from_data), written
    # by `validate.enforce_source_policies` under the "skip" policies.
    # Counts are always present once the check has run, so an empty dict
    # means the check did not run, not that nothing was dropped.
    source_coverage: dict[str, Any] = field(default_factory=dict)
    row_counts: dict[str, int] = field(default_factory=dict)
    timing_seconds: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    manifest_version: int = WEIGHTS_MANIFEST_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, default=str)

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json())
        return p


def hash_config(cfg: Config) -> str:
    """Stable SHA256 of the validated config, in canonical JSON form."""
    payload = json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_record(path: str | Path, folder: str | Path) -> dict:
    """The file at ``path`` as a manifest in ``folder`` names it, by its
    name relative to the folder, its size and its sha256, so the two can
    be moved together and checked against each other."""
    path = Path(path)
    return {
        "file": path.relative_to(folder).as_posix(),
        "size": path.stat().st_size,
        "sha256": hash_file(path),
    }


def hash_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA256 of a file's contents. Used for tracked local inputs."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


# The files a reader opens for a shapefile, by extension: the geometry,
# its index, the attributes, which hold every key, the CRS and the
# encoding of the attributes' text.
_SHAPEFILE_SET = (".shp", ".shx", ".dbf", ".prj", ".cpg")
_ONE_FILE = (".parquet", ".geoparquet")
# What SQLite leaves beside a GeoPackage it has not finished writing, by
# what it adds to the file's name, with what each says of the file. The
# log is looked for first, since its index says what it says only where
# the log is not there.
_BESIDE_A_GEOPACKAGE = {
    "-wal": (
        "It is the file's write-ahead log and can hold pages that are not "
        "in the file. A reader reads them, and folds them into the file as "
        "it closes"
    ),
    "-journal": (
        "It is the journal of a write that did not finish, so the file "
        "holds a part of that write"
    ),
    "-shm": (
        "It is the index of a write-ahead log, and the log is not there, so "
        "what the log held is in no file here"
    ),
}


def _shapefile_set(
    source: str, names: Sequence[str]
) -> tuple[dict[str, str | None], list[str]]:
    """The set of the shapefile named ``source`` among the ``names`` of
    its folder, as each extension of the set with the name that holds it,
    or None where no name does, and the other names of the same stem.
    Raises where two names hold one extension, as ``a.dbf`` and ``a.DBF``
    do."""
    stem = source.rpartition(".")[0]
    same_stem = [n for n in names if n.startswith(stem + ".")]
    held: dict[str, str | None] = {}
    for wanted in _SHAPEFILE_SET:
        found = sorted(n for n in same_stem if n[len(stem) :].lower() == wanted)
        if len(found) > 1:
            raise ValueError(
                f"{' and '.join(found)} both hold the {wanted} of {source}, and "
                f"a record cannot say which of them a reader opens"
            )
        held[wanted] = found[0] if found else None
    in_set = set(held.values())
    return held, sorted(n for n in same_stem if n not in in_set)


def geometry_file_set(path: str | Path) -> dict:
    """Every file behind the geometry file at ``path``, as a manifest
    names them, taken before the file is read.

    ``files`` holds each file of the set by its name, size and sha256,
    or as absent. A shapefile's set is its ``.shp``, ``.shx``, ``.dbf``,
    ``.prj`` and ``.cpg``. A GeoParquet's is the file. A GeoPackage's is
    the file with the ``-wal``, ``-shm`` and ``-journal`` SQLite keeps
    beside one it has not finished writing, each of which has to be
    absent. ``not_read`` names the other files of the same stem, for
    these three formats and for no other, whose set is not known here.

    Raises for a GeoPackage with one of the three beside it, since the
    file's bytes are then not what a reader reads, and for a shapefile
    two of whose files hold one extension.
    """
    path = Path(path)
    folder, name = path.parent, path.name
    names = [p.name for p in folder.iterdir() if p.is_file()]
    stem = name.rpartition(".")[0]
    suffix = path.suffix.lower()

    def absent(file: str) -> dict:
        return {"file": file, "absent": True}

    if suffix == ".shp":
        held, others = _shapefile_set(name, names)
        files = [
            absent(f"{stem}{extension}")
            if found is None
            else file_record(folder / found, folder)
            for extension, found in held.items()
        ]
        return {"files": files, "not_read": others}
    if suffix == ".gpkg":
        for added, means in _BESIDE_A_GEOPACKAGE.items():
            if name + added in names:
                raise ValueError(
                    f"{name + added} lies beside {path}. {means}, and the "
                    f"file's checksum would not be of what is read. No option "
                    f"reads a GeoPackage with it there. It goes when the "
                    f"program that holds the file open closes it, or when the "
                    f"sqlite3 shell reads from the file once, as in sqlite3 "
                    f"{name} 'select count(*) from gpkg_contents;', and the "
                    f"file is whole after that."
                )
        beside = [name + added for added in ("-wal", "-shm", "-journal")]
        others = sorted(
            n for n in names if n.startswith(stem + ".") and n not in (name, *beside)
        )
        return {
            "files": [file_record(path, folder)] + [absent(b) for b in beside],
            "not_read": others,
        }
    record: dict = {"files": [file_record(path, folder)]}
    if suffix in _ONE_FILE:
        record["not_read"] = sorted(
            n for n in names if n.startswith(stem + ".") and n != name
        )
    return record


def check_file_set_unchanged(path: str | Path, record: dict) -> None:
    """Raise if a file of ``record``, which `geometry_file_set` took of
    the geometry file at ``path`` before it was read, has another size
    after the read, or has gone, or was absent and is there. The record
    would then name bytes the read did not have."""
    folder = Path(path).parent
    for entry in record["files"]:
        file = folder / entry["file"]
        if entry.get("absent"):
            if file.exists():
                raise ValueError(
                    f"{file} was not there before {path} was read and is "
                    f"there after it, so another program wrote beside the "
                    f"file during the read"
                )
        elif not file.exists():
            raise ValueError(
                f"{file} was there before {path} was read and has gone since"
            )
        elif file.stat().st_size != entry["size"]:
            raise ValueError(
                f"{file} held {entry['size']} bytes before {path} was read "
                f"and holds {file.stat().st_size} after it, so its recorded "
                f"checksum is not of the bytes that were read"
            )


def collect_package_versions(
    packages: tuple[str, ...] = _TRACKED_PACKAGES,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in packages:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "unavailable"
    return out


def _cpu_model(cpuinfo: str | Path = "/proc/cpuinfo") -> str:
    """The processor's model as the system names it, from ``cpuinfo`` on
    Linux and from sysctl on macOS, or "unavailable"."""
    try:
        if platform.system() == "Darwin":
            named = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            return named or "unavailable"
        for line in Path(cpuinfo).read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name" and value.strip():
                return value.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unavailable"


def _gdal_of(module_name: str, attribute: str) -> str:
    """The GDAL the reader ``module_name`` was built with, which it holds
    under ``attribute``, or "unavailable" where the reader is not
    installed."""
    try:
        module = __import__(module_name)
    except ImportError:
        return "unavailable"
    return str(getattr(module, attribute, "unavailable"))


def collect_environment() -> dict:
    """The machine and the geometry libraries of this process, as a
    manifest records them: the machine's architecture, its system and
    release, its processor's model, GEOS as shapely holds it, PROJ as
    pyproj holds it, and GDAL as each of pyogrio and rasterio holds it.
    The two readers bring a GDAL each, and they need not be the same
    one. A reader that is not installed is "unavailable"."""
    import pyproj
    import shapely

    return {
        "machine": platform.machine(),
        "system": platform.system(),
        "release": platform.release(),
        "cpu": _cpu_model(),
        "geos": shapely.geos_version_string,
        "proj": pyproj.proj_version_str,
        "gdal": {
            "pyogrio": _gdal_of("pyogrio", "__gdal_version_string__"),
            "rasterio": _gdal_of("rasterio", "__gdal_version__"),
        },
    }


def record_schema(manifest: Manifest, schema: OutputSchema) -> None:
    """Copy the schema's id fields, source key columns and weight names
    into the manifest, which `WeightsArtifact.load` needs to rebuild the
    schema."""
    manifest.id_fields = list(schema.id_fields)
    manifest.source_key_columns = list(schema.source_units.key_columns)
    manifest.weight_names = list(schema.weight_names)


def python_version() -> str:
    """The version of the Python running this process, as a manifest
    records it."""
    return sys.version.split()[0]


def build_manifest(cfg: Config) -> Manifest:
    """A Manifest holding what the config says of the run, for the backend
    to fill in with the rest. A grid run's ``source_version`` is the
    grid's own identity, as `GridSpec.source_version` writes it."""
    return Manifest(
        config_hash=hash_config(cfg),
        backend=cfg.backend.kind,
        coverage=cfg.backend.coverage,
        project_name=cfg.project.name,
        project_description=cfg.project.description,
        lon_convention=cfg.grid.lon_convention if cfg.grid is not None else None,
        grid_mode=cfg.grid.mode if cfg.grid is not None else None,
        grid_resolution=cfg.grid.resolution if cfg.grid is not None else None,
        package_versions=collect_package_versions(),
        python_version=python_version(),
        environment=collect_environment(),
        normalization=cfg.normalization,
        source_mode="polygons" if cfg.source is not None else "grid",
        regions_version=cfg.regions.version,
        # grid-mode sources are versioned by the grid's own identity, so
        # grid artifacts pass the application-time version check the same
        # way polygon artifacts do
        source_version=(
            cfg.source.version
            if cfg.source is not None
            else GridSpec.from_config(cfg.grid).source_version
        ),
    )


# Fields of a manifest that hold a reading taken while the run ran, or a
# value set by one. They vary between two runs of one config on one
# machine, so a comparison leaves them out. A name stands for its whole
# value wherever it appears in a manifest.
MEASURED_FIELDS: frozenset[str] = frozenset(
    {
        "worker_peak_gb",
        "max_worker_peak_gb",
        "failed_opens",
        "measured_bytes_per_row",
        "measured_growth_bytes",
        "worker_setup_peak_bytes",
        "peak_after_block_bytes",
        "every_block",
        "over_every_block",
        "unavailable",
        "judged",
        "timing_seconds",
        "seconds",
    }
)

# Fields of a manifest that describe the machine the run was made on.
# They say what produced the numbers, so only a comparison across
# machines leaves them out, and it shows both sides' values.
MACHINE_FIELDS: frozenset[str] = frozenset(
    {
        "package_versions",
        "python_version",
        "engine",
        "aggregate_threads",
        "threads",
        "measure",
        "not_judged_here",
        "start_method",
        "zarr_python",
        # a document's table of roots, which says where the machine kept
        # the files the document names
        "roots",
        # the hash of a leaves manifest's file, whose bytes hold its
        # roots and its machine fields and nothing a run measured
        "leaves_manifest_sha256",
        # the machine and the geometry libraries, as
        # `collect_environment` gives them
        "environment",
    }
)

# The hash of what a document says, where one document names another by
# a record. Beside it, "sha256" and "size" are those of the document's
# file. A document may hold what its run measured, as the leaves
# manifest of a delta run holds the seconds each leaf took, so those two
# vary between two runs on one machine and are left out as a measured
# field is. A file named by its bytes alone has no such hash beside
# them, and its two values are judged.
CONTENT_FIELD = "content_sha256"
_OF_THE_FILE: frozenset[str] = frozenset({"sha256", "size"})


@dataclass(frozen=True)
class ManifestComparison:
    """Two manifests compared by `compare_manifests`. ``differences``
    holds the path of each field that differs, and ``machine`` the path
    and both sides' values of each machine field, which is filled only
    for a comparison across machines."""

    equal: bool
    differences: tuple[str, ...]
    across_machines: bool
    machine: tuple[tuple[str, Any, Any], ...]

    def report(self) -> str:
        """The verdict in words. Across machines, each machine field's
        two values are written beside it, since leaving them out of the
        verdict claims the two machines are equivalent."""
        lines = [
            "equal, with the measured fields left out"
            if self.equal
            else f"differ at {', '.join(self.differences)}, with the measured "
            f"fields left out"
        ]
        if self.across_machines:
            lines.append(
                "compared across machines, so the machine fields are not in the "
                "verdict, and each side's is here:"
            )
            lines += [f"  {path}: {a!r} | {b!r}" for path, a, b in self.machine]
        return "\n".join(lines)


def _left_out(key: Any, beside: Any, across_machines: bool) -> bool:
    """Whether the comparison leaves the field ``key`` out of its
    verdict. ``beside`` is the fields it stands among."""
    if key in MEASURED_FIELDS or (key in _OF_THE_FILE and CONTENT_FIELD in beside):
        return True
    return across_machines and key in MACHINE_FIELDS


def judged(manifest: Any, *, across_machines: bool = False) -> Any:
    """What `compare_manifests` judges of ``manifest``: the manifest
    without the fields `MEASURED_FIELDS` names, without the hash and
    the size of a document's file where the hash of what the document
    says stands beside them, and, across machines, without the fields
    `MACHINE_FIELDS` names. Two manifests agree where what is judged of
    each is the same."""

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: walk(inner)
                for key, inner in value.items()
                if not _left_out(key, value, across_machines)
            }
        if isinstance(value, list):
            return [walk(inner) for inner in value]
        return value

    return walk(manifest)


def compare_manifests(a: Any, b: Any, *, across_machines: bool = False):
    """Whether two manifests agree in what `judged` gives of each, as a
    `ManifestComparison`. On one machine `MACHINE_FIELDS` are compared
    like any field. With ``across_machines`` they are left out of the
    verdict and their values on both sides are kept in the result. NaN
    agrees with NaN."""
    differences: list[str] = []
    machine: list[tuple[str, Any, Any]] = []

    def walk(x: Any, y: Any, at: str) -> None:
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y), key=str):
                path = f"{at}.{key}" if at else str(key)
                if key not in x or key not in y:
                    differences.append(path)
                else:
                    walk(x[key], y[key], path)
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                differences.append(at)
                return
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{at}[{i}]")
        elif not (
            x == y
            or (isinstance(x, float) and isinstance(y, float) and x != x and y != y)
        ):
            differences.append(at)

    def sides(x: Any, y: Any, at: str) -> None:
        """Both sides' values of each field left out for the machine."""
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y), key=str):
                path = f"{at}.{key}" if at else str(key)
                beside = set(x) | set(y)
                if _left_out(key, beside, False):
                    continue
                if _left_out(key, beside, True):
                    machine.append((path, x.get(key), y.get(key)))
                elif key in x and key in y:
                    sides(x[key], y[key], path)
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y)):
                sides(u, v, f"{at}[{i}]")

    walk(
        judged(a, across_machines=across_machines),
        judged(b, across_machines=across_machines),
        "",
    )
    if across_machines:
        sides(a, b, "")
    return ManifestComparison(
        equal=not differences,
        differences=tuple(differences),
        across_machines=across_machines,
        machine=tuple(machine),
    )
