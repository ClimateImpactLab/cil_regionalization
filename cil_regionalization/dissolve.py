"""Prepare target geometry layers by dissolving a finer polygon layer.

Sources like the combined GADM file ship every admin level in one layer
at the deepest granularity, and the target file of each level is
dissolved out of it on the key columns the caller declares. A dissolve
raises if a key column is missing or null, if the dissolved keys are not
unique, or if the total planar area changes by more than a tolerance, as
it does when pieces of the source overlap each other. Invalid source
geometries are repaired with `shapely.make_valid` first, and counted.

`prepare_target_layers` dissolves several levels from one read of the
source and writes GeoParquet files and a JSON provenance manifest. Name
columns are carried verbatim for orientation only, and are never keys.
"""

from __future__ import annotations

import json
import sqlite3
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import geopandas as gpd
import pandas as pd
import shapely

from cil_regionalization.manifest import (
    TARGETS_MANIFEST_VERSION,
    check_file_set_unchanged,
    collect_environment,
    collect_package_versions,
    geometry_file_set,
    hash_file,
    python_version,
)


def _geopackage_layers(path: Path) -> dict[str, int]:
    """The feature layers of the GeoPackage at ``path`` with the features
    each holds, read from its own tables and not through the reader that
    reads the geometry. The file is opened as one that cannot change, so
    SQLite writes nothing beside it."""
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        names = [
            row[0]
            for row in con.execute(
                "select table_name from gpkg_contents "
                "where data_type = 'features' order by table_name"
            )
        ]
        return {
            name: con.execute(
                'select count(*) from "{}"'.format(name.replace('"', '""'))
            ).fetchone()[0]
            for name in names
        }
    finally:
        con.close()


def _planar_area(geometry: gpd.GeoSeries) -> pd.Series:
    """Planar area in coordinate units, without the warning geopandas
    gives for a geographic CRS."""
    # Planar area is the conservation metric on purpose. Dissolving is a
    # union, so the metric only has to be consistent before and after,
    # and planar area is cheap at this scale. Geodesic areas belong to the
    # weight engine, not to layer preparation.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*geographic CRS.*", category=UserWarning
        )
        return geometry.area


@dataclass(frozen=True)
class DissolveReport:
    """Accounting for one dissolved level.

    ``worst_units`` lists the units with the largest area difference
    between the sum of their source pieces and their union, largest
    first. A positive difference means the unit's pieces overlap each
    other in the source and the union counted the shared area once.
    """

    n_source_features: int
    n_units: int
    n_repaired_geometries: int
    source_area: float
    dissolved_area: float
    area_rel_diff: float
    tolerance: float
    worst_units: tuple[dict, ...] = ()


@dataclass(frozen=True)
class LevelSpec:
    """One target level, with its output name, its key columns and the
    name columns it carries."""

    name: str
    key_columns: tuple[str, ...]
    name_columns: tuple[str, ...] = ()


def dissolve_layer(
    gdf: gpd.GeoDataFrame,
    key_columns: Sequence[str],
    *,
    name_columns: Sequence[str] = (),
    area_rel_tol: float = 1e-6,
) -> tuple[gpd.GeoDataFrame, DissolveReport]:
    """Dissolve `gdf` to one row per key combination, returned with its
    `DissolveReport`.

    Name columns are aggregated by first value per unit. Raises if a key
    or name column is missing, if a key is null, if the dissolved keys
    are not unique, or if total planar area is not conserved within
    `area_rel_tol`.
    """
    keys = list(key_columns)
    names = [c for c in name_columns if c not in keys]
    missing = [c for c in keys + names if c not in gdf.columns]
    if missing:
        raise ValueError(f"dissolve: source is missing columns {missing}")

    null_mask = gdf[keys].isna().any(axis=1)
    if null_mask.any():
        offenders = gdf.loc[null_mask, keys].drop_duplicates().head(10)
        raise ValueError(
            f"dissolve: {int(null_mask.sum())} source features have null key "
            f"values on {keys}; first offenders:\n"
            f"{offenders.to_string(index=False)}"
        )

    work = gdf[keys + names + ["geometry"]].copy()
    invalid_mask = ~work.geometry.is_valid
    n_repaired = int(invalid_mask.sum())
    if n_repaired > 0:
        repaired = work.geometry.copy()
        repaired.loc[invalid_mask] = work.loc[invalid_mask, "geometry"].apply(
            shapely.make_valid
        )
        work = work.set_geometry(repaired)

    source_area = float(_planar_area(work.geometry).sum())

    if names:
        dissolved = work.dissolve(
            by=keys, as_index=False, aggfunc={c: "first" for c in names}
        )
    else:
        # dissolve requires at least one aggregated column; a throwaway
        # constant serves when no name columns are carried.
        dissolved = (
            work.assign(_carry=1)
            .dissolve(by=keys, as_index=False, aggfunc={"_carry": "first"})
            .drop(columns=["_carry"])
        )

    if dissolved.duplicated(subset=keys).any():
        dupes = dissolved.loc[dissolved.duplicated(subset=keys, keep=False), keys]
        raise ValueError(
            f"dissolve: duplicate keys after dissolve (should be impossible): "
            f"{dupes.head(10).to_string(index=False)}"
        )

    dissolved_area = float(_planar_area(dissolved.geometry).sum())
    scale = max(abs(source_area), abs(dissolved_area))
    rel = abs(source_area - dissolved_area) / scale if scale > 0 else 0.0

    # Per-unit accounting: which units' pieces overlap each other. The
    # difference of sums equals the sum of per-unit differences, so the
    # global check's failures are always attributable here.
    piece_sums = (
        work.assign(_a=_planar_area(work.geometry))
        .groupby(keys, sort=False)["_a"]
        .sum()
    )
    unit_areas = _planar_area(dissolved.set_index(keys).geometry)
    unit_diff = (piece_sums - unit_areas).sort_values(ascending=False)
    worst = tuple(
        {
            **dict(zip(keys, k if isinstance(k, tuple) else (k,))),
            "piece_area_sum": float(piece_sums.loc[k]),
            "union_area": float(unit_areas.loc[k]),
            "overlap_area": float(d),
        }
        for k, d in unit_diff.head(5).items()
        if abs(d) > 0.0
    )

    report = DissolveReport(
        n_source_features=len(gdf),
        n_units=len(dissolved),
        n_repaired_geometries=n_repaired,
        source_area=source_area,
        dissolved_area=dissolved_area,
        area_rel_diff=rel,
        tolerance=area_rel_tol,
        worst_units=worst,
    )
    if rel > area_rel_tol:
        raise ValueError(
            f"dissolve: total area not conserved (source {source_area:.10g}, "
            f"dissolved {dissolved_area:.10g}, rel diff {rel:.3e} > tolerance "
            f"{area_rel_tol:.1e}). Overlapping source pieces lose area under "
            f"union; worst units: {list(worst)}. Inspect the source, and if "
            f"the overlap is a measured property of it, pass an explicit "
            f"tolerance with the measurement documented."
        )
    return dissolved.reset_index(drop=True), report


def prepare_target_layers(
    source_path: str | Path,
    levels: Iterable[LevelSpec],
    out_dir: str | Path,
    *,
    version: str,
    area_rel_tol: float = 1e-6,
    drop_query: str | None = None,
    repair=None,
    repair_record: dict | None = None,
    layer: str | None = None,
) -> dict:
    """Read `source_path` once, dissolve each level, write GeoParquet.

    ``layer`` names the layer to read from a GeoPackage, which can hold
    several, and has no default there. A shapefile and a GeoParquet hold
    one, and take none.

    ``drop_query`` optionally names source features to exclude before
    dissolving, as a pandas query. Only the columns some level declares
    are read, so the query may use only those. ``repair`` optionally
    edits the source frame before ``drop_query`` and dissolving, as a
    callable taking and returning the frame, and must not change the
    number of features. It comes with ``repair_record``, a JSON
    serializable account of what was changed, on how many rows and on
    what evidence. The manifest records the query, the number of
    features it dropped and the repair record as given.

    Returns the provenance manifest, also written to
    ``<out_dir>/targets.manifest.json``, with the source identity and
    checksum, every file of the source's set, each level's file with its
    size and checksum, per-level
    counts and area accounting, the version label to
    use as ``regions.version`` in weight configs, the package versions,
    the Python, and the machine and geometry libraries as
    `collect_environment` gives them.
    ``source_set`` and ``source_not_read`` are what `geometry_file_set`
    gives of the source, taken before it is read, and ``source_sha256``
    stays the checksum of the file named. A GeoPackage's layer is under
    ``source_layer`` with the features it holds, counted in the file's
    own tables, and a layer named of another format by its name alone.
    Raises if only one of ``repair`` and ``repair_record`` is given, if
    the source has no CRS, if ``repair`` changes the number of features,
    or if ``drop_query`` matches nothing. Raises for a GeoPackage with
    no ``layer`` named, with a layer it does not hold, or whose read
    gives another number of features than its layer holds, for a
    ``layer`` named of a format that takes none, and if a file of the
    source's set has another size after the read or a file has come to
    lie beside it.
    """
    # drop_query and repair exist for documented source defects, such as
    # features whose area duplicates others or a key field left blank on
    # features whose correct value the source itself states. Both are
    # recorded so that every edit to source data is a visible editorial
    # decision, never a silent one.
    if (repair is None) != (repair_record is None):
        raise ValueError(
            "prepare_target_layers: repair and repair_record come together; "
            "an edit to source data must carry its recorded account"
        )
    levels = list(levels)
    source_path = Path(source_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    needed: list[str] = []
    for spec in levels:
        for c in list(spec.key_columns) + list(spec.name_columns):
            if c not in needed:
                needed.append(c)
    suffix = source_path.suffix.lower()
    layered = suffix == ".gpkg"
    if layered and layer is None:
        raise ValueError(
            f"prepare_target_layers: {source_path} is a GeoPackage, which can "
            f"hold several layers, and no layer is named. It holds "
            f"{sorted(_geopackage_layers(source_path))}."
        )
    if layer is not None and suffix in (".shp", ".parquet", ".geoparquet"):
        raise ValueError(
            f"prepare_target_layers: layer {layer!r} is named for "
            f"{source_path}, and a {suffix} file holds one layer and takes no "
            f"name for it"
        )
    files = geometry_file_set(source_path)
    layer_features = None
    if suffix in (".parquet", ".geoparquet"):
        gdf = gpd.read_parquet(source_path, columns=needed + ["geometry"])
    elif layer is None:
        gdf = gpd.read_file(source_path, columns=needed)
    else:
        held = _geopackage_layers(source_path) if layered else None
        if held is not None and layer not in held:
            raise ValueError(
                f"prepare_target_layers: {source_path} has no layer {layer!r}. "
                f"It holds {sorted(held)}."
            )
        gdf = gpd.read_file(source_path, columns=needed, layer=layer)
        layer_features = held[layer] if held is not None else None
        if layer_features is not None and len(gdf) != layer_features:
            raise ValueError(
                f"prepare_target_layers: layer {layer!r} of {source_path} "
                f"holds {layer_features} features and the read gave {len(gdf)}"
            )
    check_file_set_unchanged(source_path, files)
    if gdf.crs is None:
        raise ValueError(
            f"prepare_target_layers: {source_path} has no CRS; target layers "
            f"must carry one so the weight engine's lon/lat assumptions hold"
        )

    n_read = len(gdf)
    if repair is not None:
        gdf = repair(gdf)
        if len(gdf) != n_read:
            raise ValueError(
                f"prepare_target_layers: repair changed the feature count "
                f"({n_read} to {len(gdf)}); repairs edit values, drop_query "
                f"removes features"
            )
    n_dropped = 0
    if drop_query is not None:
        keep = ~gdf.index.isin(gdf.query(drop_query).index)
        n_dropped = int((~keep).sum())
        if n_dropped == 0:
            raise ValueError(
                f"prepare_target_layers: drop_query {drop_query!r} matched "
                f"no features; a stale exclusion hides a change in the source"
            )
        gdf = gdf.loc[keep].reset_index(drop=True)

    own = next(e for e in files["files"] if e["file"] == source_path.name)
    manifest: dict = {
        "manifest_version": TARGETS_MANIFEST_VERSION,
        "source": str(source_path),
        "source_sha256": own["sha256"],
        "source_set": files["files"],
        "source_crs": str(gdf.crs),
        "n_source_features": n_read,
        "n_dropped_features": n_dropped,
        "drop_query": drop_query,
        "repair": repair_record,
        "version": version,
        "package_versions": collect_package_versions(),
        "python_version": python_version(),
        "environment": collect_environment(),
        "levels": {},
        "note": (
            "Name columns are carried verbatim from the source for "
            "orientation only and must never be used as join keys; the key "
            "columns are the stable identifiers."
        ),
    }
    if "not_read" in files:
        manifest["source_not_read"] = files["not_read"]
    if layer is not None:
        manifest["source_layer"] = {"name": layer}
        if layer_features is not None:
            manifest["source_layer"]["features"] = layer_features
    for spec in levels:
        layer, report = dissolve_layer(
            gdf,
            spec.key_columns,
            name_columns=spec.name_columns,
            area_rel_tol=area_rel_tol,
        )
        path = out / f"{spec.name}.parquet"
        layer.to_parquet(path, index=False)
        manifest["levels"][spec.name] = {
            "path": str(path),
            "size": path.stat().st_size,
            "sha256": hash_file(path),
            "key_columns": list(spec.key_columns),
            "name_columns": list(spec.name_columns),
            **asdict(report),
        }

    manifest_path = out / "targets.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    manifest["manifest_path"] = str(manifest_path)
    return manifest
