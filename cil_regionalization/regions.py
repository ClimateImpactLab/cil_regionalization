"""Region loading and geometry preparation.

A `RegionSet` holds the regions of a run in one of two modes. In local
mode the geometries are read from a shapefile or GeoParquet into a
GeoDataFrame, with the filters and the invalid-geometry policy applied
up front. In BigQuery mode only the table id is held, and the BigQuery
backend joins against the table in SQL. Both have `is_local`, `table`,
`iter_regions` and `len`, and the last two raise in BigQuery mode.
Region ids are opaque join keys, and nothing in the package parses
them.
"""

# A profile of the world-combo-201710 impact region ids, for people
# reasoning about that version's names. Nothing in code relies on it.
# The ids mix bare ISO3 codes for countries carried as a single region
# (Aruba), dotted codes for admin subdivisions and R-suffixed clustering
# remainders (Andorra). On that version's BigQuery geometries table no
# country prefix has both a bare-country row and child rows, which made
# prefix rollups safe there. That is a property of one version that the
# next may break silently, which is why ids are treated as opaque.

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import geopandas as gpd
import shapely

from cil_regionalization.config import InvalidGeomPolicy, RegionsConfig
from cil_regionalization.manifest import check_file_set_unchanged, geometry_file_set


logger = logging.getLogger(__name__)


@dataclass
class RegionSet:
    id_fields: list[str]
    on_invalid_geometry: InvalidGeomPolicy
    table: str | None = None
    gdf: gpd.GeoDataFrame | None = None
    # Filled in by from_config for path-loaded gdfs. The ids whose
    # geometries `shapely.make_valid` repaired under the "repair" policy,
    # which stay with their shapes changed, and the ids of the invalid
    # geometries the "skip" policy left out. The backends record them
    # apart in the manifest, under `repaired_geometry_regions` and
    # `skipped_invalid_geometry_regions`, since a region left out is not a
    # region repaired.
    repaired_ids: list[dict[str, Any]] = field(default_factory=list)
    skipped_invalid_ids: list[dict[str, Any]] = field(default_factory=list)
    # Values listed in `regions.keep` and `regions.drop` that match no row
    # of the file as read, by filter column. The local backend applies
    # `on_unknown_id` to them and records them in the manifest.
    unknown_keep_ids: dict[str, list[str]] = field(default_factory=dict)
    unknown_drop_ids: dict[str, list[str]] = field(default_factory=dict)
    # Resolved on-disk-or-remote URI of the source. For local paths this is
    # the absolute path; for `gs://` paths it stays a URI.
    source_uri: str | None = None
    # The SHA256 of the bytes read from a `gs://` source, for the manifest,
    # which hashes a local file from its path instead.
    source_sha256: str | None = None
    # Every file behind a source read from a local path, as
    # `geometry_file_set` gives it, taken before the read.
    source_files: dict | None = None

    @classmethod
    def from_config(cls, cfg: RegionsConfig) -> "RegionSet":
        if cfg.table is not None:
            return cls(
                id_fields=list(cfg.id_fields),
                on_invalid_geometry=cfg.on_invalid_geometry,
                table=cfg.table,
                gdf=None,
            )
        source_uri = cfg.path  # type: ignore[assignment]
        gdf, source_sha256, source_files = _read_regions(source_uri)
        _check_id_fields(gdf, cfg.id_fields)
        gdf, unknown_keep, unknown_drop = _apply_filters(gdf, cfg.keep, cfg.drop)
        # Shapefiles without a .prj file lack a CRS; the canonical IR
        # shapefile is one such case. Set EPSG:4326 explicitly so
        # downstream geodesic / spatial ops have a definite frame.
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        gdf, repaired, skipped = _handle_invalid_geometries(
            gdf, cfg.on_invalid_geometry, list(cfg.id_fields)
        )
        gdf = gdf.reset_index(drop=True)
        return cls(
            id_fields=list(cfg.id_fields),
            on_invalid_geometry=cfg.on_invalid_geometry,
            table=None,
            gdf=gdf,
            repaired_ids=repaired,
            skipped_invalid_ids=skipped,
            unknown_keep_ids=unknown_keep,
            unknown_drop_ids=unknown_drop,
            source_uri=str(source_uri),
            source_sha256=source_sha256,
            source_files=source_files,
        )

    @property
    def is_local(self) -> bool:
        return self.gdf is not None

    def __len__(self) -> int:
        if self.gdf is None:
            raise ValueError(
                "RegionSet was constructed from a BigQuery table; geometries "
                "are not loaded into pandas. Use the BigQuery backend."
            )
        return len(self.gdf)

    def iter_regions(self) -> Iterator[tuple[dict[str, Any], Any]]:
        """Yield (id_dict, geometry) for each region. Local mode only."""
        if self.gdf is None:
            raise ValueError(
                "RegionSet was constructed from a BigQuery table; "
                "iter_regions() requires a loaded GeoDataFrame."
            )
        for row in self.gdf.itertuples(index=False):
            ids = {f: getattr(row, f) for f in self.id_fields}
            yield ids, row.geometry


def _read_regions(
    source: str | Path,
) -> tuple[gpd.GeoDataFrame, str | None, dict | None]:
    """Regions from a local path or a `gs://` URI, with the SHA256 of the
    bytes read from a `gs://` one, None for a local path, and every file
    behind a local path as `geometry_file_set` gives it, None for a
    `gs://` one. The files are recorded before the read and looked at
    again after it.

    A ``.parquet`` or ``.geoparquet`` file is read with `gpd.read_parquet`
    and anything else with `gpd.read_file`. Any other remote file, and a
    remote shapefile with its companions, is copied to a temporary
    directory and read there, and the hash is of the copy of the main
    file. Raises `FileNotFoundError` if a local path does not exist.
    """
    # A remote shapefile is staged locally because GDAL's `/vsigs/` needs
    # explicit credentials, which pyogrio's default config does not pick
    # up from ADC.
    source_str = str(source)
    if source_str.startswith("gs://"):
        return (*_read_remote_regions(source_str), None)
    path = Path(source_str)
    if not path.exists():
        raise FileNotFoundError(f"regions.path not found: {path}")
    suffix = path.suffix.lower()
    files = geometry_file_set(path)
    if suffix in (".parquet", ".geoparquet"):
        gdf = gpd.read_parquet(path)
    else:
        gdf = gpd.read_file(path)
    check_file_set_unchanged(path, files)
    return gdf, None, files


def _read_remote_regions(uri: str) -> tuple[gpd.GeoDataFrame, str]:
    """The regions at a `gs://` URI and the SHA256 of the bytes read."""
    import tempfile

    try:
        import gcsfs
    except ImportError as error:
        raise ImportError(
            f"regions.path {uri} is read with gcsfs, which the [bigquery] "
            f"extra installs"
        ) from error

    fs = gcsfs.GCSFileSystem()
    suffix = uri.lower().rsplit(".", 1)[-1] if "." in uri else ""
    if suffix in ("parquet", "geoparquet"):
        data = fs.cat(uri)
        return gpd.read_parquet(io.BytesIO(data)), hashlib.sha256(data).hexdigest()
    tmp = Path(tempfile.mkdtemp(prefix="cilreg-regions-"))
    if suffix != "shp":
        local = tmp / Path(uri).name
        fs.get(uri, str(local))
        return gpd.read_file(local), _sha256(local)
    # Shapefiles: download .shp + .dbf + .shx + .prj (if present).
    base = uri[:-4]  # strip ".shp"
    tmp = Path(tempfile.mkdtemp(prefix="cilreg-regions-"))
    for ext in (".shp", ".dbf", ".shx", ".prj"):
        remote = base + ext
        try:
            fs.get(remote, str(tmp / Path(remote).name))
        except FileNotFoundError:
            if ext in (".shp", ".dbf", ".shx"):
                raise
            # .prj is optional; absence means downstream sets EPSG:4326.
    local_shp = tmp / Path(uri).name
    logger.info("regions: staged %s to %s for local read", uri, tmp)
    return gpd.read_file(local_shp), _sha256(local_shp)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_id_fields(gdf: gpd.GeoDataFrame, id_fields: list[str]) -> None:
    missing = [f for f in id_fields if f not in gdf.columns]
    if missing:
        raise ValueError(f"regions.id_fields missing from source: {missing}")


def _apply_filters(
    gdf: gpd.GeoDataFrame,
    keep: dict[str, list[Any]] | None,
    drop: dict[str, list[Any]] | None,
) -> tuple[gpd.GeoDataFrame, dict[str, list[str]], dict[str, list[str]]]:
    """Apply keep, then drop. Returns ``(gdf, unknown_keep, unknown_drop)``,
    the filtered frame and, per filter column, the listed values that
    match no row of ``gdf`` as passed in. Columns with no such value are
    left out. Raises if a filter names a column ``gdf`` does not have."""
    full = gdf
    unknown_keep: dict[str, list[str]] = {}
    unknown_drop: dict[str, list[str]] = {}
    if keep:
        for col, allowed in keep.items():
            if col not in gdf.columns:
                raise ValueError(f"regions.keep references unknown column '{col}'")
            if absent := _absent_values(full[col], allowed):
                unknown_keep[col] = absent
            gdf = gdf.loc[gdf[col].isin(allowed)]
    if drop:
        for col, excluded in drop.items():
            if col not in gdf.columns:
                raise ValueError(f"regions.drop references unknown column '{col}'")
            if absent := _absent_values(full[col], excluded):
                unknown_drop[col] = absent
            gdf = gdf.loc[~gdf[col].isin(excluded)]
    return gdf, unknown_keep, unknown_drop


def _absent_values(column, listed: list[Any]) -> list[str]:
    present = set(column[column.isin(listed)].tolist())
    # A null in the list is left out: it matches null rows under isin but
    # never compares equal to them here.
    return sorted(
        {str(v) for v in listed if v is not None and v == v and v not in present}
    )


def _geometry_record(regions: "RegionSet") -> dict[str, Any]:
    """The manifest entries of the invalid region geometries, the repaired
    and the skipped apart, each only if there are any."""
    out: dict[str, Any] = {}
    if regions.repaired_ids:
        out["repaired_geometry_count"] = len(regions.repaired_ids)
        out["repaired_geometry_regions"] = list(regions.repaired_ids)
    if regions.skipped_invalid_ids:
        out["skipped_invalid_geometry_count"] = len(regions.skipped_invalid_ids)
        out["skipped_invalid_geometry_regions"] = list(regions.skipped_invalid_ids)
    return out


def _handle_invalid_geometries(
    gdf: gpd.GeoDataFrame,
    policy: InvalidGeomPolicy,
    id_fields: list[str],
) -> tuple[gpd.GeoDataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply the invalid-geometry policy. Returns ``(gdf, repaired,
    skipped)``, the ids of the invalid geometries that were repaired and
    kept, and of those left out. One of the two is always empty. Raises
    under "error" if any geometry is invalid."""
    invalid_mask = ~gdf.geometry.is_valid
    n_invalid = int(invalid_mask.sum())
    if n_invalid == 0:
        return gdf, [], []

    bad_ids = gdf.loc[invalid_mask, id_fields].to_dict(orient="records")
    if policy == "repair":
        logger.info(
            "regions: repairing %d invalid geometries; ids=%s", n_invalid, bad_ids
        )
        repaired = gdf.geometry.copy()
        repaired.loc[invalid_mask] = gdf.loc[invalid_mask, "geometry"].apply(
            shapely.make_valid
        )
        out = gdf.copy()
        out = out.set_geometry(repaired)
        return out, bad_ids, []
    if policy == "skip":
        logger.info(
            "regions: skipping %d invalid geometries; ids=%s", n_invalid, bad_ids
        )
        return gdf.loc[~invalid_mask].copy(), [], bad_ids
    raise ValueError(
        f"regions: {n_invalid} invalid geometries with on_invalid_geometry='error'; "
        f"ids={bad_ids}"
    )
