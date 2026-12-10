"""Writes a weights result as Parquet, CSV or both, with its JSON
manifest beside it.

The output directory is a local path or a `gs://` URI, which needs
`gcsfs` from the `[bigquery]` extra. The manifest records each frame
file's SHA256, which a `gs://` write takes from the local file it
uploads.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from cil_regionalization.backends.base import WeightsResult
from cil_regionalization.config import OutputFormat
from cil_regionalization.manifest import hash_file


def write_result(
    result: WeightsResult,
    output_dir: str,
    output_format: OutputFormat,
    *,
    stem: str = "weights",
) -> dict[str, str]:
    """Write `result.frame` and `result.manifest` into `output_dir`.

    Returns a dict of written paths keyed by artifact kind
    (``"parquet" | "csv" | "manifest"``). The frame and manifest filenames
    are ``<stem>.parquet|.csv`` and ``<stem>.manifest.json``.
    """
    paths: dict[str, str] = {}
    if output_dir.startswith("gs://"):
        return _write_gcs(result, output_dir, output_format, stem, paths)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if output_format in ("parquet", "both"):
        p = out / f"{stem}.parquet"
        result.frame.to_parquet(p, index=False)
        paths["parquet"] = str(p)
        result.manifest.outputs[p.name] = hash_file(p)
    if output_format in ("csv", "both"):
        p = out / f"{stem}.csv"
        result.frame.to_csv(p, index=False)
        paths["csv"] = str(p)
        result.manifest.outputs[p.name] = hash_file(p)
    p = out / f"{stem}.manifest.json"
    result.manifest.write(p)
    paths["manifest"] = str(p)
    return paths


def _write_gcs(
    result: WeightsResult,
    output_dir: str,
    output_format: OutputFormat,
    stem: str,
    paths: dict[str, str],
) -> dict[str, str]:
    import gcsfs

    fs = gcsfs.GCSFileSystem()
    base = output_dir.rstrip("/") + "/"
    writers = {
        "parquet": lambda path: result.frame.to_parquet(path, index=False),
        "csv": lambda path: result.frame.to_csv(path, index=False),
    }
    with tempfile.TemporaryDirectory() as folder:
        # written here first, so the hash is of the bytes uploaded
        for kind, write in writers.items():
            if output_format not in (kind, "both"):
                continue
            local = Path(folder) / f"{stem}.{kind}"
            write(local)
            result.manifest.outputs[local.name] = hash_file(local)
            fs.put(str(local), base + local.name)
            paths[kind] = base + local.name
    p = base + f"{stem}.manifest.json"
    with fs.open(p, "w") as f:
        f.write(result.manifest.to_json())
    paths["manifest"] = p
    return paths
