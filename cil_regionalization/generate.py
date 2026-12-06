"""Weight generation as a function call.

`generate_weights` is what `cilreg run` does, minus the printing and the
test-mode and legacy-csv options, and a config gives the same weights
file and manifest either way. A run whose weights fail their own
sum-to-one check raises `SumToOneError` before anything is written.
"""

from __future__ import annotations

from pathlib import Path

from cil_regionalization.backends.base import WeightsResult
from cil_regionalization.config import Config, load_config
from cil_regionalization.grid import GridSpec
from cil_regionalization.io import write_result
from cil_regionalization.regions import RegionSet
from cil_regionalization.validate import SumToOneReport
from cil_regionalization.weights import from_config_list


class SumToOneError(ValueError):
    """The generated weights failed the sum-to-one check, and nothing was
    written.

    ``report`` is the full `SumToOneReport`, failures included.
    ``result`` is the computed `WeightsResult`.
    """

    def __init__(self, report: SumToOneReport, result: WeightsResult):
        super().__init__(report.summary())
        self.report = report
        self.result = result


def check_inputs_exist(cfg: Config) -> list[str]:
    """A message for each input of ``cfg`` that is not on the local disk.
    The inputs checked are regions.path and source.path unless they are
    ``gs://`` URIs, which are read and hashed when the run reads them, and
    each weight raster and unit table on the local backend."""
    problems: list[str] = []
    if (
        cfg.regions.path is not None
        and not cfg.regions.path.startswith("gs://")
        and not Path(cfg.regions.path).exists()
    ):
        problems.append(f"regions.path does not exist: {cfg.regions.path}")
    if (
        cfg.source is not None
        and not cfg.source.path.startswith("gs://")
        and not Path(cfg.source.path).exists()
    ):
        problems.append(f"source.path does not exist: {cfg.source.path}")
    if cfg.backend.kind == "local":
        for w in cfg.weights:
            if w.name == "area":
                continue
            if w.raster is not None and not Path(w.raster).exists():
                problems.append(f"weights.{w.name}.raster does not exist: {w.raster}")
            table = w.unit_table
            if table is not None and not Path(table.path).exists():
                problems.append(
                    f"weights.{w.name}.unit_table.path does not exist: {table.path}"
                )
    return problems


def compute_and_write(
    cfg: Config, regions: RegionSet
) -> tuple[WeightsResult, dict[str, str]]:
    """Run the configured backend on ``regions`` and write the result.

    Returns the result and the written paths keyed by kind. Raises
    `SumToOneError` before writing when the sum-to-one check fails.
    """
    grid = GridSpec.from_config(cfg.grid) if cfg.grid is not None else None
    weight_specs = from_config_list(cfg.weights)

    if cfg.backend.kind == "bigquery":
        from cil_regionalization.backends.bigquery import BigQueryBackend

        backend = BigQueryBackend()
    else:
        from cil_regionalization.backends.local import LocalBackend

        backend = LocalBackend()

    result = backend.compute(regions, grid, weight_specs, cfg)
    if not result.sum_report.ok:
        raise SumToOneError(result.sum_report, result)
    paths = write_result(result, cfg.output.dir, cfg.output.format)
    return result, paths


def generate_weights(config: Config | str | Path) -> WeightsResult:
    """Generate a weights file and its manifest from a config.

    ``config`` is a `Config` or the path to a TOML file. The weights file,
    in the configured ``output.format``, and the manifest are written to
    ``config.output.dir``, as `cilreg run` does, and the result is
    returned. Geometries are read from the paths in the config, so
    polygons held in memory have to be written to a GeoParquet file
    first, which lets the manifest record its hash.

    Raises `FileNotFoundError` naming any input that is missing, and
    `SumToOneError` when the weights fail their sum-to-one check, in
    which case nothing is written.
    """
    cfg = config if isinstance(config, Config) else load_config(config)
    problems = check_inputs_exist(cfg)
    if problems:
        raise FileNotFoundError("; ".join(problems))
    regions = RegionSet.from_config(cfg.regions)
    result, _ = compute_and_write(cfg, regions)
    return result
