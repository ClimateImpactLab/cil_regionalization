"""The refusal of statistics as the input of a computation.

Statistics are the last step. A difference, an aggregation or a window
mean of statistics gives something like a ratio of quantiles or a mean
of medians. It looks plausible and is a statistic of nothing, so what
goes into one has to be draws.
"""

from __future__ import annotations

import re

import pandas as pd

# The columns that mark rows as statistics. The statistics this package
# writes carry the first two. The third is the dimension xarray gives
# its quantiles, a column once a NetCDF file is read as rows, and a file
# of one quantile keeps it as a coordinate. The pattern matches a column
# named for a quantile or a mean, short like q05 or long like the
# historical extraction tool's monetized_deaths_vsl_epa_scaled_q05.
STATISTIC_COLUMN = "statistic"
PLAIN_MEDIAN_COLUMN = "plain_median"
QUANTILE_COLUMN = "quantile"
QUANTILE_NAME_RE = re.compile(r"(^|_)(q\d{1,3}|mean)$")


def refuse_statistics(data: pd.DataFrame, source: str | None = None) -> None:
    """Raise if ``data`` holds statistics, which it does when it has a
    ``statistic``, ``plain_median`` or ``quantile`` column or columns
    named like a quantile or a mean, and name ``source`` as the file it
    came from.
    The sign is the columns and not a manifest, since a manifest can be
    left behind and the leaf files of draws the pipeline writes have a
    manifest too."""
    found = [
        f"a {column!r} column"
        for column in (STATISTIC_COLUMN, PLAIN_MEDIAN_COLUMN, QUANTILE_COLUMN)
        if column in data.columns
    ]
    named = [c for c in data.columns if QUANTILE_NAME_RE.search(str(c))]
    if named:
        found.append(f"columns named like quantiles or means, {named}")
    if not found:
        return
    # what to do comes before why, since a run that gathers the errors of
    # many leaves keeps only the start of each
    where, instead = (
        (
            str(source),
            "Read the draws the statistics were taken from in place of this file",
        )
        if source is not None
        else (
            "The data",
            "Pass the draws the statistics were taken from in place of these rows",
        )
    )
    raise ValueError(
        f"{where} holds statistics. It has {' and '.join(found)}. {instead}, "
        f"since a difference, an aggregation or a window mean has to be formed "
        f"before the statistics are taken. A ratio of quantiles or a mean of "
        f"medians is not a statistic of anything."
    )
