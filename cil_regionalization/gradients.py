"""Reads delta-method gradient leaves, aggregates the gradients to
targets, and gives each target's mean and standard deviation.

Some projection trees carry parameter uncertainty as gradients, not
draws. Each region and year holds the derivatives of the impact with
respect to the regression coefficients, and the file embeds the
coefficient covariance matrix. The variance of a linear aggregate is
the quadratic form of its aggregated gradient against that matrix.
Summing independently drawn region-level values instead loses the
cross-region correlation the shared coefficients create, and
understates the aggregate spread. When the response is linear in the
coefficients, the mean is the gradient times the coefficient vector.

The functions work on arrays, one year of a leaf per call, not on the
long frames the rest of the package uses.
"""

# A gradient leaf, coefficients by years by regions, is too large for
# the long frames, and the files are chunked one year per chunk.
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cil_regionalization.apply import WeightsArtifact


@dataclass(frozen=True)
class GradientLeaf:
    """One year of a gradient file, with the region ids, the gradient
    matrix (coefficient by region), the coefficient covariance matrix,
    and the file's own stored variance per region, or None when the file
    has none."""

    regions: list[str]
    gradient: np.ndarray
    vcv: np.ndarray
    stored_variance: np.ndarray | None


def _by_name(variable, order: list[str], row: int | None, time: str) -> np.ndarray:
    """A NetCDF variable as float64 with its dimensions in ``order``,
    at the one index ``row`` of ``time`` where ``order`` leaves time
    out. A value the file marks as missing is NaN."""
    dims = list(variable.dimensions)
    index = tuple(row if d == time and time not in order else slice(None) for d in dims)
    values = np.ma.filled(np.ma.asarray(variable[index], dtype="float64"), np.nan)
    left = [d for d in dims if d in order]
    return np.transpose(values, [left.index(d) for d in order])


class GradientFile:
    """A delta-method leaf held open, so that a run over many of its
    years opens it and reads its regions and covariance once.

    ``years`` and ``regions`` are as the file holds them, and
    ``region_dim`` is the dimension the gradient has beside
    ``coefficient_dim`` and ``time``. ``covariance`` is the matrix in
    the type the file stores it in, and ``vcv`` the same as float64.
    Raises if the gradient is not over those three dimensions, or if
    the covariance is not square or not of the gradient's coefficients.
    Use it in a ``with`` statement, or close it."""

    def __init__(
        self,
        path,
        *,
        variable: str,
        vcv_variable: str,
        value_variable: str,
        coefficient_dim: str,
        time: str,
        region_labels: str,
    ):
        # netCDF4 rather than xarray, since the covariance matrix is stored
        # with the coefficient dimension repeated, which xarray does not
        # accept. The files are chunked one year per chunk, so a single-year
        # read moves one chunk, not the whole file.
        try:
            import netCDF4
        except ImportError as e:
            raise ImportError(
                "reading gradient leaves requires the [netcdf] extra; "
                "pip install 'cil_regionalization[netcdf]'"
            ) from e

        self.path = path
        self.dataset = netCDF4.Dataset(path)
        try:
            ds = self.dataset
            self._time, self._coefficient = time, coefficient_dim
            self.years = [int(y) for y in np.ma.getdata(ds.variables[time][:])]
            self.regions = [str(r) for r in ds.variables[region_labels][:]]
            self._gradient = ds.variables[variable]
            dims = self._gradient.dimensions
            others = [d for d in dims if d not in (coefficient_dim, time)]
            if len(dims) != 3 or len(others) != 1:
                raise ValueError(
                    f"gradient variable {variable!r} is over {dims}. A gradient "
                    f"is over {coefficient_dim!r}, {time!r} and the regions."
                )
            (self.region_dim,) = others
            self._stored = ds.variables.get(value_variable)
            self.covariance = np.asarray(ds.variables[vcv_variable][:])
            shape = self.covariance.shape
            if len(shape) != 2 or shape[0] != shape[1]:
                raise ValueError(
                    f"covariance matrix has shape {shape}, which is not square"
                )
            n = len(ds.dimensions[coefficient_dim])
            if n != shape[0]:
                raise ValueError(
                    f"gradient has {n} coefficients but the "
                    f"covariance matrix is {shape[0]} by {shape[1]}"
                )
            self.vcv = self.covariance.astype("float64")
        except BaseException:
            self.dataset.close()
            raise

    def __enter__(self) -> "GradientFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.dataset.close()

    def leaf(self, year: int) -> GradientLeaf:
        """The year ``year`` of the file as a `GradientLeaf`, its
        gradient coefficient by region. Raises if the file has no such
        year."""
        if year not in self.years:
            raise ValueError(f"gradient leaf {self.path} has no year {year}")
        row = self.years.index(year)
        return GradientLeaf(
            regions=self.regions,
            gradient=_by_name(
                self._gradient, [self._coefficient, self.region_dim], row, self._time
            ),
            vcv=self.vcv,
            stored_variance=(
                None
                if self._stored is None
                else _by_name(self._stored, [self.region_dim], row, self._time)
            ),
        )


def read_gradient_leaf(
    path,
    *,
    year: int,
    variable: str = "rebased_bcde",
    vcv_variable: str = "vcv",
    value_variable: str = "rebased",
) -> GradientLeaf:
    """One year of a delta-method leaf as a `GradientLeaf`.

    ``variable`` holds the gradients, over the dimensions "coefficient"
    and "year" and that of the regions, in any order. ``vcv_variable``
    holds the covariance matrix, and ``value_variable`` the stored
    variance, read when present. A value the file marks as missing is
    NaN. Raises if the file has no ``year``, if the gradient is not over
    those three dimensions, or if the covariance matrix is not square or
    does not match the gradient's coefficients.
    """
    with GradientFile(
        path,
        variable=variable,
        vcv_variable=vcv_variable,
        value_variable=value_variable,
        coefficient_dim="coefficient",
        time="year",
        region_labels="regions",
    ) as held:
        return held.leaf(year)


def aggregate_gradient(
    weights: WeightsArtifact,
    regions: list[str],
    gradient: np.ndarray,
    *,
    weight: str,
    scale: np.ndarray | None = None,
    normalize: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """The target key frame and the gradient aggregated to the weight
    file's targets, target by coefficient.

    ``gradient`` is coefficient by region, in the order of ``regions``,
    and the shares are the column ``<weight>wt``, which has no default.
    A region is a value of the artifact's one source key column. Weight
    rows for other
    regions are ignored, as with ``restrict_to_sources``. For a total,
    an extensive value, leave ``scale`` and ``normalize`` alone, and
    each region's gradient is split by the weight shares and summed. For
    a rate, pass the per-region sizes (population) as ``scale`` and set
    ``normalize=True``, and each target becomes the size-weighted mean
    of its regions' gradients. The aggregation is linear, so aggregating
    a difference of gradients, such as one against histclim, equals
    differencing the aggregated ones. A weight row whose share is NaN or
    zero takes nothing to its target, and a target none of whose rows has
    a weight is not returned, as `apply_weights` leaves it out. A row of
    zeros there would read as a gradient known to be zero.

    Raises if the share column is missing, if the artifact's source key
    is not one column, if a region has no weight rows, if ``scale`` is not
    one value per region, or if a target has zero total weight under
    ``normalize``.
    """
    frame = weights.frame
    key_cols = list(weights.schema.id_fields)
    share_col = f"{weight}wt"
    if share_col not in frame.columns:
        raise ValueError(
            f"weight file has no {share_col!r} column "
            f"(columns: {sorted(frame.columns)})"
        )
    source_keys = list(weights.schema.source_units.key_columns)
    if len(source_keys) != 1:
        raise ValueError(
            f"a gradient region is one value of the source key, and this "
            f"weight file's source key is {source_keys}"
        )
    (region_col,) = source_keys
    index = {r: i for i, r in enumerate(regions)}
    rows = frame[frame[region_col].isin(index)]
    covered = set(rows[region_col])
    absent = [r for r in regions if r not in covered]
    if absent:
        raise ValueError(
            f"{len(absent)} regions carry gradients but no weight rows "
            f"(first: {absent[:3]}); the gradient slice and the weight "
            f"slice cover different region sets"
        )

    # a row with no weight, NaN or zero, carries no mass, as in
    # `apply_weights`, so a target with no other row is not a target here
    rows = rows[rows[share_col].notna() & (rows[share_col] != 0)]
    targets = rows[key_cols].drop_duplicates().reset_index(drop=True)
    tindex = {tuple(t): i for i, t in enumerate(targets.itertuples(index=False))}
    n_t, n_c = len(targets), gradient.shape[0]
    out = np.zeros((n_t, n_c))
    norm = np.zeros(n_t)
    scale_vec = (
        np.ones(len(regions)) if scale is None else np.asarray(scale, dtype="float64")
    )
    if scale_vec.shape != (len(regions),):
        raise ValueError(
            f"scale has shape {scale_vec.shape}; expected ({len(regions)},)"
        )
    for row in rows.itertuples(index=False):
        r = index[getattr(row, region_col)]
        t = tindex[tuple(getattr(row, c) for c in key_cols)]
        w = getattr(row, share_col) * scale_vec[r]
        out[t] += w * gradient[:, r]
        norm[t] += w
    if normalize:
        if (norm == 0).any():
            raise ValueError("a target has zero total weight; cannot normalize")
        out = out / norm[:, None]
    return targets, out


def window_gradient(
    gradients: np.ndarray,
    years,
    window: tuple[float, float],
) -> np.ndarray:
    """The mean of stacked yearly gradients over the years of
    ``window``, both ends included, as in `window_means`.

    ``gradients`` has year on its first axis, in the order of
    ``years``, and its other axes pass through. Stacked leaves (year,
    coefficient, region) and stacked aggregates (year, target,
    coefficient) both work, and windowing before or after
    `aggregate_gradient` gives the same answer. NaN entries drop out of
    the mean as NaN rows do in `window_means`. Raises if the window
    selects no year or starts after it ends, if ``years`` has
    duplicates, or if its length does not match the first axis.
    """
    gradients = np.asarray(gradients, dtype="float64")
    years = np.asarray(years)
    if years.ndim != 1 or gradients.ndim < 1 or gradients.shape[0] != len(years):
        raise ValueError(
            f"gradients have leading axis {gradients.shape[:1]} but "
            f"{years.size} years were given"
        )
    if len(np.unique(years)) != len(years):
        raise ValueError("years has duplicates; they would distort the window mean")
    lo, hi = window
    if lo > hi:
        raise ValueError(f"window start {lo} is after window end {hi}")
    inside = (years >= lo) & (years <= hi)
    if not inside.any():
        raise ValueError(
            f"window ({lo}, {hi}) selects no years "
            f"(years span {years.min()} to {years.max()})"
        )
    with warnings.catch_warnings():
        # all-NaN slices come back NaN, which is the answer we want
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(gradients[inside], axis=0)


def _quadratic_form(gradient: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """g V g' of each row of ``gradient``, rows by coefficient, as the
    arithmetic gives it. A rounding can leave one below zero."""
    return np.sum((gradient @ covariance) * gradient, axis=1)


# A quadratic form of a covariance is never below zero. A file holds
# the covariance as float32, each entry within 2**-24 of the entry it
# rounds, so the form of a true covariance comes out no further below
# zero than that share of |g| |V| |g|. The tolerance is over ten times
# that share, and a form further below is no rounding.
NEGATIVE_VARIANCE_TOLERANCE = 1e-6


class NegativeVariance(ValueError):
    """A gradient whose quadratic form is below zero by more than a
    rounding, at the row ``row`` of the gradients given."""

    def __init__(self, row: int, variance: float, bound: float):
        self.row, self.variance, self.bound = row, variance, bound
        super().__init__(
            f"g V g' is {variance:.6g}, which is below zero by more than the "
            f"threshold of {NEGATIVE_VARIANCE_TOLERANCE * bound:.6g}, that is "
            f"{NEGATIVE_VARIANCE_TOLERANCE:.0e} of |g| |V| |g| = {bound:.6g}"
        )


class VarianceGivenAsZero(UserWarning):
    """`delta_method` gave a variance a rounding below zero as zero.

    Suppress with
    ``warnings.filterwarnings("ignore", category=VarianceGivenAsZero)``.
    """


def variances_at_targets(
    gradient: np.ndarray, covariance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The variance g V g' of each row of ``gradient``, rows by
    coefficient, and which rows came out below zero by a rounding and
    are given as zero. A row with a missing value has a variance of NaN
    and is not one of them. Raises `NegativeVariance` for a form further
    below zero, which no covariance gives."""
    variance = _quadratic_form(gradient, covariance)
    bound = _quadratic_form(np.abs(gradient), np.abs(covariance))
    below = variance < 0
    far = below & (variance < -NEGATIVE_VARIANCE_TOLERANCE * bound)
    if far.any():
        row = int(np.argmax(far))
        raise NegativeVariance(row, float(variance[row]), float(bound[row]))
    return np.where(below, 0.0, variance), below


def delta_method(
    aggregated: np.ndarray,
    vcv: np.ndarray,
    coefficients: np.ndarray | None = None,
) -> pd.DataFrame:
    """A frame of the mean and standard deviation per target from
    aggregated gradients, target by coefficient.

    The variance is the quadratic form G V G' of each target. The mean
    is G times ``coefficients``, exact when the response is linear in
    the coefficients. Without ``coefficients`` the frame has only 'sd'.
    A variance a rounding below zero gives a standard deviation of
    zero, and a `VarianceGivenAsZero` warning says how many did. A
    target whose gradient has a missing value has a standard deviation
    of NaN. Raises if the shapes of the inputs do not match, or if a
    variance is further below zero than a rounding.
    """
    if aggregated.shape[1] != vcv.shape[0]:
        raise ValueError(
            f"aggregated gradient has {aggregated.shape[1]} coefficients "
            f"but the covariance matrix is {vcv.shape[0]} by {vcv.shape[1]}"
        )
    variance, raised = variances_at_targets(aggregated, vcv)
    if raised.any():
        warnings.warn(
            f"{int(raised.sum())} of {len(variance)} variances came out below "
            f"zero by a rounding and are given as zero, each within "
            f"{NEGATIVE_VARIANCE_TOLERANCE:.0e} of its |g| |V| |g|. "
            f"gradients.variances_at_targets gives which.",
            VarianceGivenAsZero,
            stacklevel=2,
        )
    out = pd.DataFrame({"sd": np.sqrt(variance)})
    if coefficients is not None:
        coefficients = np.asarray(coefficients, dtype="float64")
        if coefficients.shape != (aggregated.shape[1],):
            raise ValueError(
                f"coefficient vector has shape {coefficients.shape}; "
                f"expected ({aggregated.shape[1]},)"
            )
        out.insert(0, "mean", aggregated @ coefficients)
    return out
