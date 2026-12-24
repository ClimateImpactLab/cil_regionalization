# Reference

Written by `docs/make_reference.py` from the package itself. Do not
edit it by hand. The names below are what `import cil_regionalization
as cilreg` gives. Anything else in the package is internal and may
change. What each step does to a quantity, and why the steps run in
their order, is in the [guide](guide/index.md).

- [Published weights](#published-weights)
- [Statistics over the members](#statistics-over-the-members)
- [Warming levels](#warming-levels)
- [Monte Carlo and delta-method trees](#monte-carlo-and-delta-method-trees)
- [Generating weights](#generating-weights)
- [The weights config](#the-weights-config)
- [The pipeline config](#the-pipeline-config)
- [The combine config](#the-combine-config)
- [The regroup config](#the-regroup-config)
- [The delta config](#the-delta-config)
- [The delta total config](#the-delta-total-config)

## Published weights

### `fetch_weights`

```python
fetch_weights(
    name: str,
    *,
    record: str | None = None,
    base_url: str | None = None,
    parquet: str | None = None,
    manifest: str | None = None,
    registry_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    refresh: bool = False,
) -> WeightsArtifact
```

The published weight artifact ``name`` as a `WeightsArtifact`
ready for `apply_weights`, verified and cached.

``name`` is a registry name. With ``record`` given, a Zenodo record
id or DOI, the registry is not read, ``name`` only labels the cache
entry, and ``parquet`` and ``manifest`` name the record's files.
``refresh`` downloads again even when a verified cached copy exists.
The cache is ``cil_regionalization`` under ``$XDG_CACHE_HOME`` or
``~/.cache``, unless ``cache_dir`` or ``CIL_REGIONALIZATION_CACHE``
names another. Raises if ``name`` is in no registry, if a cached
copy fails its check, or if a download fails either checksum.

### `list_cached`

```python
list_cached(cache_dir: str | Path | None = None) -> list[dict[str, Any]]
```

The cached weight artifacts, each a dict of 'name', 'record',
'path' and 'size_bytes'. Cached model weights are not listed.

### `clear_cache`

```python
clear_cache(
    cache_dir: str | Path | None = None,
    *,
    name: str | None = None,
) -> int
```

Removes the cached weight artifacts, or only those called ``name``,
and returns how many it removed. Cached model weights stay.

### `WeightsArtifact`

```python
class WeightsArtifact:
    frame: pd.DataFrame
    schema: OutputSchema
    regions_version: str | None
    source_version: str | None
    partial_coverage: dict | None = None
```

A weights frame plus the metadata needed to apply it safely.

``partial_coverage`` is the record of partially covered source units
that every generated polygon artifact carries, a count of zero
included. It holds the threshold, the count, the units below the
threshold and whether the targets were a subset. `apply_weights`
refuses an artifact whose count is not zero unless
``allow_partial_coverage`` is set. It is None for an artifact built
by hand, a grid artifact and one loaded from a manifest without the
record, and such an artifact is not refused.

#### `WeightsArtifact.normalization`

```python
WeightsArtifact.normalization: str
```

#### `WeightsArtifact.from_result`

```python
@classmethod
WeightsArtifact.from_result(result: WeightsResult) -> WeightsArtifact
```

#### `WeightsArtifact.load`

```python
@classmethod
WeightsArtifact.load(
    output_dir: str | Path,
    stem: str = 'weights',
) -> WeightsArtifact
```

The artifact written as ``{stem}.parquet`` and
``{stem}.manifest.json`` in ``output_dir``, a local directory or a
``gs://`` prefix. The schema is rebuilt from the column roles the
manifest records. Raises if the manifest does not record them, as
a manifest from an older version of the package does not. Raises
too, before the table is parsed, unless the table hashes to the
sha256 the manifest records under its own name, ``{stem}.parquet``.
A build writes the table and then the manifest, each in place, so
one that stops between the two leaves a table beside a manifest
that describes another. Each file is read once and held whole
while it is parsed.

#### `WeightsArtifact.from_table`

```python
@classmethod
WeightsArtifact.from_table(
    table: pd.DataFrame | str | os.PathLike,
    *,
    id_fields: Sequence[str],
    weights: Mapping[str, str],
    source: str,
    normalization: str,
    source_keys: Sequence[str] | None = None,
    regions_version: str | None = None,
    check: bool = True,
    tolerance: float = 1e-06,
) -> WeightsArtifact
```

An artifact built from a weight table made elsewhere, with
what a manifest would record passed as arguments.

``table`` is a frame, or the path of a CSV or parquet file, with
one row per (region, source unit) and one normalized column per
weight. ``weights`` maps each weight name to its column, for
example ``{"pop": "popwt"}``, and the columns are renamed to the
``{name}wt`` form `apply_weights` reads. ``source`` becomes the
artifact's ``source_version``, which `apply_weights` compares
with the data's ``data_version`` as an exact string.

When ``source`` names a grid in the form `GridSpec.source_version`
writes, such as ``grid-0.25deg-center-[-180,180)``, the source
units are grid cells. Without ``cell_ix`` and ``cell_iy`` they are
found from a longitude and a latitude column, spelled
``cell_lon``/``cell_lat``, ``lon``/``lat``,
``longitude``/``latitude`` or ``pix_cent_x``/``pix_cent_y``.
Longitudes are wrapped into the grid's convention first, so the
180.125 centroid CIL files carry becomes -179.875, and every
point must sit on a cell centroid. A table's own ``cell_ix`` and
``cell_iy`` are used as they are after a bounds check, and must
map back to its longitude or latitude column when it has one.
With neither column, nothing checks that the indices were built
on the grid ``source`` names.

Any other ``source`` is a polygon source version, and
``source_keys`` names the id columns of its units. With
``check``, the table must have no duplicated (region, source
unit) rows and every weight must sum to 1 within each
normalization group. Both failures raise naming the offending
groups.

### `apply_weights`

```python
apply_weights(
    artifact: WeightsArtifact,
    data: pd.DataFrame,
    *,
    kind: VariableKind,
    weight: str,
    data_version: str | None,
    value_col: str = 'value',
    denominator_col: str | None = None,
    policies: SourceUnitPolicies | None = None,
    restrict_to_sources: Iterable[tuple] | None = None,
    group_col: str | None = None,
    mass_balance_tolerance: float = 1e-06,
    allow_partial_coverage: bool = False,
) -> AppliedResult
```

Aggregate source-level ``data`` to the artifact's target units.

``data`` must carry the artifact's source key columns (exact names),
``value_col``, and for ratio kind ``denominator_col``. Every other
column is a passthrough dimension. Aggregation happens independently
per combination of dimension values, and the output keeps those
columns. Columns that are labels of the source unit rather than
dimensions (a country tag, a display name) behave as dimensions too,
so drop them beforehand if they should not appear in the output. Rows
duplicated on (source keys + dimensions) would double count and raise.

``data_version`` states the geometry version the data was built
against, and one that is not the source version of the weights is
refused before anything is computed. So is a ``kind`` that does not
match the normalization of the weights.
``group_col`` optionally names a data column to run the mass balance
per group (typically the country) as well as globally.
``restrict_to_sources`` limits the weight frame to an explicit source
universe for subset runs. The coverage checks stay fully strict within
that universe.

Every row of the output carries ``weight_share``, the share of its
target's weight basis behind the value, exactly 1 when every unit of
the target that carries basis contributed. The basis is the
artifact's raw column of the weight, its population or crop area, so
a unit with no crop area takes nothing from a target's share, and a
target with no basis at all, fed by the area fallback alone, is
measured by its weights. ``AppliedResult.targets`` lists the targets
the weights have that are not in the output, with the reason, and
the partial ones. "no weight" is a target none of whose pieces has a
weight, and "no data" one whose weighted source units are none of
them in the data. A sum over no value is NaN, not zero. A ratio's
numerator and denominator are summed over the same sources, those
with both, so a source missing either side is left out of both and
shows in ``weight_share``. A row whose denominator sums to zero has
no ratio and is not in the output, and a target with no other row
is left out for that reason. A row left out for a zero denominator
in a target that keeps other rows is not recorded, and
``weight_share`` does not show it, since its sources all
contributed. Data that holds statistics is refused, since only draws
can be aggregated.

### `SourceUnitPolicies`

```python
class SourceUnitPolicies
```

What to do with source units that cannot take part in applying the
weights, the ``[policies]`` of a pipeline config and the ``policies``
of `apply_weights`.

Each key is "error" or "skip". "error" raises naming the units.
"skip" leaves them out with a warning, and the result lists them in
its ``coverage``. ``on_unmatched`` is for units in the data that are
not in the weight file, whose values cannot reach any target.
``on_zero_weight`` is for units in the weight file whose weights are
all zero or NaN. ``on_absent_from_data`` is for units in the weight
file that the data does not have, whose targets lose what the
weights gave them.

A pydantic model. Its keys are listed under `[policies]` of [The pipeline config](#the-pipeline-config), and `apply_weights` takes them as arguments.

### `read_netcdf_grid`

```python
read_netcdf_grid(
    path: str | Path,
    variables: Sequence[str],
    *,
    lat: str = 'lat',
    lon: str = 'lon',
    grid: str | GridSpec | None = None,
) -> tuple[pd.DataFrame, str]
```

``(cells, grid)`` from a NetCDF on a regular lat-lon grid.

``cells`` has one row per cell and slice, with ``cell_ix`` and
``cell_iy`` on the grid, one column per variable, and any other
dimension, such as time, as a column. ``grid`` is the identity
string, for example ``grid-0.25deg-center-[-180,180)``, to pass to
`apply_weights` as ``data_version``. ``lat`` and ``lon`` name the
file's 1-D coordinate variables, each the coordinate of a dimension
of the same name, and every variable must have both.

The grid is ``grid`` if given, as the identity string or a generated
`GridSpec`, and otherwise `infer_grid_version` derives it from the
coordinates. With ``grid``, longitudes are wrapped into its
convention, so a [0,360) file can be put on a [-180,180) grid. The
indices come from each row's own coordinates, so the order of the
axes does not matter, and nothing is regridded or snapped.

A file whose longitudes all lie in [0,180], such as a cut of Europe,
Asia or Africa, fits both longitude conventions and needs ``grid``.
Without it the error prints the two calls that would work. Without
``grid``, a file whose latitude and longitude steps differ also
raises, since a grid identity holds one resolution.

Cells masked (NaN) in every slice are left out, as in
`DailyGrid.to_cells`, and `apply_weights` reports a weighted cell
that has no data. Raises if a variable or coordinate is missing, if
any coordinate is not a cell centre on the grid, if two coordinates
land on one cell, such as longitudes of both -180 and 180, or if a
cell is masked in some slices and not others.

### `OutputSchema`

```python
class OutputSchema:
    id_fields: tuple[str, ...]
    weight_names: tuple[str, ...]
    normalization: Normalization
    source_units: SourceUnits = GRID_CELLS
```

Resolved column layout for one run, the id fields, then the source
units, then three columns for each weight. By default the source
units are grid cells. The normalization has no default.

#### `OutputSchema.columns`

```python
OutputSchema.columns: tuple[str, ...]
```

#### `OutputSchema.dtypes`

```python
OutputSchema.dtypes: dict[str, str]
```

#### `OutputSchema.normalization_group`

```python
OutputSchema.normalization_group: tuple[str, ...]
```

Columns the weights sum to 1 within, per the declared direction.

#### `OutputSchema.empty_frame`

```python
OutputSchema.empty_frame() -> pd.DataFrame
```

#### `OutputSchema.validate_frame`

```python
OutputSchema.validate_frame(df: pd.DataFrame) -> None
```

Raise if `df` is missing columns or has wrong dtypes for declared cols.

### `SourceUnits`

```python
class SourceUnits:
    key_columns: tuple[str, ...]
    dtype_items: tuple[tuple[str, str], ...]
    meta_columns: tuple[str, ...] = ()
```

Identifier layout for the source side of a weights frame.

``key_columns`` identify one source unit, and are the keys of joins
and duplicate checks. ``meta_columns`` are carried alongside but are
not part of the identity, as the grid case carries cell centroids.
``dtype_items`` holds (column, dtype) pairs for every column.

#### `SourceUnits.columns`

```python
SourceUnits.columns: tuple[str, ...]
```

#### `SourceUnits.dtypes`

```python
SourceUnits.dtypes: dict[str, str]
```

#### `SourceUnits.from_string_ids`

```python
@classmethod
SourceUnits.from_string_ids(key_columns: Iterable[str]) -> SourceUnits
```

Source units identified by string id columns (e.g. ``hierid``).

### `GRID_CELLS`

```python
GRID_CELLS = SourceUnits(key_columns=('cell_ix', 'cell_iy'), dtype_items=(('cell_ix', 'int64'), ('cell_iy', 'int64'), ('cell_lon', 'float64'), ('cell_lat', 'float64')), meta_columns=('cell_lon', 'cell_lat'))
```

## Statistics over the members

### `summarize_samples`

```python
summarize_samples(
    data: pd.DataFrame,
    *,
    sample_dims: Sequence[str],
    time_col: str,
    window: tuple[float, float],
    value_col: str = 'value',
    quantiles: Sequence[float] = (),
    include_mean: bool = True,
    weight_col: str | None = None,
    include_n_members: bool = False,
    model_dims: Sequence[str] | None = None,
    quantile_method: str,
    summation: str,
) -> pd.DataFrame
```

Window mean per sample member, then statistics over the pooled sample.

``data`` has one value per (identity, sample, time) row. Identity
columns are all the columns not named as sample, time, value or
weight. Statistics are computed per identity combination, and those
columns pass through. ``window`` is an inclusive (start, end) pair on
``time_col``.

``weight_col`` names a per-member weight, constant across the
member's time rows. Weights must be finite and non-negative. A zero
weight drops the member before the mean, the counts and the
quantiles, under every method, so no quantile returns the value of
a member that weighs nothing. Weights are not renormalized within a
model, so in an unbalanced sample a model's total weight grows with
how often it appears. Leaving ``weight_col`` unset with
``model_dims`` given warns with `UnweightedModelWeightsWarning`.

Returns a long frame with the identity columns, 'statistic',
``value_col`` and 'plain_median'. Labels are 'mean' and 'qNN' in
percent ('q05', 'q95', 'q2.5'). 'plain_median' is True on the q50 of
"lower_step" where the members count equally, which is then their
plain median, as the historical extraction tool gives it, and not a
point of the step, so it can sit above the next quantile. It is
False on every other row, under every method.

``include_n_members`` adds two integer columns after 'plain_median'.
'n_members' is the samples behind a statistic, the members with a
window mean that is not NaN and, when weighted, a weight above zero,
so each batch of a model counts once. 'n_models' is the climate
models among them, the distinct values of ``model_dims``, which it
then has to name, such as ``["gcm"]``. ``data`` must not already
have columns of those names.

A 'weight_share' column, which `apply_weights` writes on every row,
is not an identity column. A window mean carries the smallest share
of its years with a value, and a statistic the smallest of its
members' and comes after the counts, as `pooled_statistics` takes
it.

``quantile_method`` is "inverted_cdf", "linear" or "lower_step",
and has no default. "inverted_cdf" is the estimator of a quantile.
It returns, weighted or not, the smallest member value whose
cumulative weight share reaches q, always a value a member has.
"linear" interpolates between two members and can return a number
no member holds. It is refused with weights. "lower_step" is for
reproducing the historical extraction tool, not for estimating a
quantile. It returns the member one below the one "inverted_cdf"
returns, so it is biased low at every quantile, except at 0.5 with
members that count equally, where it is the plain median. A
quantile at or below the first member's share is ``-inf``, and with
``weight_col`` unset every member counts the same. It reproduces the
tool except where a member is left out for a weight of zero, a
missing weight or a missing value. The tool asks whether the weights
are equal with such a member among them at weight zero, and this
function asks it of the members kept, so there q50 can be the plain
median where the tool gives the step value. Only q50 differs, and
only that way.

``summation`` is "fast" or "exact", and has no default. "fast" is
the vectorised sum, whose last bits depend on the order of the
rows. "exact" takes the means from exactly rounded sums, whatever
the order. An infinite member value raises, and so does a statistic
that comes out infinite other than the step's ``-inf``. So does a
group whose quantile is below one at a lower level, other than the
step's plain median at 0.5, naming the group and the pair.

A group in which no member has a value has NaN statistics, with
weights or without. With weights, a group whose members with a
value all have weight zero raises, naming the group, since its
statistics are undefined by the weights and not by the data.

The statistics are float64 whatever the dtype of ``value_col``. A
column of another dtype is widened before the window mean, and a
nullable one comes back with NaN where it had no value.

Raises if ``data`` already has a 'statistic' column, or a column
named for a statistic, such as 'q05', 'mean' or 'deaths_q95'.

### `window_means`

```python
window_means(
    data: pd.DataFrame,
    *,
    time_col: str,
    windows: Sequence[tuple[float, float]],
    value_col: str = 'value',
    window_col: str = 'window',
    summation: str,
) -> pd.DataFrame
```

Mean over each time window, per combination of the other columns.

It is the first half of `summarize_samples` and never mixes sample
members, so taking it leaf by leaf and pooling later gives the same
statistics. ``time_col`` is replaced by ``window_col``, labelled like
"2040-2059", or by the year alone for a one-year window.

Raises if ``data`` already has ``window_col``, since its years are
gone and other windows need the unreduced data. Rows repeated on
every column but ``value_col`` raise too, in any year, including
years no window covers, and so does an infinite value in a window.

``summation`` has no default. "exact" takes each mean from an
exactly rounded sum, and "fast" is the pandas mean. The mean is
float64 whatever the dtype of ``value_col``, and a column of another
dtype is widened before the mean is taken. A nullable column comes
back with NaN where it had no value.

A 'weight_share' column, which `apply_weights` writes on every row,
is not grouped by. Each window mean carries the smallest share of
the rows it is taken over, those with a value, after ``value_col``.

### `pooled_statistics`

```python
pooled_statistics(
    data: pd.DataFrame,
    *,
    sample_dims: Sequence[str],
    value_col: str = 'value',
    quantiles: Sequence[float] = (),
    include_mean: bool = True,
    weight_col: str | None = None,
    include_n_members: bool = False,
    model_dims: Sequence[str] | None = None,
    quantile_method: str,
    summation: str,
) -> pd.DataFrame
```

Statistics over the pooled sample, for data reduced by `window_means`.

The second half of `summarize_samples`. The window column is an
ordinary identity column here. ``weight_col``,
``include_n_members``, ``model_dims``, ``quantile_method`` and
``summation`` behave the same, and the same input is refused.
Returns identity columns, 'statistic', ``value_col``,
'plain_median', then 'n_members' and 'n_models' if asked for, then
'weight_share' if ``data`` has it.

A 'weight_share' column, which `apply_weights` writes on every row,
is not an identity column. Each statistic carries the smallest share
of the members behind it, those 'n_members' counts, since a
statistic is only as good as its weakest draw. A mean of the shares
would hide a member that rests on little of its target, and the
smallest lets a reader drop any cell below a threshold. A pipeline
run's statistics take their shares by this rule, on every route. A
statistic no member is behind has no share.

### `mixture_quantile`

```python
mixture_quantile(weights, means, variances, q)
```

Quantile of a weighted mixture of normal distributions.

The last axis of ``weights``, ``means`` and ``variances`` is the
mixture component. Any leading axes (regions, say) are solved
independently and broadcast against each other, so one weight
vector can serve every region. Weights are rescaled to sum to one
per region, and components with zero weight are ignored. A zero
variance component is a point mass at its mean.

The quantile is the smallest x whose mixture CDF reaches ``q``.
``q`` may be a scalar or an array. The result has the leading shape
followed by the shape of ``q``, and is a plain float when both are
scalar. ``q = 0`` and ``q = 1`` return the ends of the support,
which are infinite when any weighted component has positive variance
and otherwise the smallest or largest point mass.

### `read_model_weights`

```python
read_model_weights(
    path: str | Path,
    *,
    table_names: Optional[Mapping[str, str]] = None,
    sep: str = '\t',
) -> ModelWeights
```

Read a weights table. The file is read once, and the hash is of
the bytes the rows were parsed from. ``table_names`` declares the
row of each member whose name is not that of its row, member name to
table name, and is checked where a member takes its row. The
published SMME tables need it until they carry the members' names.
Nothing reads a name to decide what it means. Raises if a name is in
the table twice, or if two members are declared to one row.

### `fetch_model_weights`

```python
fetch_model_weights(
    rcp: str,
    *,
    record: str = MODEL_WEIGHTS_RECORD,
    base_url: str | None = None,
    cache_dir: str | Path | None = None,
    refresh: bool = False,
    table_names: Mapping[str, str] | None = None,
)
```

The published climate model weights of ``rcp``, as
`read_model_weights` reads them with ``table_names``, from the file
``<rcp>_SMME_weights.tsv`` of their Zenodo record. The download is
checked against the md5 the record declares and cached with it, and
a cached copy that no longer matches raises. The published tables
do not spell their rows as the trees spell the members, so until
they are rewritten every member but one needs its row declared.

### `ModelWeights`

```python
class ModelWeights:
    path: str
    sha256: str
    names: tuple[str, ...]
    weights: tuple[float, ...]
    table_names: Mapping[str, str] = field(default_factory=dict)
```

The rows of a weights table, in file order, with the SHA256 of
the bytes they were parsed from. ``names`` are as written in the
file, and ``table_names`` the rows declared for members whose names
are not those of their rows.

#### `ModelWeights.missing`

```python
ModelWeights.missing(members: Iterable[str]) -> list[str]
```

The members that have no row in the table, sorted.

#### `ModelWeights.check`

```python
ModelWeights.check(members: Iterable[str]) -> None
```

Raises if a member has no row in the table, naming the row
each one comes closest to, or if two members take one row.

#### `ModelWeights.check_whole`

```python
ModelWeights.check_whole(members: Iterable[str]) -> None
```

Raises as `check` does, and where a row whose weight is not
zero is taken by none of ``members``, naming each such row with
its weight. The members of a run take the whole weight of its
table: their weights are rescaled to sum to one, so the weight of
a row none of them takes would be spread over them in silence. A
row of weight zero that no member takes passes, since it moves no
weight. Call it once with the members a run declares, before any
leaf is read. `record` and `attach` call `check` and not this, on
the members of the leaves pooled, which can be fewer.

#### `ModelWeights.weight_of`

```python
ModelWeights.weight_of(member: str) -> float
```

The weight of one member. Raises if it has no row.

#### `ModelWeights.attach`

```python
ModelWeights.attach(members: pd.Series) -> pd.Series
```

The weight of each row's member, as float64 on the index of
``members``. Raises if a member has no row in the table, if two
members take one row, or if a row names no member.

#### `ModelWeights.record`

```python
ModelWeights.record(members: Iterable[str]) -> dict
```

The manifest entry of a run, given the member of each leaf
that was pooled. Its 'members' holds each member with its table
row, its weight and its number of leaves, and 'unmatched_rows'
the weight of every row no member took, so the two together
cover the whole table, beside the file's path and hash.
'table_names' are the rows declared, and
'table_names_unused' those declared for a member the run does
not have. Raises as `check` does.

### `regroup`

```python
regroup(
    reduced: pd.DataFrame,
    *,
    id_fields: Sequence[str],
    by: Sequence[str],
    kind: Literal['extensive', 'intensive'],
    value_col: str,
    summation: str,
    basis: pd.DataFrame | None = None,
) -> pd.DataFrame
```

``reduced`` with its targets grouped by the id fields ``by``, one
value a group and every other column, so that a country is the sum
or the mean of its states in each window and sample member.

"extensive" sums the values. A group in which a target has no value
is NaN in that window and member, since a sum over fewer targets is
not the group's total. "intensive" takes the mean weighted by each
target's basis, the frame `target_basis` gives, over the targets with
a value, and is NaN where none has one or their basis is zero. A
ratio is grouped from a run's leaves by a ``[regroup]`` config, year
by year, since its window means do not add.

'weight_share' says how much of a group's basis its value rests on.
With a basis it is the sum over the targets with a value of each
one's basis times its own share, the column ``reduced`` carries or
else 1, over the group's whole basis. It is exactly 1 where every
target has a value and rests on all of itself. An extensive group
none of whose targets has any basis is measured by their weights,
the column 'weights' of `target_basis`, as `apply_weights` measures
a target fed by the area fallback alone. The frame's attrs name such
groups under 'measured_by_weights', and a warning names them where
there are any. An intensive regroup
refuses such a group, since a target's share of the fallback basis
is in neither the raw column nor the per-destination weights, and a
run of the tree straight to the level of the groups can measure it.
An extensive regroup without a basis takes the smallest of its
targets' shares instead, a target with no value counting 0, which is
conservative, since one small target at a low share then brings down
a group nearly all of whose basis is whole.
An extensive regroup writes the column only where ``reduced``
carries one, since its NaN already says a group is short of a
target. `pooled_statistics` carries the smallest of a statistic's
members into it. A regroup is exact only where every impact region
lies in one group, as each lies in one country.

``summation`` is "fast" or "exact", as for the statistics. Raises if
``by`` is not among ``id_fields``, if ``basis`` is left out for
"intensive", if a row's target has no basis, if a group has no basis
and the regroup is intensive or ``basis`` has no weights for it, or
if ``reduced`` holds statistics.

### `target_basis`

```python
target_basis(artifact: WeightsArtifact, weight: str) -> pd.DataFrame
```

Each target's weight basis, the sum of the raw column of
``weight`` over its rows, its population or its crop area, as the id
fields and a column 'basis', and the sum of its weights in a column
'weights', which an extensive group none of whose targets has any
basis is measured by. A row with no basis or no weight counts as
none. Raises if the weights have no raw column of ``weight``.

### `combine`

```python
combine(
    frames: Sequence[pd.DataFrame],
    *,
    signs: Sequence[int],
    value_col: str,
    summation: str,
    names: Sequence[str] | None = None,
) -> pd.DataFrame
```

Each row's ``value_col`` added over ``frames``, each frame's taken
with its sign of 1 or -1, keyed on every other column but
'weight_share'. The rows come back in key order with the first
frame's columns.

A NaN in any frame makes the row NaN, never the other frames' value.
A 'weight_share' column is the share of a target's basis behind a
row, and the combined row takes the smallest, since it rests on each
frame's. A frame's NaN share is no share and is passed over.
Under "exact" the sum is exactly rounded, so the order of the frames
does not matter, and under "fast" they are added in the order given.
Raises if a row is in one frame and not another, naming the frame
from ``names``, if the frames have other columns, if a key repeats,
if a value is infinite, or if a frame holds statistics.

### `UnweightedModelWeightsWarning`

```python
class UnweightedModelWeightsWarning(UserWarning)
```

Pooling climate models without weights.

Suppress with
``warnings.filterwarnings("ignore", category=UnweightedModelWeightsWarning)``.

## Warming levels

### `read_gmst`

```python
read_gmst(
    path: str | Path,
    *,
    member_cols: Sequence[str],
    time_col: str = 'year',
    value_col: str = 'temp',
    sep: str = ',',
) -> GMSTTable
```

Read a temperature table. The file is read once, and the hash is
of the bytes the rows were parsed from. The member columns are read
as text, so a name like '06' keeps its zero.

### `GMSTTable`

```python
class GMSTTable:
    frame: pd.DataFrame
    member_cols: tuple[str, ...]
    path: Optional[str] = None
    sha256: Optional[str] = None
```

A temperature table with one row for a member and a year.
``frame`` has the member columns as strings, then an integer 'year'
and a float 'value'. ``path`` and ``sha256`` are those of the file
it was read from, or None if it was built from a frame.

#### `GMSTTable.from_frame`

```python
@classmethod
GMSTTable.from_frame(
    frame: pd.DataFrame,
    *,
    member_cols: Sequence[str],
    time_col: str = 'year',
    value_col: str = 'temp',
    path: Optional[str] = None,
    sha256: Optional[str] = None,
) -> GMSTTable
```

Check a table and keep its member, year and value columns.
Raises if a column is missing, a member or a year is missing
from a row, a year is not a whole number, or a member has two
rows for one year.

#### `GMSTTable.members`

```python
GMSTTable.members: list[tuple[str, ...]]
```

The members, in the order they first appear in the table.

#### `GMSTTable.series`

```python
GMSTTable.series() -> dict[tuple[str, ...], dict[int, float]]
```

The value at each year of each member.

### `assign_warming_levels`

```python
assign_warming_levels(
    table: GMSTTable,
    *,
    reference_period: tuple[int, int],
    offset: float,
    half_width: float,
    periods: Sequence[Period],
    smoothing: str,
    members: Iterable[Sequence[str]],
) -> WarmingLevels
```

The level of every member in every period.

A member's series is rebased by taking off its own mean over
``reference_period`` and adding ``offset``. Its mean over a
period's ``gmst_span`` then picks one of the period's ``levels``. A
level holds a mean from ``half_width`` below it, included, to
``half_width`` above it, left out, so two bands may touch and a mean
where they do is in the upper one. The ends are worked out from the
level and ``half_width`` as written in decimal, so 1.1 and 1.3 at
0.1 touch at 1.2. Two bands of a period may not overlap.

``smoothing`` says how the series in the table was smoothed, in
words, and goes into the record as it is. Nothing is smoothed
here. ``members`` are the members that join, each one value for
each member column, and have no default. A member of the table that
is not among them is at no level, and the record lists it. Raises if a
member that joins has no row, or lacks a value for a year of the
reference period or of a ``gmst_span``.

### `members_that_join`

```python
members_that_join(
    join: str | Mapping[str, Sequence[str]],
    declared: Iterable[Sequence[str]],
    member_cols: Sequence[str],
) -> list[tuple[str, ...]]
```

The members of ``declared`` that join a warming level, in their
order. ``join`` is "declared", under which every one of them joins,
or a mapping of member columns to the values that join, under which
a member joins when its value in each column named is listed.
Raises if a column named is not a member column, if a list is empty
or repeats a value, or if a value listed is held by no member of
``declared``.

### `Period`

```python
class Period:
    gmst_span: tuple[int, int]
    impact_span: tuple[int, int]
    levels: tuple[float, ...]
```

A calendar period and its warming levels. ``gmst_span`` is the
years the temperature is averaged over to pick a member's level, and
``impact_span`` the years of the impacts that go under that level.
Both include their first and last year, and the two may differ.
``levels`` are the levels a member can be at in this period, and
another period may have others.

#### `Period.label`

```python
Period.label: str
```

The period as a window label, from the years of the impacts.

### `WarmingLevels`

```python
class WarmingLevels:
    table: GMSTTable
    reference_period: tuple[int, int]
    offset: float
    half_width: float
    periods: tuple[Period, ...]
    smoothing: str
    means: dict[tuple[str, ...], tuple[float, ...]]
    levels: dict[tuple[str, ...], tuple[Optional[float], ...]]
    excluded: tuple[tuple[str, ...], ...] = ()
```

The level of each assessed member of a temperature table in
every period, and what decided it. ``means`` and ``levels`` hold
one value a period for each assessed member, in the order of
``periods``. A level is None where the member's mean lies in no
band. ``excluded`` are the members of the table that do not join,
which are at no level.

#### `WarmingLevels.member_cols`

```python
WarmingLevels.member_cols: tuple[str, ...]
```

#### `WarmingLevels.assignments`

```python
WarmingLevels.assignments: pd.DataFrame
```

One row for a member and a period, with the member columns,
'window', 'gmst_mean' and 'warming_level', which is NaN where
the member has no level.

#### `WarmingLevels.missing`

```python
WarmingLevels.missing(
    members: Iterable[Sequence[str]],
) -> list[tuple[str, ...]]
```

The members that have no row in the table, sorted.

#### `WarmingLevels.windows_of`

```python
WarmingLevels.windows_of(member: Sequence[str]) -> tuple[LevelWindow, ...]
```

The periods in which a member has a level, in the order of
``periods``, none for a member that does not join. Raises if the
member has no row in the table.

#### `WarmingLevels.record`

```python
WarmingLevels.record(
    members: Optional[Iterable[Sequence[str]]] = None,
    *,
    model_cols: Sequence[str],
) -> dict
```

What a manifest says of a run, as plain values. ``members``
are the members of the run, the members that join if it is left
out. In each period it counts the members at each level and the
distinct models among them, a model being the values of
``model_cols``, and the members in no band. A member's
``warming_level`` is None in a period where it is in no band,
and no list of such members says it again. Every member of the
table that does not join is under ``excluded`` with the reason.
Raises if a member of the run has no row in the table, a member
that joins is not in the run, or ``model_cols`` names a column
that is not a member column.

### `LevelWindow`

```python
class LevelWindow(NamedTuple):
    level: float
    window: str
    start: int
    end: int
```

A level a member has in a period, with the label of the period
and the first and last year of the impacts that go under it.

## Monte Carlo and delta-method trees

### `read_netcdf_leaf`

```python
read_netcdf_leaf(
    path: str | Path,
    *,
    variables: Sequence[str],
    region_dim: str,
    region_col: str,
    region_labels: str | None = None,
    kind: str | None = None,
    level_coords: dict[str, tuple[str, str | None]] | None = None,
    axis_values: dict[str, str] | None = None,
    time_dim: str | None = None,
    dropped_labels: Sequence[str] | None = None,
) -> pd.DataFrame
```

One NetCDF leaf as a long frame, one row per combination of the
dimensions of ``variables``.

``variables`` are the data variables to carry, one for extensive or
intensive application and the numerator and denominator for ratio.
``region_dim`` is the file's name for the region dimension, and it
is renamed to ``region_col``, the weights artifact's source key
column. Some trees have no coordinate on the region dimension and
keep the region ids in a separate variable, as the mortality trees
do in ``regions``. ``region_labels`` names that variable, and its
values become the region coordinate. Without it such a region
column comes out as positional integers.

With ``kind="extensive"`` the read raises if a variable's ``units``
attribute contains a percent sign, since that variable is a ratio. A
ratio whose units have no percent sign, or that has no units, is not
caught. Also raises if a variable is missing, if ``region_dim`` is
not one of their dimensions, if ``region_labels`` is missing or not
on ``region_dim`` alone, or if ``region_col`` is already a column.

``level_coords`` maps a coordinate to the tree level it holds and
the leaf's value of that level. Each has to be there, hold one
value and equal that value as text, and is left out of the frame.
Raises naming the file and both values where one differs.

``axis_values`` names every other axis of ``variables``, each
dimension and coordinate besides ``region_dim``, ``time_dim`` and
those of ``level_coords``, with the one value it holds. Each has to
hold that value as text and is left out of the frame. An axis it
does not name is refused, since it would be a column. Left unset,
every such axis is a column.

``dropped_labels`` names coordinates that lie along ``region_dim``
or ``time_dim``, one label a region or a year, and each is left out
of the frame. Such a label holds no one value, so ``axis_values``
cannot name it, and with ``axis_values`` a label left undeclared is
refused with every undeclared label named. Left unset, a label is a
column, and a target whose regions hold two labels splits on it.

In the mortality and labor Monte Carlo trees the effect of climate
change is ``rebased`` from a ``...-combined.nc4`` file minus
``rebased`` from its ``-histclim`` sibling, and the value of one
file alone is not it. No adaptation is the exception and stands
alone. The Climate Impact Lab memo "The art of rebasing and
histclim" gives the reasoning, and the Mexico example in
examples/rates shows the subtraction.

### `read_gradient_leaf`

```python
read_gradient_leaf(
    path,
    *,
    year: int,
    variable: str = 'rebased_bcde',
    vcv_variable: str = 'vcv',
    value_variable: str = 'rebased',
) -> GradientLeaf
```

One year of a delta-method leaf as a `GradientLeaf`.

``variable`` holds the gradients, over the dimensions "coefficient"
and "year" and that of the regions, in any order. ``vcv_variable``
holds the covariance matrix, and ``value_variable`` the stored
variance, read when present. A value the file marks as missing is
NaN. Raises if the file has no ``year``, if the gradient is not over
those three dimensions, or if the covariance matrix is not square or
does not match the gradient's coefficients.

### `window_gradient`

```python
window_gradient(
    gradients: np.ndarray,
    years,
    window: tuple[float, float],
) -> np.ndarray
```

The mean of stacked yearly gradients over the years of
``window``, both ends included, as in `window_means`.

``gradients`` has year on its first axis, in the order of
``years``, and its other axes pass through. Stacked leaves (year,
coefficient, region) and stacked aggregates (year, target,
coefficient) both work, and windowing before or after
`aggregate_gradient` gives the same answer. NaN entries drop out of
the mean as NaN rows do in `window_means`. Raises if the window
selects no year or starts after it ends, if ``years`` has
duplicates, or if its length does not match the first axis.

### `aggregate_gradient`

```python
aggregate_gradient(
    weights: WeightsArtifact,
    regions: list[str],
    gradient: np.ndarray,
    *,
    weight: str,
    scale: np.ndarray | None = None,
    normalize: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]
```

The target key frame and the gradient aggregated to the weight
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

### `delta_method`

```python
delta_method(
    aggregated: np.ndarray,
    vcv: np.ndarray,
    coefficients: np.ndarray | None = None,
) -> pd.DataFrame
```

A frame of the mean and standard deviation per target from
aggregated gradients, target by coefficient.

The variance is the quadratic form G V G' of each target. The mean
is G times ``coefficients``, exact when the response is linear in
the coefficients. Without ``coefficients`` the frame has only 'sd'.
A variance a rounding below zero gives a standard deviation of
zero, and a `VarianceGivenAsZero` warning says how many did. A
target whose gradient has a missing value has a standard deviation
of NaN. Raises if the shapes of the inputs do not match, or if a
variance is further below zero than a rounding.

## Generating weights

### `generate_weights`

```python
generate_weights(config: Config | str | Path) -> WeightsResult
```

Generate a weights file and its manifest from a config.

``config`` is a `Config` or the path to a TOML file. The weights file,
in the configured ``output.format``, and the manifest are written to
``config.output.dir``, as `cilreg run` does, and the result is
returned. Geometries are read from the paths in the config, so
polygons held in memory have to be written to a GeoParquet file
first, which lets the manifest record its hash.

Raises `FileNotFoundError` naming any input that is missing, and
`SumToOneError` when the weights fail their sum-to-one check, in
which case nothing is written.

### `load_config`

```python
load_config(path: str | Path) -> Config
```

The validated `Config` of the TOML file at ``path``.

Relative paths in `regions.path`, `source.path`, `weights[].raster`
and `output.dir` are resolved against the config file's directory,
not the working directory. Absolute paths, `gs://` URIs and BigQuery
`table` references pass through unchanged. Raises
`FileNotFoundError` if the file does not exist, and a pydantic
`ValidationError` naming the offending key if the config is invalid.

### `Config`

```python
class Config
```

A pydantic model. Its keys are listed under [The weights config](#the-weights-config).

### `WeightsResult`

```python
class WeightsResult:
    frame: pd.DataFrame
    schema: OutputSchema
    manifest: Manifest
    sum_report: SumToOneReport
```

A backend's output, the weights frame with its schema, its manifest
and its sum-to-one report.

### `SumToOneError`

```python
class SumToOneError(ValueError)

SumToOneError(report: SumToOneReport, result: WeightsResult)
```

The generated weights failed the sum-to-one check, and nothing was
written.

``report`` is the full `SumToOneReport`, failures included.
``result`` is the computed `WeightsResult`.

## The weights config

`cilreg run <config.toml>` and `generate_weights` read it.

| key | type | default |
| --- | --- | --- |
| `normalization` | "per_destination" or "per_source" | required |

### `[project]`

Required.

| key | type | default |
| --- | --- | --- |
| `name` | str, not empty | required |
| `description` | str | not set |

### `[regions]`

Required.

| key | type | default |
| --- | --- | --- |
| `path` | str | not set |
| `table` | str | not set |
| `id_fields` | list[str], not empty | required |
| `version` | str | not set |
| `keep` | dict[str, list[any]] | not set |
| `drop` | dict[str, list[any]] | not set |
| `on_invalid_geometry` | "repair" or "skip" or "error" | required |
| `on_null_geometry` | "error" or "skip" | "error" |
| `on_unknown_id` | "error" or "skip" | "error" |

### `[grid]`

Can be left out.

| key | type | default |
| --- | --- | --- |
| `mode` | "generate" or "prebuilt" | required |
| `resolution` | float | not set |
| `offset` | "center" or "edge" | required |
| `lon_convention` | "[-180,180)" or "[0,360)" | required |
| `path` | str | not set |
| `table` | str | not set |

### `[source]`

Can be left out.

The polygons the weighted data lives on, as the source units of a
polygon-mode run.

Declaring ``[source]`` instead of ``[grid]`` puts a run in polygon
mode. Each row of the weights then pairs a region from ``[regions]``,
the side the weights are built for such as administrative units, with
a polygon from this file such as an impact region keyed by hierid.
Any shapefile or GeoParquet with id columns will do. ``version`` is
the label the manifest records for this source.

``on_zero_overlap`` says what to do with source units whose
intersection with every region has zero geodesic area. "error" raises
naming them, and "skip" leaves them out and lists them in the
manifest's ``extra`` under ``zero_overlap_source_units``. A run over a
regional subset of targets should expect such units and set "skip".

``drop`` leaves source units out of the table by name, an id field
to the values it drops, as a unit whose data are no measure of it.
The table is the one a source without those units gives. The
manifest's ``extra`` names each of them under
``dropped_source_units`` with the weights it would have had, and
every region whose other weights are not what they were with the
unit in, with how far each moved. Under "per_source" no other
weight moves, and under "per_destination" those of the regions the
unit lay in do. A value no source unit holds is refused. A config
that sets no ``drop`` is written without the key, so the manifest's
hash of it is the one it had before the key.

| key | type | default |
| --- | --- | --- |
| `path` | str, not empty | required |
| `id_fields` | list[str], not empty | required |
| `version` | str, not empty | required |
| `on_invalid_geometry` | "repair" or "skip" or "error" | required |
| `on_zero_overlap` | "error" or "skip" | "error" |
| `drop` | dict[str, list[any]] | not set |
| `coverage_threshold` | float, above 0, at most 1 | 0.999 |

### `[[weights]]`

A list of tables, each with these keys.

One weight of the run. Every weight but ``area`` needs its
``fallback`` and its ``kind``, which have no default, and the area
weight takes neither, since its total is the region's own area and it
reads no raster. A BigQuery weight names the ``column`` of its
``table`` that holds its values. A ``unit_table`` weight reads a table
of one value per source unit in place of a raster, in polygon mode,
and takes no ``kind``.

| key | type | default |
| --- | --- | --- |
| `name` | str, not empty | required |
| `raster` | str | not set |
| `table` | str | not set |
| `column` | str, not empty | not set |
| `fallback` | "area" or "zero" or "error" or "nan" | not set |
| `kind` | "point_sum" or "area_weighted_sum" | not set |

### `[weights.unit_table]`

Can be left out.

A table of one value per source unit, a CSV or parquet file, as a
weight's source. ``keys`` maps each key column of the table to the
``[source]`` id field it holds, and ``column`` names the column of
values. ``split`` says how a unit that straddles regions shares its
value. "area" gives each piece the unit's value times the piece's
share of the unit's covered area, which a table cannot say for
itself. ``on_missing`` says what a unit gets when the table has no
row for it or a NaN, "error" refusing the run and "nan" giving it no
weight with the method "missing". Neither has a default.

| key | type | default |
| --- | --- | --- |
| `path` | str, not empty | required |
| `keys` | dict[str, str], not empty | required |
| `column` | str, not empty | required |
| `split` | "area" | not set |
| `on_missing` | "error" or "nan" | not set |

### `[backend]`

Required.

| key | type | default |
| --- | --- | --- |
| `kind` | "local" or "bigquery" | required |
| `coverage` | "exact_fraction" or "pixel_centroid" | required |

### `[backend.local]`

Can be left out.

| key | type | default |
| --- | --- | --- |
| `dask` | "off" or "local" or "slurm" | "off" |
| `n_workers` | int, at least 1 | not set |
| `threads_per_worker` | int, at least 1 | not set |
| `slurm_queue` | str, not empty | not set |
| `slurm_cores` | int, at least 1 | not set |
| `slurm_memory` | str, not empty | not set |
| `slurm_walltime` | str, not empty | not set |
| `min_segment_area_m2` | float, at least 0 | 1.0 |

### `[backend.bigquery]`

Can be left out.

| key | type | default |
| --- | --- | --- |
| `project` | str, not empty | not set |
| `temp_dataset` | str, not empty | not set |
| `dry_run_byte_ceiling` | int, at least 0 | 10000000000 |
| `staging_uri` | str | not set |
| `cache_temp_tables` | bool | false |
| `temp_table_expiration_hours` | int, at least 1 | 24 |
| `use_bqstorage` | bool | false |
| `densify_step` | float, above 0 | 0.1 |
| `location` | str | not set |

### `[output]`

Required.

| key | type | default |
| --- | --- | --- |
| `dir` | str, not empty | required |
| `format` | "parquet" or "csv" or "both" | "parquet" |
| `confirm_cost` | bool | true |

### `[validation]`

Can be left out.

| key | type | default |
| --- | --- | --- |
| `sum_tolerance` | float, above 0 | 1e-06 |
| `cross_backend_tolerance` | float, above 0 | 0.001 |
| `mass_balance_tolerance` | float, above 0 | 1e-06 |

## The pipeline config

`cilreg pipeline <config.toml>` reads it.

The config of a pipeline run. Without ``weights`` the run is a
passthrough, with statistics per source region and no spatial
aggregation. A config that needs an extra the environment lacks is
refused before the tree is walked, by the dry run as well.

| key | type | default |
| --- | --- | --- |
| `roots` | dict[str, str] | {} |

### `[weights]`

Can be left out.

The weights of a pipeline run, which applies them to each leaf.

A table built against targets that do not hold every source unit
whole records the units they hold in part, by the share of each
unit's own area that lies in the targets. Such a unit's weights sum
to one over that part, so its whole value goes to the targets it
meets. A run is refused on a table that records any, unless
``partial_coverage`` declares how many it accepts and how small a
share, and the table holds no more and none smaller.

| key | type | default |
| --- | --- | --- |
| `dir` | str, not empty | required |
| `stem` | str | "weights" |
| `weight` | str, not empty | required |

### `[weights.partial_coverage]`

Can be left out.

The partial coverage a run accepts of its weights table.
``count`` is the most source units the table may record as partly
covered by its targets, and ``smallest`` the least share of its own
area any of them may have in them. A table with more such units, or
with one of a smaller share, is refused, so the declaration is of
the table that was looked at and another is met again.

| key | type | default |
| --- | --- | --- |
| `count` | int, at least 1 | required |
| `smallest` | float, at least 0, at most 1 | required |

### `[tree]`

Required.

Declared layout of the Monte Carlo tree.

``levels`` names the directory levels in path order, and a level
that is not a sample dimension becomes a column of the statistics.
``expect`` gives the values of each level, and the leaves are every
combination of them, each at ``root/<v1>/.../<vN>/filename``.
``exclude`` takes cells out of those combinations. A cell has one
value for each level, and ``"*"`` stands for every value of its
level. ``subtract_filename`` names a sibling file whose values are
taken off the leaf's, row for row. Two NetCDF files have to state
one unit of the value, and the run is refused at a leaf whose files
state two, or one and none. A declared leaf that is not on
disk fails the run before any work. A reduce may take fewer leaves
than were aggregated, with a narrower ``expect`` or a longer
``exclude``, and its statistics then hold ``n_members`` whatever the
config asks.

Under ``data.format = "zarr"`` a leaf is a selection in a zarr
store, and ``store`` takes the place of ``filename``. It is the
store's path under ``root``, such as
``"mortality_damages_{batch}.zarr"``, where a level in braces picks
the store. Every other level selects one value along the store's
coordinate of its own name, or along the one ``data.level_coords``
names.

| key | type | default |
| --- | --- | --- |
| `root` | str, not empty | required |
| `levels` | list[str], not empty | required |
| `filename` | str, not empty | not set |
| `store` | str, not empty | not set |
| `subtract_filename` | str | not set |
| `expect` | dict[str, list[str]] | required |
| `exclude` | list[list[str]] | [] |

### `[data]`

Required.

What a leaf contains and how to aggregate it.

``format`` is declared and never inferred from the file extension.
For ``netcdf`` leaves, which need the ``[netcdf]`` extra,
``value_col`` names the data variable and ``region_dim`` the file's
region dimension. The reader turns it into the source key column of
the weights artifact, or into ``region_col`` in a run without
weights. Every other dimension passes through as a parquet column
would. A leaf or histclim file that holds statistics is refused by
its name, and a NetCDF file's dimensions and coordinates count as
its columns.

``level_coords`` maps a tree level to the NetCDF coordinate that
holds it in each leaf, as agriculture's leaves carry batch, rcp,
gcm, ssp and their iam as ``model``. Each such coordinate has to
hold one value equal, as text, to the leaf's level, and is then left
out, so the tree path and the file check each other. A coordinate
that is not declared and collides with no level passes through as
any other, unless ``axis_values`` is set.

``axis_values`` names each other axis of a NetCDF leaf, one that is
not a tree level, the region or the time, with the value every leaf
holds on it, as agriculture's valued leaves hold variable,
demand_topcode and Es_Ed. Each has to hold that one value, as text,
and is left out, and an axis it does not name is refused, so no axis
reaches the statistics as a column. Left unset, every such axis
passes through as a column.

``dropped_labels`` names the NetCDF coordinates that lie along the
region or the time, one label a region or a year, as agriculture's
valued leaves carry trading_group, and each is left out. A label
holds no one value, so ``axis_values`` cannot declare it, and with
``axis_values`` set a label not named here is refused. Left unset, a
label passes through as a column, and a target whose regions hold
two labels splits on it.

``format = "zarr"`` reads a variable of a zarr store, at zarr format
2 or 3, and needs the ``[zarr]`` extra. ``value_col`` names the
variable and ``region_dim`` the store's region dimension, whose
coordinate holds the region ids. ``subtract_col`` names a variable
of the same store, of the same dimensions and units, whose values
are taken off the value's, cell for cell. ``add_col`` names a
variable of the same store, of the same dimensions and units, whose
values are added to the value's, cell for cell, before anything
else is done with them, so a step at "file" and the subtraction act
on the sum. A cell either of the two has no value in has none.
``level_coords`` names the
coordinate a level selects along, where its name is not the level's.
A coordinate of one value with no dimension holds the store's one
value of its level. So does the coordinate named for a level that
picks the store, which may also lie along a dimension of that one
value, as a store of one batch holds a dimension batch of length
one. ``axis_values`` and
``dropped_labels`` keep their meaning. A dimension or a coordinate
that none of these declares is refused, whether or not
``axis_values`` is set. The dry run reads each store's own metadata
and refuses what it can before any leaf is read. A leaf's
selection is read with the others of one chunk of ``value_col``.

``units`` declares what the table's value is in, as a delta run's
``data.units`` does. The files' own units are recorded as they state
them, under ``units``, and they are the input's, which need not be
the table's: a share of GDP taken from files of dollars states
dollars. The leaves manifest and the statistics manifest hold the
declaration under ``declared_units``, beside them, and a run that
declares none writes what it wrote. The declaration decides nothing
a leaf holds, so it is no part of the aggregation's identity, and a
reduce may declare the units of leaves aggregated without one. A
reduce that declares other units than its leaves were aggregated
under is refused.

| key | type | default |
| --- | --- | --- |
| `format` | "parquet" or "csv" or "netcdf" or "zarr" | "parquet" |
| `value_col` | str | "value" |
| `denominator_col` | str | not set |
| `kind` | "extensive" or "intensive" or "ratio" | required |
| `version` | str, not empty | required |
| `group_col` | str | not set |
| `region_dim` | str | not set |
| `region_labels` | str | not set |
| `region_col` | str | not set |
| `level_coords` | dict[str, str] | not set |
| `axis_values` | dict[str, str] | not set |
| `dropped_labels` | list[str] | not set |
| `subtract_col` | str | not set |
| `add_col` | str | not set |
| `units` | str, not empty | not set |

### `[stats]`

Required.

Statistics stage.

``time_reduction`` has no default. "window_mean" averages each
member's years in a window first. "pooled" takes every year of a
member inside a window as a member of the sample, so a model weight
applies to each year and ``summation`` acts on the pooled mean
alone. A year inside two windows is pooled in both, and the counts
add ``n_sample``, the member-years behind a statistic. "per_year"
keeps each year from the first to the last of ``years``, which takes
the place of ``windows``, and the file has a ``year`` column in place
of ``window``. A year a member lacks there leaves it out of that
year's statistics. Pooled years and years kept always reduce from
the leaf files, so they need ``output.write_leaves`` and a
``[reduce.pandas]`` budget before a leaf is read, and refuse
``output.write_reduced`` and a run without ``[weights]``.

Under stage ``all`` with "window_mean" each leaf is reduced to its
window means as it is aggregated, so other ``windows`` take a new
run, or a run of the reduce stage over leaves that were kept. A
reduce may change any key here. Under "fast" the last bits of a
mean follow the order the workers finish in. ``model_weight_names``
declares the table row of each model whose name is not its row's,
and the manifest keeps the rows used as ``model_weights_record``,
beside ``time_reduction``, ``quantile_method``, ``summation`` and
what the ``plain_median`` column means.

| key | type | default |
| --- | --- | --- |
| `sample_dims` | list[str], not empty | required |
| `time_col` | str, not empty | required |
| `windows` | list[tuple[float, float]] | [] |
| `quantiles` | list[float] | [] |
| `include_mean` | bool | true |
| `include_n_members` | bool | false |
| `quantile_method` | "linear" or "lower_step" or "inverted_cdf" | required |
| `summation` | "fast" or "exact" | required |
| `time_reduction` | "window_mean" or "pooled" or "per_year" | required |
| `years` | tuple[int, int] | not set |
| `model_weights` | str | not set |
| `model_weight_level` | str | not set |
| `model_weight_names` | dict[str, str] | {} |
| `model_dims` | list[str] | not set |

### `[stats.warming_levels]`

Can be left out.

Warming levels in place of calendar windows.

``gmst`` is the temperature table and ``member`` its columns that
name a series, each of them also a tree level. Nothing that decides
a level has a default. ``reference_period`` and ``offset`` go
together, since the offset is the warming up to that period.
``smoothing`` says in words how the series in the table was
smoothed, and "unknown" is an answer. ``join`` names the members
that join, "declared" for every member the tree declares, or a table
of member columns to the values that join. A member of the tree
that does not join is pooled at no level, and the record lists it.

Each period gives its own ``levels``. A level's band holds a mean
from ``half_width`` below it, included, to ``half_width`` above it,
left out, so bands that touch share no mean, and a config whose
bands overlap in a period is refused when it is read. Bands are
taken as written in decimal, so 1.1 and 1.3 at half_width 0.1
touch. For each
period and level the record counts the members and the distinct
models among them, a model being the values of ``stats.model_dims``,
which have to be member columns, and it counts the members in no
band of the period.

A leaf is pooled under the level its member has in a period, and
left out of the periods where it has none. The statistics gain a
``warming_level`` column beside ``window``, and their counts add
``n_bin_members``, the series of the table behind a statistic. A
level nobody reaches in a period has no row, and the manifest gives
it a zero. Statistics come from the leaf files under every stage.
"per_year" is refused, and so are ``stats.windows`` and
``stats.model_weights``, since members at a level count equally. A
member of the tree with no row in the table is refused before any
leaf is read, and so is a leaf without a year of an impact span, as
a row or as a value. The manifest holds the whole record under
``warming_levels``.

| key | type | default |
| --- | --- | --- |
| `gmst` | str, not empty | required |
| `member` | list[str], not empty | required |
| `time_col` | str | "year" |
| `value_col` | str | "temp" |
| `sep` | str | "," |
| `reference_period` | tuple[int, int] | required |
| `offset` | float | required |
| `half_width` | float, above 0 | required |
| `smoothing` | str, not empty | required |
| `join` | "declared" or dict[str, list[str]] | required |

### `[[stats.warming_levels.periods]]`

A list of tables, each with these keys.

A calendar period of a warming level product. ``gmst_span`` is
the years the temperature is averaged over to pick a member's
level, and ``impact_span`` the years of the impacts. Both include
their first and last year. ``levels`` are the levels of this period
alone, since the levels members reach by mid century are not those
they reach by its end.

| key | type | default |
| --- | --- | --- |
| `gmst_span` | tuple[int, int] | required |
| `impact_span` | tuple[int, int] | required |
| `levels` | list[float], not empty | required |

### `[output]`

Required.

Where the results are written. ``stem`` names the statistics and
manifest files, so several runs can share one directory.
``write_reduced`` also writes the pooled window means, one row a
target, window and sample member, which `regroup` works on.
``write_leaves`` keeps every aggregated leaf with its years under
``leaves/``. It is off unless asked for, because the leaves take far
more disk than the statistics. ``leaves_stem`` names the leaves
manifest, and is ``stem`` unless set, so a product with other
windows can take its own stem and reduce the leaves of another.

A leaf is a parquet file at
``leaves/<level values>/<name>.aggregated.parquet``, with
``target_ordinal``, the id fields, its own dimensions, the value and
``weight_share``. A ratio's leaf holds its ``numerator`` and
``denominator`` after the share, with its rows whose denominator
sums to zero, so a ``[regroup]`` config can sum them. Its rows are
sorted by target and cut into row
groups of the same targets in every leaf, so a range of targets is
read from every leaf without the rest. ``leaves/targets.<hash>.parquet``
gives the ids of each ordinal in their own type, so an integer 1 and
a string "1" are different targets. A leaf's own dimension has to be
an integer, a float, a boolean or a plain string. Its footer names
what made it, and paths are recorded and never compared. The leaves
manifest is written with ``"complete": false`` before the first leaf
and again when every leaf has succeeded. A run that would write a
leaf another stem's manifest lists is refused, and ``write_reduced``
is refused under stage ``reduce``.

A store run is refused at a leaf whose value, or whose subtracted
variable, is NaN in every cell, and a file run at a leaf whose two
NetCDF files state different units. The leaves manifest then stays
incomplete and records the refusal and each leaf's outcome,
aggregated, refused, failed or not read. Under stage ``all`` the
statistics manifest is written as well, with the refusal and no
statistics. A reduce over such leaves says the run was refused, at
which leaf and why.

A leaf's record lists the targets it leaves out and counts, in
``n_without_basis``, those with no basis in any of its years. It
holds no share, since a share is taken over the years of a window,
and only the statistics know the windows. Where a leaves manifest
is written, the statistics manifest names it by its path, the hash
of its file and the hash of what it says, and keeps of each leaf
only what its own run knows, the rows its window
means came to and the peak memory of its worker, under
``leaf_runs``. A run that writes no leaves keeps each leaf's record
under ``leaves``. A run that subtracts NetCDF files lists in
both manifests, under ``units``, the units its leaves state, and a
run that compares no units writes no such key. Leaves are written
in format version 6 and versions 4 and 5 are read as well. Both
manifests list their leaves in the plan's order.

| key | type | default |
| --- | --- | --- |
| `dir` | str, not empty | required |
| `write_leaves` | bool | false |
| `leaves_stem` | str | not set |
| `stem` | str | "statistics" |
| `write_reduced` | bool | false |

### `[policies]`

Can be left out.

What to do with source units that cannot take part in applying the
weights, the ``[policies]`` of a pipeline config and the ``policies``
of `apply_weights`.

Each key is "error" or "skip". "error" raises naming the units.
"skip" leaves them out with a warning, and the result lists them in
its ``coverage``. ``on_unmatched`` is for units in the data that are
not in the weight file, whose values cannot reach any target.
``on_zero_weight`` is for units in the weight file whose weights are
all zero or NaN. ``on_absent_from_data`` is for units in the weight
file that the data does not have, whose targets lose what the
weights gave them.

| key | type | default |
| --- | --- | --- |
| `on_unmatched` | "error" or "skip" | "error" |
| `on_zero_weight` | "error" or "skip" | "error" |
| `on_absent_from_data` | "error" or "skip" | "error" |

### `[run]`

Can be left out.

``n_workers`` processes aggregate the leaves in waves, each wave on
new workers, since a worker's resident memory grows with the leaves
it has taken. A worker that dies stops the run, naming the leaves in
flight and saying how the workers ended.

| key | type | default |
| --- | --- | --- |
| `n_workers` | int, at least 1 | 1 |

### `[reduce]`

Can be left out.

| key | type | default |
| --- | --- | --- |
| `kind` | "pandas" | "pandas" |

### `[reduce.pandas]`

Can be left out.

Options of the pandas backend. ``memory_gb`` is the memory all
its workers may hold together, which the blocks are sized from, and
``targets_per_block`` declares their size instead. One of the two is
needed and neither has a default. ``n_workers`` defaults to
``run.n_workers``.

Blocks are sized from a planned number of bytes for each row kept,
and ``--dry-run`` prints them. The first block is measured, and the
manifest records the plan and the measurement under
``reduce.block_size``. On Linux a first block large enough to judge
that takes more than a quarter over its plan stops the run, with
nothing written. On macOS it is recorded and not judged. A declared
``targets_per_block`` is a whole number of the leaves' row groups,
warns, and is recorded and not judged. A budget too small for one
row group is found after the leaves are written, and a reduce then
takes them with a larger one. The statistics have the same bits
whatever the number of workers.

| key | type | default |
| --- | --- | --- |
| `memory_gb` | float, above 0 | not set |
| `targets_per_block` | int, at least 1 | not set |
| `n_workers` | int, at least 1 | not set |

### `[[join]]`

A list of tables, each with these keys.

One table joined onto each leaf's rows as the column ``name``.
``keys`` maps each key column of the table to a dimension of the
run, which is a leaf column, a tree level or the column of an
earlier join. Joins compose, so a table of region to country adds a
column that only a later join keys on. ``fixed`` holds a key column
of the table at one value. ``at`` has no default. At "file" a join
is made on each file before the histclim difference and is gone
after it. At "source" it is made on the difference before the
weights, where a row is a source region in a year. "target" is not
built yet.

A run row with no table row, or with a NaN value, is refused under
``on_missing = "error"`` and becomes NaN under "nan". Without weights
the regions are known only in the leaves, so each leaf refuses its
own. Before any leaf is read a table is refused if it holds
statistics, if a key repeats, if a value a use computes with is not
a number, if a key column holds another kind of value than its
dimension, or if a key column matches none of the run's values.
``path`` is a local file. The manifest records each table by its
hash, with the values that match nothing and the rows it lacked.

| key | type | default |
| --- | --- | --- |
| `name` | str, not empty | required |
| `path` | str, not empty | required |
| `format` | "parquet" or "csv" or "netcdf" | required |
| `value` | str, not empty | required |
| `keys` | dict[str, str], not empty | required |
| `fixed` | dict[str, str or int or float] | {} |
| `at` | "file" or "source" or "target" | required |
| `on_missing` | "error" or "nan" | "error" |

### `[join.reduce]`

Can be left out.

A reduction of a join's table over the columns ``over``, which are
gone from it after, by ``by``. Only "max" is built. A NaN among the
rows reduced leaves their value NaN.

| key | type | default |
| --- | --- | --- |
| `over` | list[str], not empty | required |
| `by` | "max" | required |

### `[[step]]`

A list of tables, each with these keys.

One step of the per-cell transform, on the value column. ``op`` and
``at`` have no default, and steps run in the order listed. At "file"
a step acts on a leaf and on its histclim sibling apart, before the
difference. At "source" it acts on the difference, before the
weights. "exp" takes no operand. "add", "multiply", "min" and "divide"
take a joined column ``by`` or a ``constant``. "divide" runs only at
"source". Dividing by a column is refused in a run with weights, which
divides totals with ``kind = "ratio"``, and dividing by a constant is
not, since it scales every cell alike. "recentre" subtracts the mean
over its ``window`` of years, which every group of a leaf has to hold
in full. A recentre's ``skip_zero`` names the ratio's denominator, and
a group whose denominator is zero in every row of the leaf, which
weighs nothing in its unit's ratio, then takes the value zero in
every row, which adds nothing to either sum of the ratio in any year,
and is not refused for lacking a year of the window. A unit no other
group weighs is left out as one whose denominator sums to zero. A
group that weighs something is recentred as before. A step that
names an operand its op does not take is refused, and a step reads
only a join made at its own point. The manifest records the steps,
the cells each "min" bounded and the groups each recentre spared
that lacked a year of the window.

| key | type | default |
| --- | --- | --- |
| `op` | "exp" or "add" or "multiply" or "min" or "divide" or "recentre" | required |
| `at` | "file" or "source" | required |
| `by` | str, not empty | not set |
| `constant` | float | not set |
| `window` | tuple[int, int] | not set |
| `skip_zero` | str, not empty | not set |

## The combine config

`cilreg pipeline <config.toml>` reads it when it has a `[combine]` table.

The config of a combination of runs. ``[stats]`` decides the
statistics of the combined members, whatever the runs' own were.
``[stats.warming_levels]`` is refused in this version, a limitation
and not a rule, since members windowed by their warming levels have
no tested path through a combination.

The runs have to share their tree levels, their target table and
their leaf columns. A member is the leaves of the runs with the same
level values, and pairing them so is assumed and not checked, which
the manifest says in words. A target an extensive run leaves out for
"no weight" counts as zero in it, and one a run leaves out for
another reason is left out as "left out of an input". A run that
lacks a row another has inside a window is refused. A combination
writes its statistics and their manifest and nothing else, and the
manifest records each input by the hash of its leaves manifest, with
its sign and its kind. `combine` is the same arithmetic on frames.

| key | type | default |
| --- | --- | --- |
| `roots` | dict[str, str] | {} |

### `[combine]`

Required.

``op`` "sum" adds two or more extensive runs, and "difference"
takes the second of two runs of one kind from the first. ``members``
"same" refuses runs whose members differ, and "common" combines the
members every run has and records the others.

| key | type | default |
| --- | --- | --- |
| `op` | "sum" or "difference" | required |
| `members` | "same" or "common" | "same" |

### `[[combine.input]]`

A list of tables, each with these keys.

A run to combine, by the leaves manifest its aggregation wrote,
never by a statistics file. ``name`` is how the records and refusals
call it.

| key | type | default |
| --- | --- | --- |
| `name` | str, not empty | required |
| `leaves_manifest` | str, not empty | required |

### `[stats]`

Required.

Statistics stage.

``time_reduction`` has no default. "window_mean" averages each
member's years in a window first. "pooled" takes every year of a
member inside a window as a member of the sample, so a model weight
applies to each year and ``summation`` acts on the pooled mean
alone. A year inside two windows is pooled in both, and the counts
add ``n_sample``, the member-years behind a statistic. "per_year"
keeps each year from the first to the last of ``years``, which takes
the place of ``windows``, and the file has a ``year`` column in place
of ``window``. A year a member lacks there leaves it out of that
year's statistics. Pooled years and years kept always reduce from
the leaf files, so they need ``output.write_leaves`` and a
``[reduce.pandas]`` budget before a leaf is read, and refuse
``output.write_reduced`` and a run without ``[weights]``.

Under stage ``all`` with "window_mean" each leaf is reduced to its
window means as it is aggregated, so other ``windows`` take a new
run, or a run of the reduce stage over leaves that were kept. A
reduce may change any key here. Under "fast" the last bits of a
mean follow the order the workers finish in. ``model_weight_names``
declares the table row of each model whose name is not its row's,
and the manifest keeps the rows used as ``model_weights_record``,
beside ``time_reduction``, ``quantile_method``, ``summation`` and
what the ``plain_median`` column means.

| key | type | default |
| --- | --- | --- |
| `sample_dims` | list[str], not empty | required |
| `time_col` | str, not empty | required |
| `windows` | list[tuple[float, float]] | [] |
| `quantiles` | list[float] | [] |
| `include_mean` | bool | true |
| `include_n_members` | bool | false |
| `quantile_method` | "linear" or "lower_step" or "inverted_cdf" | required |
| `summation` | "fast" or "exact" | required |
| `time_reduction` | "window_mean" or "pooled" or "per_year" | required |
| `years` | tuple[int, int] | not set |
| `model_weights` | str | not set |
| `model_weight_level` | str | not set |
| `model_weight_names` | dict[str, str] | {} |
| `model_dims` | list[str] | not set |

### `[stats.warming_levels]`

Can be left out.

Warming levels in place of calendar windows.

``gmst`` is the temperature table and ``member`` its columns that
name a series, each of them also a tree level. Nothing that decides
a level has a default. ``reference_period`` and ``offset`` go
together, since the offset is the warming up to that period.
``smoothing`` says in words how the series in the table was
smoothed, and "unknown" is an answer. ``join`` names the members
that join, "declared" for every member the tree declares, or a table
of member columns to the values that join. A member of the tree
that does not join is pooled at no level, and the record lists it.

Each period gives its own ``levels``. A level's band holds a mean
from ``half_width`` below it, included, to ``half_width`` above it,
left out, so bands that touch share no mean, and a config whose
bands overlap in a period is refused when it is read. Bands are
taken as written in decimal, so 1.1 and 1.3 at half_width 0.1
touch. For each
period and level the record counts the members and the distinct
models among them, a model being the values of ``stats.model_dims``,
which have to be member columns, and it counts the members in no
band of the period.

A leaf is pooled under the level its member has in a period, and
left out of the periods where it has none. The statistics gain a
``warming_level`` column beside ``window``, and their counts add
``n_bin_members``, the series of the table behind a statistic. A
level nobody reaches in a period has no row, and the manifest gives
it a zero. Statistics come from the leaf files under every stage.
"per_year" is refused, and so are ``stats.windows`` and
``stats.model_weights``, since members at a level count equally. A
member of the tree with no row in the table is refused before any
leaf is read, and so is a leaf without a year of an impact span, as
a row or as a value. The manifest holds the whole record under
``warming_levels``.

| key | type | default |
| --- | --- | --- |
| `gmst` | str, not empty | required |
| `member` | list[str], not empty | required |
| `time_col` | str | "year" |
| `value_col` | str | "temp" |
| `sep` | str | "," |
| `reference_period` | tuple[int, int] | required |
| `offset` | float | required |
| `half_width` | float, above 0 | required |
| `smoothing` | str, not empty | required |
| `join` | "declared" or dict[str, list[str]] | required |

### `[[stats.warming_levels.periods]]`

A list of tables, each with these keys.

A calendar period of a warming level product. ``gmst_span`` is
the years the temperature is averaged over to pick a member's
level, and ``impact_span`` the years of the impacts. Both include
their first and last year. ``levels`` are the levels of this period
alone, since the levels members reach by mid century are not those
they reach by its end.

| key | type | default |
| --- | --- | --- |
| `gmst_span` | tuple[int, int] | required |
| `impact_span` | tuple[int, int] | required |
| `levels` | list[float], not empty | required |

### `[output]`

Required.

Where the results are written. ``stem`` names the statistics and
manifest files, so several runs can share one directory.
``write_reduced`` also writes the pooled window means, one row a
target, window and sample member, which `regroup` works on.
``write_leaves`` keeps every aggregated leaf with its years under
``leaves/``. It is off unless asked for, because the leaves take far
more disk than the statistics. ``leaves_stem`` names the leaves
manifest, and is ``stem`` unless set, so a product with other
windows can take its own stem and reduce the leaves of another.

A leaf is a parquet file at
``leaves/<level values>/<name>.aggregated.parquet``, with
``target_ordinal``, the id fields, its own dimensions, the value and
``weight_share``. A ratio's leaf holds its ``numerator`` and
``denominator`` after the share, with its rows whose denominator
sums to zero, so a ``[regroup]`` config can sum them. Its rows are
sorted by target and cut into row
groups of the same targets in every leaf, so a range of targets is
read from every leaf without the rest. ``leaves/targets.<hash>.parquet``
gives the ids of each ordinal in their own type, so an integer 1 and
a string "1" are different targets. A leaf's own dimension has to be
an integer, a float, a boolean or a plain string. Its footer names
what made it, and paths are recorded and never compared. The leaves
manifest is written with ``"complete": false`` before the first leaf
and again when every leaf has succeeded. A run that would write a
leaf another stem's manifest lists is refused, and ``write_reduced``
is refused under stage ``reduce``.

A store run is refused at a leaf whose value, or whose subtracted
variable, is NaN in every cell, and a file run at a leaf whose two
NetCDF files state different units. The leaves manifest then stays
incomplete and records the refusal and each leaf's outcome,
aggregated, refused, failed or not read. Under stage ``all`` the
statistics manifest is written as well, with the refusal and no
statistics. A reduce over such leaves says the run was refused, at
which leaf and why.

A leaf's record lists the targets it leaves out and counts, in
``n_without_basis``, those with no basis in any of its years. It
holds no share, since a share is taken over the years of a window,
and only the statistics know the windows. Where a leaves manifest
is written, the statistics manifest names it by its path, the hash
of its file and the hash of what it says, and keeps of each leaf
only what its own run knows, the rows its window
means came to and the peak memory of its worker, under
``leaf_runs``. A run that writes no leaves keeps each leaf's record
under ``leaves``. A run that subtracts NetCDF files lists in
both manifests, under ``units``, the units its leaves state, and a
run that compares no units writes no such key. Leaves are written
in format version 6 and versions 4 and 5 are read as well. Both
manifests list their leaves in the plan's order.

| key | type | default |
| --- | --- | --- |
| `dir` | str, not empty | required |
| `write_leaves` | bool | false |
| `leaves_stem` | str | not set |
| `stem` | str | "statistics" |
| `write_reduced` | bool | false |

### `[reduce]`

Can be left out.

| key | type | default |
| --- | --- | --- |
| `kind` | "pandas" | "pandas" |

### `[reduce.pandas]`

Can be left out.

Options of the pandas backend. ``memory_gb`` is the memory all
its workers may hold together, which the blocks are sized from, and
``targets_per_block`` declares their size instead. One of the two is
needed and neither has a default. ``n_workers`` defaults to
``run.n_workers``.

Blocks are sized from a planned number of bytes for each row kept,
and ``--dry-run`` prints them. The first block is measured, and the
manifest records the plan and the measurement under
``reduce.block_size``. On Linux a first block large enough to judge
that takes more than a quarter over its plan stops the run, with
nothing written. On macOS it is recorded and not judged. A declared
``targets_per_block`` is a whole number of the leaves' row groups,
warns, and is recorded and not judged. A budget too small for one
row group is found after the leaves are written, and a reduce then
takes them with a larger one. The statistics have the same bits
whatever the number of workers.

| key | type | default |
| --- | --- | --- |
| `memory_gb` | float, above 0 | not set |
| `targets_per_block` | int, at least 1 | not set |
| `n_workers` | int, at least 1 | not set |

### `[run]`

Can be left out.

``n_workers`` processes aggregate the leaves in waves, each wave on
new workers, since a worker's resident memory grows with the leaves
it has taken. A worker that dies stops the run, naming the leaves in
flight and saying how the workers ended.

| key | type | default |
| --- | --- | --- |
| `n_workers` | int, at least 1 | 1 |

## The regroup config

`cilreg pipeline <config.toml>` reads it when it has a `[regroup]` table.

The config of a regroup of a run's targets. ``[stats]`` decides
the statistics of the groups, whatever the run's own were.

A ratio run's group is the sum of its targets' numerators over the
sum of their denominators, and an extensive run's the sum of their
values. Both are taken year by year, before the window means. An
intensive run is refused, and `regroup` takes its groups from its
window means. A group has no value in a year where one of its targets
has no row or lacks a side of its ratio. A target the run leaves out
for no weight counts as zero. A leaf that leaves out one of a group's
targets for another reason leaves the group out as "member left
out", a group's targets being its members. A group whose denominator
sums to zero in every row of a
leaf is left out of it as "zero denominator".

With ``[weights]``, the weights the run was aggregated with, a
group's share is the basis behind its value over its whole basis. A
target counted as zero still has its basis in that whole, as a run
aggregated to the groups counts it. A group none of whose targets
has any basis is measured by their weights, as `apply_weights`
measures a target fed by the area fallback alone. Without ``[weights]``, the share
is the smallest of its targets', which can only be lower. Other weights, by their hash, or another weight name are
refused.

With ``[stats.warming_levels]`` the statistics are over the members
at a level in a period, as a reduce's are and by its code. A leaf's
groups are taken year by year, then their mean over a period, and
the leaves are pooled by the level their member has in it. The
members are those of the leaves the regroup takes. A group with a
value for some years of a period and not for all of them is refused.

A regroup writes its statistics and their
manifest and nothing else, and the manifest records the run by the
hash of its leaves manifest.

| key | type | default |
| --- | --- | --- |
| `roots` | dict[str, str] | {} |

### `[regroup]`

Required.

``leaves_manifest`` names the run by the leaves manifest its
aggregation wrote, never by a statistics file. ``by`` names the id
fields of a group. They are a leading run of the leaves' own id
fields, and fewer of them. So the targets of a group are next to
each other, as the states of a country are.

``expect`` and ``exclude`` take fewer leaves than the run aggregated,
as ``[tree]`` does for a reduce, by the same rule: the leaves are
every combination of the values ``expect`` gives each level of the
run's tree, less the cells of ``exclude``, where ``"*"`` stands for
every value of its level. Each of them has to be a leaf the run
aggregated. Left out, a regroup takes every leaf. With ``expect``
the statistics hold ``n_members`` whatever the config asks, the
leaves taken are part of what the regroup's ``digest`` is a hash of,
and a model weight is asked only of the models among them.

``units`` declares what the regroup's table is in, as a run's
``data.units`` does. The statistics manifest holds it under
``declared_units``, or, where none is declared, the units the leaves
were aggregated under. A regroup that declares other units than its
leaves is refused, and one whose leaves and config declare none
writes what it wrote.

| key | type | default |
| --- | --- | --- |
| `leaves_manifest` | str, not empty | required |
| `by` | list[str], not empty | required |
| `expect` | dict[str, list[str]] | not set |
| `exclude` | list[list[str]] | [] |
| `units` | str, not empty | not set |

### `[weights]`

Can be left out.

Where the weights artifact lives and which weight to apply.

| key | type | default |
| --- | --- | --- |
| `dir` | str, not empty | required |
| `stem` | str | "weights" |
| `weight` | str, not empty | required |

### `[stats]`

Required.

Statistics stage.

``time_reduction`` has no default. "window_mean" averages each
member's years in a window first. "pooled" takes every year of a
member inside a window as a member of the sample, so a model weight
applies to each year and ``summation`` acts on the pooled mean
alone. A year inside two windows is pooled in both, and the counts
add ``n_sample``, the member-years behind a statistic. "per_year"
keeps each year from the first to the last of ``years``, which takes
the place of ``windows``, and the file has a ``year`` column in place
of ``window``. A year a member lacks there leaves it out of that
year's statistics. Pooled years and years kept always reduce from
the leaf files, so they need ``output.write_leaves`` and a
``[reduce.pandas]`` budget before a leaf is read, and refuse
``output.write_reduced`` and a run without ``[weights]``.

Under stage ``all`` with "window_mean" each leaf is reduced to its
window means as it is aggregated, so other ``windows`` take a new
run, or a run of the reduce stage over leaves that were kept. A
reduce may change any key here. Under "fast" the last bits of a
mean follow the order the workers finish in. ``model_weight_names``
declares the table row of each model whose name is not its row's,
and the manifest keeps the rows used as ``model_weights_record``,
beside ``time_reduction``, ``quantile_method``, ``summation`` and
what the ``plain_median`` column means.

| key | type | default |
| --- | --- | --- |
| `sample_dims` | list[str], not empty | required |
| `time_col` | str, not empty | required |
| `windows` | list[tuple[float, float]] | [] |
| `quantiles` | list[float] | [] |
| `include_mean` | bool | true |
| `include_n_members` | bool | false |
| `quantile_method` | "linear" or "lower_step" or "inverted_cdf" | required |
| `summation` | "fast" or "exact" | required |
| `time_reduction` | "window_mean" or "pooled" or "per_year" | required |
| `years` | tuple[int, int] | not set |
| `model_weights` | str | not set |
| `model_weight_level` | str | not set |
| `model_weight_names` | dict[str, str] | {} |
| `model_dims` | list[str] | not set |

### `[stats.warming_levels]`

Can be left out.

Warming levels in place of calendar windows.

``gmst`` is the temperature table and ``member`` its columns that
name a series, each of them also a tree level. Nothing that decides
a level has a default. ``reference_period`` and ``offset`` go
together, since the offset is the warming up to that period.
``smoothing`` says in words how the series in the table was
smoothed, and "unknown" is an answer. ``join`` names the members
that join, "declared" for every member the tree declares, or a table
of member columns to the values that join. A member of the tree
that does not join is pooled at no level, and the record lists it.

Each period gives its own ``levels``. A level's band holds a mean
from ``half_width`` below it, included, to ``half_width`` above it,
left out, so bands that touch share no mean, and a config whose
bands overlap in a period is refused when it is read. Bands are
taken as written in decimal, so 1.1 and 1.3 at half_width 0.1
touch. For each
period and level the record counts the members and the distinct
models among them, a model being the values of ``stats.model_dims``,
which have to be member columns, and it counts the members in no
band of the period.

A leaf is pooled under the level its member has in a period, and
left out of the periods where it has none. The statistics gain a
``warming_level`` column beside ``window``, and their counts add
``n_bin_members``, the series of the table behind a statistic. A
level nobody reaches in a period has no row, and the manifest gives
it a zero. Statistics come from the leaf files under every stage.
"per_year" is refused, and so are ``stats.windows`` and
``stats.model_weights``, since members at a level count equally. A
member of the tree with no row in the table is refused before any
leaf is read, and so is a leaf without a year of an impact span, as
a row or as a value. The manifest holds the whole record under
``warming_levels``.

| key | type | default |
| --- | --- | --- |
| `gmst` | str, not empty | required |
| `member` | list[str], not empty | required |
| `time_col` | str | "year" |
| `value_col` | str | "temp" |
| `sep` | str | "," |
| `reference_period` | tuple[int, int] | required |
| `offset` | float | required |
| `half_width` | float, above 0 | required |
| `smoothing` | str, not empty | required |
| `join` | "declared" or dict[str, list[str]] | required |

### `[[stats.warming_levels.periods]]`

A list of tables, each with these keys.

A calendar period of a warming level product. ``gmst_span`` is
the years the temperature is averaged over to pick a member's
level, and ``impact_span`` the years of the impacts. Both include
their first and last year. ``levels`` are the levels of this period
alone, since the levels members reach by mid century are not those
they reach by its end.

| key | type | default |
| --- | --- | --- |
| `gmst_span` | tuple[int, int] | required |
| `impact_span` | tuple[int, int] | required |
| `levels` | list[float], not empty | required |

### `[output]`

Required.

Where the results are written. ``stem`` names the statistics and
manifest files, so several runs can share one directory.
``write_reduced`` also writes the pooled window means, one row a
target, window and sample member, which `regroup` works on.
``write_leaves`` keeps every aggregated leaf with its years under
``leaves/``. It is off unless asked for, because the leaves take far
more disk than the statistics. ``leaves_stem`` names the leaves
manifest, and is ``stem`` unless set, so a product with other
windows can take its own stem and reduce the leaves of another.

A leaf is a parquet file at
``leaves/<level values>/<name>.aggregated.parquet``, with
``target_ordinal``, the id fields, its own dimensions, the value and
``weight_share``. A ratio's leaf holds its ``numerator`` and
``denominator`` after the share, with its rows whose denominator
sums to zero, so a ``[regroup]`` config can sum them. Its rows are
sorted by target and cut into row
groups of the same targets in every leaf, so a range of targets is
read from every leaf without the rest. ``leaves/targets.<hash>.parquet``
gives the ids of each ordinal in their own type, so an integer 1 and
a string "1" are different targets. A leaf's own dimension has to be
an integer, a float, a boolean or a plain string. Its footer names
what made it, and paths are recorded and never compared. The leaves
manifest is written with ``"complete": false`` before the first leaf
and again when every leaf has succeeded. A run that would write a
leaf another stem's manifest lists is refused, and ``write_reduced``
is refused under stage ``reduce``.

A store run is refused at a leaf whose value, or whose subtracted
variable, is NaN in every cell, and a file run at a leaf whose two
NetCDF files state different units. The leaves manifest then stays
incomplete and records the refusal and each leaf's outcome,
aggregated, refused, failed or not read. Under stage ``all`` the
statistics manifest is written as well, with the refusal and no
statistics. A reduce over such leaves says the run was refused, at
which leaf and why.

A leaf's record lists the targets it leaves out and counts, in
``n_without_basis``, those with no basis in any of its years. It
holds no share, since a share is taken over the years of a window,
and only the statistics know the windows. Where a leaves manifest
is written, the statistics manifest names it by its path, the hash
of its file and the hash of what it says, and keeps of each leaf
only what its own run knows, the rows its window
means came to and the peak memory of its worker, under
``leaf_runs``. A run that writes no leaves keeps each leaf's record
under ``leaves``. A run that subtracts NetCDF files lists in
both manifests, under ``units``, the units its leaves state, and a
run that compares no units writes no such key. Leaves are written
in format version 6 and versions 4 and 5 are read as well. Both
manifests list their leaves in the plan's order.

| key | type | default |
| --- | --- | --- |
| `dir` | str, not empty | required |
| `write_leaves` | bool | false |
| `leaves_stem` | str | not set |
| `stem` | str | "statistics" |
| `write_reduced` | bool | false |

### `[reduce]`

Can be left out.

| key | type | default |
| --- | --- | --- |
| `kind` | "pandas" | "pandas" |

### `[reduce.pandas]`

Can be left out.

Options of the pandas backend. ``memory_gb`` is the memory all
its workers may hold together, which the blocks are sized from, and
``targets_per_block`` declares their size instead. One of the two is
needed and neither has a default. ``n_workers`` defaults to
``run.n_workers``.

Blocks are sized from a planned number of bytes for each row kept,
and ``--dry-run`` prints them. The first block is measured, and the
manifest records the plan and the measurement under
``reduce.block_size``. On Linux a first block large enough to judge
that takes more than a quarter over its plan stops the run, with
nothing written. On macOS it is recorded and not judged. A declared
``targets_per_block`` is a whole number of the leaves' row groups,
warns, and is recorded and not judged. A budget too small for one
row group is found after the leaves are written, and a reduce then
takes them with a larger one. The statistics have the same bits
whatever the number of workers.

| key | type | default |
| --- | --- | --- |
| `memory_gb` | float, above 0 | not set |
| `targets_per_block` | int, at least 1 | not set |
| `n_workers` | int, at least 1 | not set |

### `[run]`

Can be left out.

``n_workers`` processes aggregate the leaves in waves, each wave on
new workers, since a worker's resident memory grows with the leaves
it has taken. A worker that dies stops the run, naming the leaves in
flight and saying how the workers ended.

| key | type | default |
| --- | --- | --- |
| `n_workers` | int, at least 1 | 1 |

## The delta config

`cilreg pipeline <config.toml>` reads it when it has a `[delta]` table.

The config of a delta run, read by `cilreg pipeline` when it has
a ``[delta]`` table. One run takes one pair of trees and one weights
table.

``[weights]`` is the montecarlo pipeline's, with the partial
coverage it accepts of its table under ``[weights.partial_coverage]``,
and is judged by the same code before any leaf is read. Its
``group_by`` groups the table's targets, as `DeltaWeightsRef` says.
``[[join]]`` and ``[[step]]`` are the montecarlo pipeline's, and
value each cell before the weights. A gradient passes only through a
step that scales every cell by a number that does not depend on the
cell, so a step has to multiply, or divide by a constant, at
"source". A join is made at "source" and has to hold a value for
every source and year the run takes, since a cell with no factor
has no value. A source the tables cannot value is named in
``[[sources.left_out]]`` with its reason.

| key | type | default |
| --- | --- | --- |
| `roots` | dict[str, str] | {} |

### `[delta]`

Required.

What only a gradient file has, by the names its variables go
under. ``gradient_col`` holds the gradients, coefficient by year by
region, ``covariance_col`` the coefficients' covariance, and
``stored_variance_col`` the variance the file itself formed from the
two, which a run only checks against. ``gradient_units_stated`` is
what ``gradient_col`` states of its units, False where it states
none, and a file that states anything else is refused.

| key | type | default |
| --- | --- | --- |
| `gradient_col` | str, not empty | required |
| `coefficient_dim` | str, not empty | required |
| `covariance_col` | str, not empty | required |
| `stored_variance_col` | str, not empty | required |
| `gradient_units_stated` | false or str | required |

### `[tree]`

Required.

The two trees of a delta run. ``levels`` and ``expect`` are
declared once and read by both, so the two cannot be declared apart,
and the leaves are every combination of the values. ``gradient`` is
the delta-method tree and ``central`` the tree of point estimates.
``central_from_coefficients`` takes the central value from the
gradient tree and the regression's coefficients in place of
``central``, and a config declares one of the two.

| key | type | default |
| --- | --- | --- |
| `levels` | list[str], not empty | required |
| `expect` | dict[str, list[str]] | required |

### `[tree.gradient]`

Required.

Where one of a delta run's two trees is. A leaf's file is at
``root/<v1>/.../<vN>/filename``, and ``subtract_filename`` names the
sibling whose values are taken off it.

| key | type | default |
| --- | --- | --- |
| `root` | str, not empty | required |
| `filename` | str, not empty | required |
| `subtract_filename` | str, not empty | not set |

### `[tree.central]`

Can be left out.

Where one of a delta run's two trees is. A leaf's file is at
``root/<v1>/.../<vN>/filename``, and ``subtract_filename`` names the
sibling whose values are taken off it.

| key | type | default |
| --- | --- | --- |
| `root` | str, not empty | required |
| `filename` | str, not empty | required |
| `subtract_filename` | str, not empty | not set |

### `[tree.central_from_coefficients]`

Can be left out.

The central value of each region and year taken from the
gradient tree alone, as the regression's coefficients times the
gradient, where no tree of point estimates is read. That holds only
where the response is linear in the coefficients, each coefficient
times a term in which no coefficient enters, which is a property of
the model and not of the files: ``response = "linear"`` declares it,
and ``response_source`` says in words where the declaration comes
from. ``csvv`` is the regression's file. Its ``gamma`` line is the
coefficients, and every gradient file has to hold its ``gammavcv`` as
float32 for its covariance, or the leaf is refused. Its sha256 is
recorded.

| key | type | default |
| --- | --- | --- |
| `csvv` | str, not empty | required |
| `response` | "linear" | required |
| `response_source` | str, not empty | required |

### `[data]`

Required.

What the files of the two trees hold. ``format``, ``region_dim``
and ``region_labels`` are of both trees. ``value_col`` is the point
estimate in the central tree's files. ``kind`` is "extensive" for a
total and "intensive" for a rate, and ``version`` the version of the
sources. ``kind = "ratio"`` divides a total by a total, both summed
to the target with the same weights, year by year: ``denominator_col``
names the [[join]] that holds each region's denominator, and the
leaf holds the mean over a window of each year's ratio, with the mean
of the target's denominator beside it. A window with a year whose
denominator sums to zero has no ratio there, and is left out for that
target. ``units_stated`` is what ``value_col`` states of its units,
False where it states none, and a file that states anything else is
refused. ``value_col`` and ``units_stated`` are of a central tree,
and a run that takes its central value from the coefficients reads
no such file and declares neither. ``units`` is what the values are.
It is recorded, and nothing is converted by it.

| key | type | default |
| --- | --- | --- |
| `format` | "netcdf" | required |
| `region_dim` | str, not empty | required |
| `region_labels` | str, not empty | required |
| `value_col` | str, not empty | not set |
| `kind` | "extensive" or "intensive" or "ratio" | required |
| `denominator_col` | str, not empty | not set |
| `version` | str, not empty | required |
| `units_stated` | false or str | not set |
| `units` | str, not empty | required |

### `[weights]`

Required.

The weights of a delta run, the montecarlo pipeline's.

A table built against targets that do not hold every source unit
whole records the units they hold in part, by the share of each
unit's own area that lies in the targets. Such a unit's weights sum
to one over that part, so its whole value goes to the targets it
meets. A run is refused on a table that records any, unless
``partial_coverage`` declares how many it accepts and how small a
share, and the table holds no more and none smaller.

``group_by`` names leading id fields of the table that its targets
are grouped by. A source's weight in a group is the sum of its weights
in the group's targets, and so is its raw weight, and the run
aggregates each source straight into the group: an ADM1 table
grouped by ``["GID_0"]`` gives countries. That is a montecarlo
regroup in another order, which sums a group's targets year by year
and a ratio's two sides apart: the targets' weighted sums add to the
weighted sum under the summed weights, for a value and for each
coefficient of a gradient alike. A delta leaf keeps no year, so a
group of a ratio cannot be formed from leaves. Only a per_source
table is grouped, whose weights sum to one over a source's targets
and still do over its groups, and the partial coverage it records
holds unchanged, since a source's share in all its targets together
is its share in all its groups.

| key | type | default |
| --- | --- | --- |
| `dir` | str, not empty | required |
| `stem` | str | "weights" |
| `weight` | str, not empty | required |
| `group_by` | list[str], not empty | not set |

### `[weights.partial_coverage]`

Can be left out.

The partial coverage a run accepts of its weights table.
``count`` is the most source units the table may record as partly
covered by its targets, and ``smallest`` the least share of its own
area any of them may have in them. A table with more such units, or
with one of a smaller share, is refused, so the declaration is of
the table that was looked at and another is met again.

| key | type | default |
| --- | --- | --- |
| `count` | int, at least 1 | required |
| `smallest` | float, at least 0, at most 1 | required |

### `[[join]]`

A list of tables, each with these keys.

One table joined onto each leaf's rows as the column ``name``.
``keys`` maps each key column of the table to a dimension of the
run, which is a leaf column, a tree level or the column of an
earlier join. Joins compose, so a table of region to country adds a
column that only a later join keys on. ``fixed`` holds a key column
of the table at one value. ``at`` has no default. At "file" a join
is made on each file before the histclim difference and is gone
after it. At "source" it is made on the difference before the
weights, where a row is a source region in a year. "target" is not
built yet.

A run row with no table row, or with a NaN value, is refused under
``on_missing = "error"`` and becomes NaN under "nan". Without weights
the regions are known only in the leaves, so each leaf refuses its
own. Before any leaf is read a table is refused if it holds
statistics, if a key repeats, if a value a use computes with is not
a number, if a key column holds another kind of value than its
dimension, or if a key column matches none of the run's values.
``path`` is a local file. The manifest records each table by its
hash, with the values that match nothing and the rows it lacked.

| key | type | default |
| --- | --- | --- |
| `name` | str, not empty | required |
| `path` | str, not empty | required |
| `format` | "parquet" or "csv" or "netcdf" | required |
| `value` | str, not empty | required |
| `keys` | dict[str, str], not empty | required |
| `fixed` | dict[str, str or int or float] | {} |
| `at` | "file" or "source" or "target" | required |
| `on_missing` | "error" or "nan" | "error" |

### `[join.reduce]`

Can be left out.

A reduction of a join's table over the columns ``over``, which are
gone from it after, by ``by``. Only "max" is built. A NaN among the
rows reduced leaves their value NaN.

| key | type | default |
| --- | --- | --- |
| `over` | list[str], not empty | required |
| `by` | "max" | required |

### `[[step]]`

A list of tables, each with these keys.

One step of the per-cell transform, on the value column. ``op`` and
``at`` have no default, and steps run in the order listed. At "file"
a step acts on a leaf and on its histclim sibling apart, before the
difference. At "source" it acts on the difference, before the
weights. "exp" takes no operand. "add", "multiply", "min" and "divide"
take a joined column ``by`` or a ``constant``. "divide" runs only at
"source". Dividing by a column is refused in a run with weights, which
divides totals with ``kind = "ratio"``, and dividing by a constant is
not, since it scales every cell alike. "recentre" subtracts the mean
over its ``window`` of years, which every group of a leaf has to hold
in full. A recentre's ``skip_zero`` names the ratio's denominator, and
a group whose denominator is zero in every row of the leaf, which
weighs nothing in its unit's ratio, then takes the value zero in
every row, which adds nothing to either sum of the ratio in any year,
and is not refused for lacking a year of the window. A unit no other
group weighs is left out as one whose denominator sums to zero. A
group that weighs something is recentred as before. A step that
names an operand its op does not take is refused, and a step reads
only a join made at its own point. The manifest records the steps,
the cells each "min" bounded and the groups each recentre spared
that lacked a year of the window.

| key | type | default |
| --- | --- | --- |
| `op` | "exp" or "add" or "multiply" or "min" or "divide" or "recentre" | required |
| `at` | "file" or "source" | required |
| `by` | str, not empty | not set |
| `constant` | float | not set |
| `window` | tuple[int, int] | not set |
| `skip_zero` | str, not empty | not set |

### `[sources]`

Can be left out.

The sources a run leaves out. Each is named, with its reason, and
a source with no value in a join that is not named here is
refused.

### `[[sources.left_out]]`

A list of tables, each with these keys.

A source the run leaves out, by its id, and the reason.

| key | type | default |
| --- | --- | --- |
| `id` | str, not empty | required |
| `why` | str, not empty | required |

### `[targets]`

Required.

How a target with no people is found and what happens to it.
``people`` names the join that counts a target's people over the
run's years. ``no_people`` is the policy, and "leave out" is the one
there is. ``no_people_by`` is the measure that decides. "weights"
is the weights table's own count behind the run's weight, its raw
column, summed over a target's rows, and "join" is the join named
in ``people``, summed over the run's years and taken to the target
by the weights. The two measures can disagree, and the manifest
holds what each finds whichever decides.

| key | type | default |
| --- | --- | --- |
| `people` | str, not empty | required |
| `no_people` | "leave out" | required |
| `no_people_by` | "weights" or "join" | required |

### `[stats]`

Required.

The statistics of the mixture over the climate models.
``sample_dims`` is the one level whose members are mixed, and it is
``model_weight_level``. The weights of the members mixed in a target
and window are rescaled to sum to one. ``windows`` are whole years,
both ends included, and every leaf has to hold every year of each.

``[stats.warming_levels]`` takes warming levels in place of calendar
windows, with the settings and code of the montecarlo pipeline's
(`WarmingLevelsConfig`): in each period a member, one series of the
temperature table, is at the level whose band holds its mean, and
the period's windows are its impact span for every member. The run's
windows are then the periods' impact spans, and ``stats.windows`` is
refused. ``sample_dims`` is the member, ``warming_levels.member``,
each column of it a tree level. At each level and period the
members there are mixed counting alike, so model weights are
refused, as in a montecarlo run. ``model_dims`` names the member's
columns that make a model: the statistics give ``n_members``, the
members mixed, and ``n_models``, the distinct models among them.

| key | type | default |
| --- | --- | --- |
| `sample_dims` | list[str], not empty | required |
| `time_col` | str, not empty | required |
| `windows` | list[tuple[int, int]], not empty | not set |
| `include_mean` | bool | required |
| `quantiles` | list[float], not empty | required |
| `model_weights` | str, not empty | not set |
| `model_weight_level` | str, not empty | not set |
| `model_weight_names` | dict[str, str] | {} |
| `model_dims` | list[str], not empty | not set |

### `[stats.warming_levels]`

Can be left out.

Warming levels in place of calendar windows.

``gmst`` is the temperature table and ``member`` its columns that
name a series, each of them also a tree level. Nothing that decides
a level has a default. ``reference_period`` and ``offset`` go
together, since the offset is the warming up to that period.
``smoothing`` says in words how the series in the table was
smoothed, and "unknown" is an answer. ``join`` names the members
that join, "declared" for every member the tree declares, or a table
of member columns to the values that join. A member of the tree
that does not join is pooled at no level, and the record lists it.

Each period gives its own ``levels``. A level's band holds a mean
from ``half_width`` below it, included, to ``half_width`` above it,
left out, so bands that touch share no mean, and a config whose
bands overlap in a period is refused when it is read. Bands are
taken as written in decimal, so 1.1 and 1.3 at half_width 0.1
touch. For each
period and level the record counts the members and the distinct
models among them, a model being the values of ``stats.model_dims``,
which have to be member columns, and it counts the members in no
band of the period.

A leaf is pooled under the level its member has in a period, and
left out of the periods where it has none. The statistics gain a
``warming_level`` column beside ``window``, and their counts add
``n_bin_members``, the series of the table behind a statistic. A
level nobody reaches in a period has no row, and the manifest gives
it a zero. Statistics come from the leaf files under every stage.
"per_year" is refused, and so are ``stats.windows`` and
``stats.model_weights``, since members at a level count equally. A
member of the tree with no row in the table is refused before any
leaf is read, and so is a leaf without a year of an impact span, as
a row or as a value. The manifest holds the whole record under
``warming_levels``.

| key | type | default |
| --- | --- | --- |
| `gmst` | str, not empty | required |
| `member` | list[str], not empty | required |
| `time_col` | str | "year" |
| `value_col` | str | "temp" |
| `sep` | str | "," |
| `reference_period` | tuple[int, int] | required |
| `offset` | float | required |
| `half_width` | float, above 0 | required |
| `smoothing` | str, not empty | required |
| `join` | "declared" or dict[str, list[str]] | required |

### `[[stats.warming_levels.periods]]`

A list of tables, each with these keys.

A calendar period of a warming level product. ``gmst_span`` is
the years the temperature is averaged over to pick a member's
level, and ``impact_span`` the years of the impacts. Both include
their first and last year. ``levels`` are the levels of this period
alone, since the levels members reach by mid century are not those
they reach by its end.

| key | type | default |
| --- | --- | --- |
| `gmst_span` | tuple[int, int] | required |
| `impact_span` | tuple[int, int] | required |
| `levels` | list[float], not empty | required |

### `[policies]`

Can be left out.

What a delta run does with a source that cannot take part in the
weights. Each key is "error" or "skip". "error" refuses the run in
its plan, naming the sources, and "skip" leaves them out and lists
them in the manifest. ``on_unmatched`` is for a region of the leaves
that is no source of the weights, whose value reaches no target.
``on_absent_from_data`` is for a source of the weights that the
leaves do not hold, whose targets lose what the weights gave them.

A source whose weights are all zero or NaN has no key here. In a
rate it has no say, as a region with no people has none in a mean
over people, and the manifest lists it. In a total its value
reaches no target, so the plan refuses it until the config names it
in ``[[sources.left_out]]`` with its reason.

| key | type | default |
| --- | --- | --- |
| `on_unmatched` | "error" or "skip" | "error" |
| `on_absent_from_data` | "error" or "skip" | "error" |

### `[output]`

Required.

Where a delta run or a total writes, and the name its files
take.

| key | type | default |
| --- | --- | --- |
| `dir` | str, not empty | required |
| `stem` | str, not empty | required |

### `[run]`

Can be left out.

``n_workers`` processes aggregate the leaves in waves, each wave on
new workers, since a worker's resident memory grows with the leaves
it has taken. A worker that dies stops the run, naming the leaves in
flight and saying how the workers ended.

| key | type | default |
| --- | --- | --- |
| `n_workers` | int, at least 1 | 1 |

## The delta total config

`cilreg pipeline <config.toml>` reads it when it has a `[total]` table.

The config of a total over two delta runs, read by `cilreg
pipeline` when it has a ``[total]`` table. A total aggregates
nothing. It reads the leaves the two runs wrote and is refused
where the runs differ in their levels, their models and scenarios,
their windows, their kind of value or their weights table, or where
a model's two leaves keep other targets.

| key | type | default |
| --- | --- | --- |
| `roots` | dict[str, str] | {} |

### `[total]`

Required.

The runs a total sums, each by the path of its leaves manifest,
and what the sum rests on. ``cross_covariance`` is the covariance
between the two runs' coefficients, and "zero" is the one value
there is, since the variances of the two add only then. No leaf
holds that covariance, so it is declared and not read, and
``cross_covariance_source`` says in words where the declaration
comes from. Both are recorded.

| key | type | default |
| --- | --- | --- |
| `runs` | list[str] | required |
| `cross_covariance` | "zero" | required |
| `cross_covariance_source` | str, not empty | required |

### `[stats]`

Required.

The statistics of a total's mixture over the climate models,
with the keys a delta run's ``[stats]`` has for its reduce, and
``[stats.warming_levels]`` and ``model_dims`` as a run's, the
windows of the two runs being the periods' impact spans.

| key | type | default |
| --- | --- | --- |
| `include_mean` | bool | required |
| `quantiles` | list[float], not empty | required |
| `model_weights` | str, not empty | not set |
| `model_weight_level` | str, not empty | not set |
| `model_weight_names` | dict[str, str] | {} |
| `model_dims` | list[str], not empty | not set |

### `[stats.warming_levels]`

Can be left out.

Warming levels in place of calendar windows.

``gmst`` is the temperature table and ``member`` its columns that
name a series, each of them also a tree level. Nothing that decides
a level has a default. ``reference_period`` and ``offset`` go
together, since the offset is the warming up to that period.
``smoothing`` says in words how the series in the table was
smoothed, and "unknown" is an answer. ``join`` names the members
that join, "declared" for every member the tree declares, or a table
of member columns to the values that join. A member of the tree
that does not join is pooled at no level, and the record lists it.

Each period gives its own ``levels``. A level's band holds a mean
from ``half_width`` below it, included, to ``half_width`` above it,
left out, so bands that touch share no mean, and a config whose
bands overlap in a period is refused when it is read. Bands are
taken as written in decimal, so 1.1 and 1.3 at half_width 0.1
touch. For each
period and level the record counts the members and the distinct
models among them, a model being the values of ``stats.model_dims``,
which have to be member columns, and it counts the members in no
band of the period.

A leaf is pooled under the level its member has in a period, and
left out of the periods where it has none. The statistics gain a
``warming_level`` column beside ``window``, and their counts add
``n_bin_members``, the series of the table behind a statistic. A
level nobody reaches in a period has no row, and the manifest gives
it a zero. Statistics come from the leaf files under every stage.
"per_year" is refused, and so are ``stats.windows`` and
``stats.model_weights``, since members at a level count equally. A
member of the tree with no row in the table is refused before any
leaf is read, and so is a leaf without a year of an impact span, as
a row or as a value. The manifest holds the whole record under
``warming_levels``.

| key | type | default |
| --- | --- | --- |
| `gmst` | str, not empty | required |
| `member` | list[str], not empty | required |
| `time_col` | str | "year" |
| `value_col` | str | "temp" |
| `sep` | str | "," |
| `reference_period` | tuple[int, int] | required |
| `offset` | float | required |
| `half_width` | float, above 0 | required |
| `smoothing` | str, not empty | required |
| `join` | "declared" or dict[str, list[str]] | required |

### `[[stats.warming_levels.periods]]`

A list of tables, each with these keys.

A calendar period of a warming level product. ``gmst_span`` is
the years the temperature is averaged over to pick a member's
level, and ``impact_span`` the years of the impacts. Both include
their first and last year. ``levels`` are the levels of this period
alone, since the levels members reach by mid century are not those
they reach by its end.

| key | type | default |
| --- | --- | --- |
| `gmst_span` | tuple[int, int] | required |
| `impact_span` | tuple[int, int] | required |
| `levels` | list[float], not empty | required |

### `[output]`

Required.

Where a delta run or a total writes, and the name its files
take.

| key | type | default |
| --- | --- | --- |
| `dir` | str, not empty | required |
| `stem` | str, not empty | required |
