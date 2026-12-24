# Changelog

## Unreleased

- The dry run of a total at warming levels gives, for each period, how many members are at each level, read from the temperature table as the total reads it, and refuses what the total refuses before it reads a leaf: a level of `[stats.warming_levels] member` that is not one of the runs' levels, and a member with no row in the table. In 0.8.5 it stopped with KeyError, as it read the model weights' level, which a total at warming levels has none of.

## v0.8.5

- A delta run can group its weights table's targets by leading id fields, by `[weights] group_by`, as `["GID_0"]` groups an ADM1 table's targets into countries. A source's weight in a group is the sum of its weights in the group's targets, and so is its raw weight, and the run aggregates each source straight into the group, year by year, the gradient with the value. That is a montecarlo regroup in another order, which sums a group's targets year by year and a ratio's two sides apart. A delta leaf keeps window means alone, so a group of a ratio cannot be formed from leaves. Only a per_source table is grouped, and `group_by` has to be a leading run of the table's id fields, and fewer of them. The partial coverage the table records holds unchanged. The leaves manifest records `group_by` under `weights` only where the config declares it, so a run without it writes the manifests it wrote. A reduce is refused where its config and its leaves group differently, and a total where its two runs do.
- A delta run can take warming levels in place of calendar windows, by `[stats.warming_levels]`, with the montecarlo pipeline's settings and code: in each period a member, one series of the temperature table such as a model under a scenario, is at the level whose band holds its mean, and the period's window is its impact span for every member. The run's windows are then the periods' impact spans, so its leaves are those of a run of calendar windows over them, and `stats.windows` is refused. `sample_dims` is the member, each of its columns a tree level, and at each level and period the members there form the mixture counting alike, so model weights are refused, as in a montecarlo run. `stats.model_dims` names the member's columns that make a model. The statistics carry `warming_level` before `window`, which names the period, and `n_members`, the members mixed, before `n_models`, the distinct models among them. A level nobody reaches has no row. The plan reads every member's level before any leaf and refuses a member with no row in the table. The statistics manifest holds the record of the levels under `warming_levels` in place of `model_weights`. A total of two runs takes `[stats.warming_levels]` too, and adds each member's means and variances before it mixes them so. A run or a total of calendar windows writes what it wrote.
- A montecarlo run, its reduce and a regroup take a declared unit of the table's value, `data.units` in a run's config and `regroup.units` in a regroup's, as a delta run does. The files' own units are recorded as they state them, under `units`, and they are the input's, which need not be the table's: a share of GDP taken from files of dollars states dollars. The leaves manifest and the statistics manifest hold the declaration under `declared_units`, beside them. The declaration decides nothing a leaf holds, so it is no part of the aggregation's identity, and a reduce or a regroup may declare the units of leaves aggregated without one; where it declares none, the statistics manifest holds the units the leaves were aggregated under. A reduce or a regroup that declares other units than its leaves is refused. A run that declares none writes what it wrote, and no table changes.

## v0.8.4

- A delta run declares the partial coverage it accepts of its weights table under `[weights.partial_coverage]`, as a Monte Carlo run does, and the same code judges it: the plan refuses the run before any leaf is read on a table that records source units its targets hold in part where the config declares none, fewer, or a larger smallest share. Before this a delta run on such a table, as on every GADM 4.1 table, was refused at its first leaf, by `apply_weights`, and no config could take it. The leaves manifest holds the declaration under `weights` and the statistics manifest under `partial_coverage_accepted`, only where the config declares one, so a run that declares none writes the manifests it wrote. A reduce is refused where its config and its leaves differ in the declaration.
- A delta run can take its central value from the coefficients in place of a tree of point estimates, by `[tree.central_from_coefficients]` in place of `[tree.central]`: each region's central value is the regression's coefficients, the `gamma` line of the csvv it names, times the region's gradient, which holds only where the response is linear in the coefficients. The config declares that as `response = "linear"`, with `response_source` saying where the declaration comes from. The plan refuses a leaf whose gradient files do not hold the csvv's `gammavcv` as float32 or hold another number of coefficients, and a csvv that gives no finite coefficients, before any leaf is read. Such a run declares no `data.value_col` or `data.units_stated`, which are of a central tree's files. Its leaves manifest records the declaration under `trees` and the csvv's sha256 under `csvv`, and a total copies the declaration and not the csvv's path. A run with a central tree writes what it wrote.
- A delta run takes a ratio, as a share of GDP is: `data.kind = "ratio"`, with `data.denominator_col` naming the `[[join]]` that holds each region's denominator, which has to hold a value for every region and year the run takes. Year by year a target's ratio is its regions' valued numerators summed over their denominators summed, with the same weights, and its gradient the summed gradient over the same denominator. A window's share and gradient are the means of those over its years, its weight share is the least of its years', and its row holds the mean of the target's denominator beside them and no numerator. A window with a year whose denominator sums to zero has no ratio there and is left out for that target, as a window held in part is, and the leaves manifest lists each under `short_windows` with the years that have one. The weights are applied once a window, over its years stacked: `apply_weights` once with the year as a dimension and `aggregate_gradient` once over its years and components, which have to give each year's numerator and denominator one sum. A source with no weight is refused in a ratio as in a total. A reduce is refused where two models give a row another denominator, and a total where the two runs' denominators differ, by the join's name, keys, fixed values, value column and table, or row by row. A total and a rate take the path they took.
- A model weights table is refused where a row whose weight is not zero is taken by none of the members whose leaves a run takes: by a reduce, a delta run and its total, a regroup and a combination, before any leaf is read. A model declared in `tree.expect` whose every leaf `tree.exclude` leaves out takes no row. The members' weights are rescaled to sum to one, so such a row's weight was spread over them in silence, as an rcp45 run given the rcp85 table under its row names spread `gfdl-esm2g_06`'s 0.04. A row of weight zero that no member takes passes, as agriculture's `access1-0*` does. A regroup that takes fewer models than its table weights is refused the same way. `ModelWeights.check_whole` makes the check, and `check` is as it was.
- A delta run's and a total's statistics manifest record the model weights through `ModelWeights.record`, as a Monte Carlo manifest does: each member's row, weight and number of leaves, and every row no member took under `unmatched_rows`, beside `rescaled`. Their `rows` is gone.

## v0.8.3

- A recentre can take `skip_zero`, which spares a region whose ratio denominator is zero in every row from being refused for a missing year of the window.
- A window mean is never taken over fewer years than its window. A member covering a window only in part at a unit is left out of that unit's statistics there, and `n_members` counts the members taken.
- The tag v0.8.2 was put on a commit that declared 0.8.1, so a manifest written under it would have named 0.8.1. The tag is deleted, and no release takes the number 0.8.2.

## v0.8.1

- A reduce takes the leaves of an aggregation whose steps hold a window, as a recentre's does. It refused them as leaves of other steps: it compared the leaves' record of the steps, where the window was written as JSON and read back as a list, with the config's, where the window is a tuple. The config's side is now taken in the form the manifest holds. No statistic, record or digest changes: the manifests wrote the identity as JSON already, and `canonical_digest` writes a tuple and a list alike.

## v0.8.0

- A store may hold the level that picks it as a dimension of one value, as a store of one batch holds a dimension `batch` of length one. `data.level_coords` names its coordinate, whose one value has to be the level's, and a leaf takes the dimension at its one position. Such a store was refused whatever its config declared.
- `data.add_col` names a variable of the same store that is added to the value, cell for cell, before a step at "file" and before `data.subtract_col` is taken off, as a store's costs are added to its deaths. It has to have the value's dimensions and unit, a cell either has no value in has none, and the leaves' identity and the store's record name it.
- A pipeline config declares the partial coverage it accepts of its weights table under `[weights.partial_coverage]`, as the most source units the table may record as held in part by its targets, `count`, and the least share of its own area any of them may have in them, `smallest`. A run on a table that records such units is refused before any leaf is read unless the config declares them, and where the table holds more or a smaller share than declared. Before this no config could take such a table, since only `apply_weights` had the argument. The manifests record what was accepted under `partial_coverage_accepted`.

## v0.7.0

- A weights config leaves source units out by name with `drop` under `[source]`. The table is the one a source without them gives, and the manifest names each under `dropped_source_units` with the weights it would have had, every region whose other weights moved with how far, and every region left with no unit. Under "per_source" no other weight moves, and under "per_destination" those of the regions the unit lay in do. A config that sets no `drop` gives the table and the config hash it gave.
- A regroup config takes `[stats.warming_levels]`, which it refused. A leaf's groups are taken year by year, then their mean over a period, and the leaves are pooled by the level their member has in it, through the code a reduce uses. The statistics hold `warming_level` and `n_bin_members`, and the manifest the record of the levels under `warming_levels` and the table's hash in what made the statistics.
- A regroup config takes fewer leaves than its run aggregated, with `expect` and `exclude` under `[regroup]`, by the rule `[tree]` gives a reduce and through the same code. Its statistics then hold `n_members`, a model weight is asked only of the models taken, and the leaves taken are part of the regroup's `digest`. A regroup that declares neither takes every leaf, and its `digest` is what it was.
- A weights manifest and a target layers manifest say, under `environment`, the machine, its system and its processor, GEOS, PROJ, and the GDAL of each of pyogrio and rasterio, and a target layers manifest names its Python. `compare_manifests` treats `environment` as a machine field.
- `prepare_target_layers` names every file behind its source under `source_set`, a shapefile's `.shp`, `.shx`, `.dbf`, `.prj` and `.cpg` each by its size and sha256 or as absent, with the other files of the same stem under `source_not_read`. It takes the record before it reads the source, and is refused if a file has another size after the read or a file has come to lie beside it.
- `prepare_target_layers` reads the layer of a GeoPackage that `layer` names and records it under `source_layer` with the features it holds. A GeoPackage with a `-wal`, `-shm` or `-journal` beside it is refused, since its bytes are then not what a reader reads.
  A call that reads a GeoPackage has to name its layer.
- A weights manifest names every file behind its regions and its source units under `input_sets`, where it held one checksum for each, so a shapefile's `.dbf`, which holds its keys, is recorded.
- Between two tags the declared version is the last release, and the commit that is tagged raises it. Before this, the v0.6.0 tag and the commits after it declared 0.5.0, so a manifest they wrote names 0.5.0.
- The suite fails where the declared version is below the newest tag the commit can reach, is not the newest release heading of this file, or is not the tag on the commit itself.
- `compare_manifests` leaves out the hash and the size of a document's file where the hash of what the document says stands beside them, and across machines the `leaves_manifest_sha256` of a statistics manifest.
- A combined and a regrouped run's identity is made of the hash of what each leaves manifest says, where it was made of the hash of the file, which moved with the number of processes the leaves were aggregated with.
  `combine.digest`, `regroup.digest` and the `statistics_digest` of such a run differ from those written before over the same leaves.
- A document that names another records the hash of what it says beside the hash of its file, as `leaves_manifest_content_sha256` in a statistics manifest and in each input of a combined or regrouped run, and as `content_sha256` in a delta run's and a total's record of a leaves manifest, and `leaves.content_sha256` gives it.
- A document's `roots` is a machine field, so `compare_manifests` leaves it out across machines and shows both sides, and `judged` gives what it judges of one manifest.
- `compare_manifests` leaves out the seconds each leaf of a delta run took, under `seconds`.
- A delta run's leaves manifest and statistics and a total's statistics name their roots under `roots`, and every file the run read by a root's name and the part below it, in format 2, and a reduce and a total still read leaves by a manifest of format 1.
  From format 2 a reader of `trees.*.root`, `weights.dir`, a join's `path`, a leaf's `sources`, `model_weights.path`, a total's `runs[*].leaves_manifest` or the `run` of a variance raised to zero finds the new form, and a total's `runs[*].trees` hold no `root`.
- A combined and a regrouped run's manifests name their roots under `roots`, and each leaves manifest and table of model weights they read by a root's name and the part below it.
  From version 3 a reader of an input's `leaves_manifest`, of `regroup.leaves_manifest` or of `model_weights` finds the new form.
- A statistics manifest lists its leaves in the plan's order, where it listed them in the order they finished.
- A reduce's notes name a path by its root's name and the part below it, and weights or a tree at the same place under another root's name are not noted.
- The leaf writer refuses a footer given a path from the root of the disk, since a footer has no table of roots.
- A leaf file's footer names the files it was read from by a root's name and the part below it, in leaf format version 6, and versions 4 and 5 are still read, so no leaf written before has to be written again.
- A leaves manifest and a statistics manifest name their roots once, under `roots`, and name every file the run read by a root's name and the part below it, and the leaves manifest by its path from the statistics manifest's folder.
  From version 3 of both manifests a reader of `paths`, a leaf's `sources` or `path`, a join's `path`, `model_weights`, `warming_levels.path` or `leaves_manifest` finds the new form, and a reduce's manifest holds no `paths` and no join's `path`.
- A config says where the machine keeps what a run reads in a `[roots]` table of names and absolute paths, and is refused where a rooted path it names lies under none of them, where two roots lie one inside the other, or where a root is not an absolute path. The paths a config gives relative have a root of their own, `config`, the folder that holds them and the config file.
  A config of a pipeline, a combine, a regroup, a delta run or a total that names a rooted path has to declare `[roots]`.
- A config with a `[total]` table sums two delta runs from the leaves each wrote: model by model the central values add and the variances add, and the models are mixed as a run's are. It is refused unless it declares the covariance between the two runs' coefficients zero and names where that comes from, or over two runs that differ. Its manifest says, run by run, which variances were given as zero.
- `delta_method` gives a standard deviation of zero for a variance a rounding below zero, where it gave NaN, with a warning that counts them, and raises for one further below.
- `cilreg pipeline` on a delta config mixes the models of each scenario and writes the mean and the quantiles of a mixture of normals, one a model, each with its leaf's central value and the variance g V g' of its gradient at the target. `--stage reduce` mixes leaves written before. A variance that comes out a rounding below zero is given as zero, and the manifest lists the targets and windows it happened in with the models of each.
- `read_gradient_leaf` reads a gradient over its three dimensions by name, in any order, and gives NaN for a value the file marks as missing, where it gave the number the file fills with.
- `cilreg pipeline --stage aggregate` on a delta config takes each leaf to its targets and writes, for each target and window, the central value `apply_weights` gives and a gradient valued before the weights. A leaf is refused where `aggregate_gradient` and `apply_weights` give its central value two sums, or where G V G' of a gradient file is further from the variance the file stores than four float32 roundings of |g| |V| |g|, the form with every term taken as positive. That replaces a relative tolerance of 1e-4 and is the tighter of the two: where no term cancels, four roundings are 2.4e-7 of the variance, some 400 times less, and it allows more only where the terms cancel and the variance is no scale for the difference.
- A config with a `[delta]` table declares a run over leaves that hold gradients and their covariance, and `cilreg pipeline --dry-run` on it says what the run would be refused for.
- `aggregate_gradient` returns no row for a target none of whose weight rows has a weight, as `apply_weights` leaves it out, and a weight row whose share is NaN or zero takes nothing to its target.
  A caller that read such a target's row of zeros, or of NaN, now finds no row for it.
- A `[[step]]` with `op = "divide"` takes a `constant` as well as a joined column, and dividing by a constant is allowed in a run with weights.
- A run reads its weights table and manifest once each and records the hash of the bytes it parsed. Weights that "changed while it was being loaded" can no longer be refused, since no second read is left for a change to fall between.
- A dry run of stage "all" or "aggregate" plans the reduce's blocks from a leaf it aggregates and writes nothing of, and at stage "all" refuses a plan the reduce would refuse, in the time of one leaf rather than after the aggregate.
- `--read-every-leaf` plans a dry run's blocks from the structure of every leaf, and a regroup's dry run given `--leaves-from` and the pipeline config that writes its leaves plans the regroup before they are written.
- A reduce's plan says what its largest row group needs of the memory a worker has.
- A file run refuses to subtract two files whose units differ, and records the units of its values in both manifests.
- `WeightsArtifact.load` refuses a weights table whose sha256 is not the one its manifest records.
  Every weights folder `examples/montecarlo/runs/build_crop_weights.py` wrote records no sha256 and has to be built again. The leaves aggregated with one of them have to be aggregated again.
- A reduce refuses a leaf file whose footer names a different leaf.
- Every manifest says its version under `manifest_version` and names each file it describes by its size and sha256, a weights write to gs:// as a local one does, and a statistics manifest says what made its leaves under `aggregation`, what made its statistics under `statistics_identity` with one hash `statistics_digest`, and which targets were measured by their weights.
  A reader of `reduced`, or of a leaf's `output` in a run without weights, finds the file under `file`, relative to the manifest's folder, and a combine refuses leaves written before this, which have to be aggregated again.
- `apply_weights` names the targets of its output measured by their weights, whose rows carry no basis, in `TargetReport.by_weight`, and `regroup` names the groups it measures so in its frame's attrs under 'measured_by_weights' and in a warning, as a regroup's dry run does.
- A leaf's identity holds `stats.time_col`, and `[data] level_coords`, `axis_values` and `dropped_labels` where a run sets them, so a reduce whose config gives another value of one is refused by name.
  Leaves aggregated before are refused by a reduce and have to be written again with stage `aggregate`.
- A store run is refused at a declared member that is NaN in every cell, or whose subtracted variable is, and records the refusal and each leaf's outcome in its manifests, and a reduce over its leaves says the run was refused, at which leaf and why, where it said the run did not finish.
- New: `[data] format = "zarr"` reads each leaf as a selection in the zarr store `[tree] store` names, with the variable `[data] subtract_col` names taken off it, and the dry run refuses from each store's own metadata what it can before any leaf is read, with each store recorded in both manifests.
- `open_gdpcir_daily` names the `zarr` extra when xarray or zarr cannot be imported.
- New: `[data] dropped_labels` names the coordinates of a NetCDF leaf that lie along the region or the time, one label a region or a year, and leaves them out, and with `[data] axis_values` set a label it does not name is refused with this key named.
- New: `[data] axis_values` names each other axis of a NetCDF leaf, one that is not a tree level, the region or the time, with the value every leaf holds on it, refusing a leaf that holds another value or more than one and an axis it does not name, and leaves those axes out.
- A warming level's band holds a mean from `half_width` below the level, included, to `half_width` above it, left out, with its ends worked out from the level and `half_width` as written in decimal, so 1.1 and 1.3 at 0.1 touch, where it held both ends and gave a mean on an end two bands share to the level declared first, and the record says so in `band` in place of `tie`.
- Each `[[stats.warming_levels.periods]]`, and each `Period`, gives its own `levels`, and a config whose bands overlap in a period is refused when it is read rather than once the temperature table is.
  A config with `levels` under `[stats.warming_levels]` is refused and has to give them in each period, and `assign_warming_levels` takes none.
- The warming levels record counts the distinct models at each level of a period in `n_models`, beside its members, and the members in no band of a period in `n_in_no_band`, where it listed them in `unassigned` and `in_no_bin`, and `WarmingLevels.record` takes `model_cols`, the member columns that name a model.
  A config with warming levels whose `stats.model_dims` names a column that is not in `stats.warming_levels.member` is refused, and a reader of `unassigned` or `in_no_bin` finds a member in no band by its `warming_level`, which is null there.
- A leaf's record counts its targets with no basis in any year, in leaf format version 5, where it listed each target below a share of 1 with its share, and version 4 leaves are still read.
- Where a run writes a leaves manifest, its statistics manifest names it by path and hash and keeps of each leaf only `leaf_runs`, in place of a copy of every leaf's record.
  A reader of a statistics manifest's `leaves` reads them from the leaves manifest it names.
- New: `[data] level_coords` names the NetCDF coordinate that holds each tree level, checks it against the leaf's level as text, refusing the file where they differ, and leaves it out, so a NetCDF tree that carries its levels as coordinates runs from a config.
- New: a weight reads a table of one value per source unit with `[weights.unit_table]`, in polygon mode, split over a unit's pieces by covered area, with a unit the table has no row or no value for refused or marked "missing" as `on_missing` declares, and the table's hash and the units it lacks in the manifest.
- An extensive `regroup` measures a group none of whose targets has any basis by their weights, as `apply_weights` measures such a target, where its share was NaN, and `target_basis` gives each target's summed weights in a column 'weights'.
  A basis frame made without `target_basis` needs a 'weights' column where an extensive group has no basis.
- An intensive `regroup` refuses a group none of whose targets has any basis, where it gave NaN, since a target's share of the fallback basis is in neither the raw column nor the per-destination weights.
  A run whose intensive regroup gave such a group NaN stops, and has to take that group from a run of the tree straight to its level.
- New: a config with `[regroup]` takes a run's countries from its states' leaves, year by year, so a country's ratio is the sum of its numerators over the sum of its denominators.
- A ratio's leaves keep its numerator and denominator after `weight_share`, and its rows whose denominator sums to zero, in leaf format version 4.
  Leaves written in leaf format version 3 are refused and have to be written again with stage `aggregate`.
- New: `apply_weights` gives a ratio's numerator and denominator for each row in `AppliedResult.parts`.
- A leaf with no row for a year of one of its windows is refused by name, at stage `all`, at stage `reduce` before a block is read and in a combination, where its window was taken over the years it held.
  A run over leaves that stop inside a window has to narrow the window or write the leaves again.
- A pipeline run's `weight_share` is the smallest share of the members behind each statistic, in its window and kept levels, where it was the smallest any pooled leaf gave the target over all its years, so shares change when a run is made again and only rise, a statistic no member is behind has none, and the manifest's partial targets are taken from those shares.
- Leaves hold `weight_share` beside the value, in leaf format version 3, and the block plan counts it as one more column.
  Leaves written in leaf format version 2 are refused and have to be written again with stage `aggregate`.
- `combine` takes a `weight_share` column as a share rather than as part of the key, and a combined row carries the smallest of its frames' shares.
- `regroup` reads the `weight_share` a reduced frame carries rather than grouping by it, and an extensive regroup takes an optional `basis`, with which its share is the basis behind its total and without which it is the smallest of its targets' shares.

## v0.6.0

- `regroup` gives NaN for an extensive group in a window and member where one of its targets has no value, so a country made from a reduced frame that holds a NaN changes when made again.
- New: an intensive `regroup` writes `weight_share`, the share of each group's basis its mean rests on, exactly 1 for a complete group.
- `window_means`, `pooled_statistics` and `summarize_samples` take a `weight_share` column as a share rather than as part of the group key, and give each value the smallest share of what it was taken over, so statistics taken of a frame that holds the column change when taken again.
- The mass balance sums both sides in float64, so a leaf read as float32, as a NetCDF leaf without a histclim difference is, is no longer failed by the rounding of its own total.
- New: a config with `[combine]` sums extensive runs, or takes one run from another, member by member, target and year before the statistics, and records each input by the hash of its leaves manifest. Warming levels are not built for it yet.
- A ratio's row whose denominator sums to zero is left out of the output, where it was a NaN row, and a target with no other row is listed as left out for "zero denominator".
- A weighted statistic of a group in which no member has a value is NaN, as an unweighted one is, and a group whose members with a value all weigh zero is refused by that name.
- New: a `[[step]]` transforms each cell's value in the leaf pass by `exp`, `add`, `multiply`, `min`, `divide` or `recentre`, at `"file"` on each file before the histclim difference or at `"source"` after it.
- New: a `[[join]]` can be made at `"file"` and can reduce its table over named columns by their maximum before it joins.
- `data.factor_cols` is replaced by a `[[step]]` with `op = "multiply"`, and a config that names it is refused with that step.
- A ratio sums its numerator and its denominator over the same sources, those with both, so a file already made from sources missing one side has to be made again.
- A join that feeds a ratio may declare `on_missing = "nan"`, and a row it lacks takes its source out of both sums and shows in `weight_share`.
- Each process of a pipeline run sets the threads Arrow's readers take to its share of the CPUs the job was allotted and records them, so a run's memory no longer follows the shell it was submitted from.
- New: a `[[join]]` adds a column from a table to each leaf's rows, which `data.denominator_col`, a step or a later join's keys name.
- A ratio can be taken of a histclim difference when its denominator is joined from a table.
- A pipeline config that needs an extra the environment does not have is refused before the tree is walked, by the dry run as well.
- The pipeline logs the source units its leaves skip and the targets they leave out or rest on part of once for the run instead of once a leaf.
- The example SLURM jobs and the cluster setup script purge the loaded modules before they load their own.
- Statistics are refused as a leaf, as a histclim file and as the input of `apply_weights` or `regroup`.
  A `quantile` column or a column named for a quantile or a mean, such as `q05` or `tas_mean`, counts as statistics and has to be renamed first.
- Every statistics file has a `plain_median` column, true where `lower_step` took an ordinary median at the 50th percentile because every member counts the same.
  A reader that takes the columns by position has to take them by name.
- Statistics whose quantiles are out of order are refused and never written.
- The reduce measures the memory of each worker's first block from VmHWM on Linux and records every block in its manifest.
- Leaf files keep integer target ids as integers instead of refusing them.
  Leaves and target tables written in leaf format version 1 are refused and have to be written again.
- A weights config has to state `normalization`, `weights[].fallback`, `weights[].kind`, `backend.coverage`, `on_invalid_geometry`, `grid.offset`, `grid.lon_convention` and a BigQuery weight's `weights[].column` because none of them has a default now.
  Weights made before have to be regenerated and a call to a library function that takes a normalization has to pass it.
- A worker that dies stops the aggregate stage at once and names the leaves it held.
- `window_means`, the labelling of a leaf in the pipeline and the quantiles of `lower_step` take less time and give the same results.
- On Linux a reduce is refused when its first block takes more than 1.25 times the memory it was planned at.
- New: `[reduce.pandas] targets_per_block` sets the size of a block in place of `memory_gb`.
- A histclim file with rows its leaf does not have is refused.
- A region left out for an invalid geometry is listed as skipped instead of repaired.
  A reader of the manifest has to read it under `skipped_invalid_geometry_regions`.
- A `gs://` regions path passes the input check and its bytes are hashed into the manifest.
- `aggregate_gradient` takes `weight` with no default and finds the regions in the weight file's source key column.
- The memory the pipeline logs counts pages of the size the machine reports.
- A model takes the row of its own name in a model weights table or the row declared for it and a table that names a model twice is refused.
  The published SMME tables need their rows declared as `examples/model_weights/` does.
- A model at weight zero is left out of every quantile as it was left out of the mean.
- `UnweightedModelWeightsWarning` is given when `model_dims` names the climate model and no weights are set.
- No setting of one cluster or one cloud account has a default.
  A config for SLURM or BigQuery has to state its queue, cores, memory, walltime, project and dataset.
- The BigQuery backend refuses a grid with the edge offset.
- New: `read_model_weights` reads a climate model weights table and `fetch_model_weights(rcp)` gives the published one from its Zenodo record.
- New: `regroup` takes a reduced frame to coarser targets before the statistics are pooled.
- Statistics with counts have `n_members` for the samples, `n_models` for the climate models among them and `n_sample` for the member-years when the years are pooled.
  `stats.model_dims` has to be set wherever counts are written.
- New: warming levels, with `[stats.warming_levels]` in place of `stats.windows`, `read_gmst` and `assign_warming_levels` in `cil_regionalization.warming_levels`, and the CMIP5 settings in `examples/warming_levels/` and `data/external/`.
- A run declares which members join a warming level and the library reads no member's name.
  `assign_warming_levels` takes `members` and `[stats.warming_levels]` takes `join` with no default.
- An infinite member value and an infinite statistic are refused under every setting apart from the `-inf` of `lower_step` at or below its first step.
- Every row `apply_weights` returns has `weight_share` and the targets left out are listed with their reason, a target with no weight among them.
  Leaves aggregated before have to be aggregated again.
- An extensive sum over no value is NaN where it was 0.
- `stats.model_weights` and `stats.warming_levels.gmst` given as relative paths resolve against the directory of the pipeline config.
  A config that relied on the directory the run started in has to give the path from its own directory.
- The pipeline sorts the rows of the statistics file and of the reduced file before writing them.
- New: `quantile_method` with `"linear"`, `"lower_step"` or `"inverted_cdf"` and `summation` with `"fast"` or `"exact"` on `summarize_samples`, `pooled_statistics`, `window_means` and under `[stats]`, with documentation that says which method estimates a quantile.
  Every call and every pipeline config has to give both.
- `window_means` and `summarize_samples` take the window mean in float64 and return float64 whatever the column's dtype.
  A caller that tested the result for `pd.NA` has to test for NaN.
- The pipeline manifest records `quantile_method`, `summation`, `time_reduction`, `years`, the weights each run used under `model_weights_record`, `artifact_sha256`, `stage` and `leaves_manifest`.
- The pipeline reads the model weights file once and hands its rows to the workers.
- A tree level named `window`, `statistic`, `plain_median`, `n_members`, `n_sample`, `n_models`, `n_bin_members`, `warming_level`, `weight_share`, `model_weight`, `target_ordinal` or like an id field of the weights artifact is refused before any leaf is read.
  A config with such a level has to rename it.
- `output.write_leaves` defaults to false.
  A config that wants the leaves has to set it.
- An aggregated leaf is written as `leaves/<level values>/<name>.aggregated.parquet` in a new layout listed in `leaves/<output.stem>.leaves.manifest.json`.
  Leaves of the old layout are not read and have to be aggregated again.
- New: `--stage aggregate` writes the leaves and their manifest and stops.
- When leaves are written a leaf's own dimension has to be an integer, a float, a boolean or a plain string.
- The pipeline hashes the two files of the weights artifact in the parent and in every worker.
- New: `--stage reduce` takes the statistics from leaf files written before through the new `reduce` package and its `"pandas"` backend.
- A leaf whose columns differ from the first leaf's stops the run when it arrives.
- A run that writes leaves prints how many files under `leaves/` no leaves manifest lists.
- Fixed: the row sort of the statistics no longer repeats rows when the index repeats.
- The pipeline writes a statistics file and its manifest under a temporary name and renames them.
- New: `stats.time_reduction` takes each member's window mean with `"window_mean"`, pools its years with the models and draws with `"pooled"` and keeps each year of `stats.years` with `"per_year"`.
  Every pipeline config has to give it in place of `stats.pool_years`.
- The pandas reduce backend plans a block at 240 bytes for each row it keeps and 40 more for each dimension of the leaf.
- New: a cell of `tree.exclude` takes `"*"` for every value of a level.
- `quantile_method="linear"` is computed by numpy and gives the quantiles of `numpy.quantile` to the last bit.
- Under `summation="exact"` the weighted quantiles take their cumulative shares from exact sums.
- Fixed: a refusal raised while a reduce block is pooled names the target by its id fields.
- The lowest pandas the package declares is 2.1.
  An environment on pandas 2.0 has to upgrade.
- Fixed: `cross_backend_compare` and `legacy_compare` no longer need pandas 2.2.
- Fixed: the data scripts of `examples/energy` and `examples/labor` no longer fail with a NameError.
- New: `examples/france/` runs the whole chain in one marimo notebook for mortality in metropolitan France.
- New: `docs/reference.md` lists every public name and every config key and the test suite fails when it is out of date.

## v0.5.0

**Behaviour change in `cilreg run`.** Results unchanged.

- New: `generate_weights(config)` makes weights from Python. It takes
  a `Config` or a TOML path, writes the weights and manifest to
  `output.dir` and returns the `WeightsResult`. `cilreg run` now goes
  through the same code, so both give the same files.
- Changed: a run whose weights fail the sum-to-one check now writes
  nothing. `generate_weights` raises `SumToOneError`, which carries the
  full report, and `cilreg run` prints the report and exits 1. Before,
  the files were written and the exit code was 1, which left a weights
  file on disk that had failed its own check.
- `WeightsResult` and `SumToOneError` are exported from the package
  root.
- Fix: manifests from grid runs now record the SHA256 of the regions
  file under `inputs["geometry:regions"]`. Polygon runs already did;
  grid runs never had it, although a comment said they would. The
  weights are unchanged. Weight files made before this have no
  regions checksum.

**Results unchanged.**

- New: `read_netcdf_grid(path, variables)` reads a NetCDF on a regular
  lat-lon grid into the cell table `apply_weights` takes and returns
  the grid identity with it. The identity is derived from the
  coordinates, or named with `grid=` (a string or a `GridSpec`), and
  every coordinate is checked to be a cell centre on it. A subset with every longitude in 0 to 180
  fits both longitude conventions, so it always needs `grid=`; the
  error prints the two calls. Cells must be square. Needs the
  `[netcdf]` extra.

## v0.4.3

**Results unchanged.** Values equal v0.4.2, and `pooled_statistics`
gets back the dtype it had in v0.4.1.

- `window_means` is faster: 1.61 to 0.84 seconds on a real adm2 leaf.
  It now groups on integer codes, shared with the duplicate check,
  instead of a pandas groupby over the key columns. Measured outside
  this repository.
- Fix: `pooled_statistics` on the unweighted path returned a nullable
  `Float64` value column as plain `float64`. It now keeps `Float64`.
  This regression came in with v0.4.2. The values were equal, so no
  product changed.

## v0.4.2

**Output changed, dtype only.** On the unweighted path,
`pooled_statistics` (and `summarize_samples`) returned a nullable
`Float64` value column as plain `float64`. The values were equal.
v0.4.3 restores the dtype. Plain `float64` input is unaffected, and
every value is otherwise unchanged.

- `pooled_statistics` uses much less memory and time: the end phase of
  a real adm2 run went from 57.3 to 35.3 GiB and from 388 to 211
  seconds. Measured outside this repository. Groups are found with
  integer codes rather than a pandas groupby, and the duplicate check
  shares those codes.
- `cil_regionalization.__version__` now reports the installed package
  version. It was a fixed string, "0.1.0". Without an install it is
  "unavailable".
- New `examples` extra (NetCDF readers, jupyter, matplotlib) and a
  `uv.lock`, so the examples run from a clone at locked versions with
  `uv sync --extra examples`.
- The climate example text is fixed and its notebooks are re-run.
  Docstrings in `stats.py` are shortened.

## v0.4.1

**Results unchanged.** Output is identical to v0.4.0.

- `apply_weights` is faster and uses less memory. Extensive
  aggregation over the global grid at 100 fields went from 477 to 29.7
  seconds and from 27.9 to 10.5 GiB. The intensive case went from 30.9
  to 20.6 seconds. Measured outside this repository. The duplicate
  check, the set of source units present and the applied-row mask no
  longer build one Python tuple per row.
- Tests compare the new key handling against the row-wise code it
  replaced, including missing keys.

## v0.4.0

**Results unchanged.** Existing functions are untouched. The release
adds new ones.

- New `window_gradient`: mean of stacked yearly gradients over an
  inclusive year window, with the same bounds as `window_means`.
- New `mixture_quantile`: quantile of a weighted mixture of normal
  distributions, for the delta-method variances.
- scipy is now a dependency (`scipy>=1.10`; `scipy==1.17.1` in
  `envs/requirements-cluster.txt`).
- New climate quickstart notebook and a global example. The example
  docs now point at the global impact region weights on Midway3.

## v0.3.0

**Results unchanged for anything that read before.** Two behaviours
differ on BCSD daily files:

- Gregorian-calendar files, which used to fail, now read. Feb 29 is
  dropped by date. Seven of the 21 baseline models are Gregorian.
- Files whose calendar is none of `gregorian`, `standard`,
  `proleptic_gregorian`, `noleap` or `365_day` now raise. `360_day`
  raises with its own message. Before, the calendar was not looked at.
  Files without a CF time coordinate, such as the pattern files, read
  as before.

Added:

- `from_table`, a constructor on the weights class, builds weights from
  a DataFrame, a CSV or a parquet, with no manifest. Cell indices given
  directly are checked against any centroid column, so a table built on
  another grid of the same shape fails instead of shifting the
  geography.
- `DailyGrid.to_cells` turns a grid into the table `apply_weights`
  takes. It checks that the coordinates are cell centres.
- `DailyGrid` gains `dates`, the decoded dates with Feb 29 removed, and
  `read_bcsd_daily` gains `require_full_year`, off by default.
- `OutputSchema`, `SourceUnits` and `GRID_CELLS` are exported.
- New `examples/climate`: degree days from the daily grid to provinces
  and impact regions, for the Philippines and Germany. It runs from a
  clone with no cluster access.

## v0.2.1

**Results unchanged.** The pipeline manifest gains a
`package_versions` entry. No computed value changes.

- The energy example is committed with its data, so the notebook runs
  from a clone.
- A test asserts that the library version is available rather than
  comparing to a literal.
- `pyproject.toml` was never bumped for this tag and still says 0.2.0.

## v0.2.0

- New readers: web JSON (`web_json`), BCSD daily (`bcsd_io`) and
  GDPCIR (`gdpcir_io`).
- The Monte Carlo pipeline is extended (`pipelines/montecarlo.py`),
  and the manifest records the source version.
