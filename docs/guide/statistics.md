# Statistics over the draws

A projection is not one number. Each impact region has many draws. A
draw is one possible future, from one climate model, one set of
uncertain parameters and one scenario. Means and quantiles describe
how those futures spread.

## Statistics come last

Quantiles do not add up. A 95th percentile of a sum is not the sum of
95th percentiles, since that would need every region at its worst draw
at once. So every step that adds or averages works on single draws.
Weights are applied to each draw. Countries are summed from states draw
by draw, and runs are combined draw by draw. Statistics are taken once,
at the end.

A table that already holds statistics is refused as input. Its columns
give it away, such as `statistic`, `plain_median`, `quantile` or a
name like `q05` or `tas_mean`. A mean of medians or a ratio of
quantiles is not a statistic of anything.

## Years

A draw is a series of years. Before its statistics, a window of years
is reduced in one of three ways, set by `time_reduction`.

- `"window_mean"` averages each draw's years in the window. Each draw
  then gives one value, and quantiles describe the spread between
  draws.
- `"pooled"` keeps every year of every draw as a sample of its own.
  Quantiles then include the spread from year to year, so they are
  wider. A draw with fewer years counts for less.
- `"per_year"` keeps each year apart and gives a series of statistics.

Pooled means and means of window means agree when every draw has every
year. Their quantiles do not.

A leaf with no row for a year of its window is refused, at every stage
and in a combination. Its mean would cover fewer years than its label
says.

A window mean is never taken over fewer years than its window. A draw
that has a value for some years of a window at a unit, and not for all
of them, has no value there, as a draw with a value in none of its years
has none. It is left out of that unit's statistics in that window, and
`n_members` counts the draws taken. This holds on every route that takes
a window mean: a reduce, a regroup, a combination and stage `"all"`,
under a scenario's windows as under a warming level's spans. A regroup's
group has a value in a year only where every unit it counts on has one,
so a draw that covers a window whole at some units of a group and in
part at another covers the group's window in part. Under `"pooled"` and
`"per_year"` a scenario takes no window mean, and a draw's years are
taken as they are. Under a warming level such a draw is left out of its
span.

Before 0.8.2 a scenario's window means took such a draw's mean over the
years it had and counted it, and a warming level's refused the table.
A table whose leaves cover every window is the same, bit for bit, under
either. A table whose leaves do not loses each such draw at the unit
and window where it covers part.

## Climate model weights

Climate models are not equally likely. Climate Impact Lab weights them
by the SMME weights, one table for each RCP, on
[Zenodo](https://doi.org/10.5281/zenodo.22003542). With weights, each
draw counts by its model's weight, and every batch of a model repeats
it. Without weights every draw counts the same. Each model's row is
matched by name, and `examples/model_weights/` declares the rows for
the models whose names differ. The models of a run take the whole
table: the weights are rescaled to sum to one, so a row with weight
that no model takes is refused, and a row of weight zero passes.

## Quantiles

`quantile_method` names what a quantile computes. `"inverted_cdf"` is
the usual estimator. `"linear"` interpolates between draws, as numpy and
xarray do. `"lower_step"` reproduces an older extraction tool and is
biased low, so use it only to match numbers that tool made.

With four draws that count equally, a 95th percentile is the fourth
draw under `"inverted_cdf"`. Under `"linear"` it lies between the third
and the fourth, and under `"lower_step"` it is the third.

## Sums

A mean is a sum, and computers round each addition. Added in another
order, the same values can differ in their last digit. `summation`
chooses between speed and sums that do not depend on order. Results
that will be compared bit for bit across runs need the exact sums.

## When there are no draws

Energy projections hold gradients and a covariance matrix instead of
draws. That is the delta method. Adding up draws of regions drawn
independently would understate the spread of a total. So the gradients
are summed with the weights first, and the variance is taken once, at
the unit. `aggregate_gradient` and `delta_method` do those two steps.
Where the response is linear in the coefficients, a delta run can take
each region's central value as the coefficients times its gradient, and
read no tree of point estimates. Its config declares that, and names
the regression's csvv, under `[tree.central_from_coefficients]`. A
delta run of a share, of GDP say, takes each year's ratio at the unit,
its regions' dollars summed over their GDP summed, and then the mean of
those ratios over the window.
