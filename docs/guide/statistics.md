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
says. A year whose row is there but holds no value drops out of that
draw's mean, and nothing records it.

## Climate model weights

Climate models are not equally likely. Climate Impact Lab weights them
by the SMME weights, one table for each RCP, on
[Zenodo](https://doi.org/10.5281/zenodo.22003542). With weights, each
draw counts by its model's weight, and every batch of a model repeats
it. Without weights every draw counts the same. Each model's row is
matched by name, and `examples/model_weights/` declares the rows for
the models whose names differ.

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
