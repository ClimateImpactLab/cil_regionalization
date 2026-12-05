# Countries and sums of runs

Some results are built from others. A country is built from its states,
a total over crops from each crop, and a change from two runs.
Statistics do not add up, so this arithmetic is done on draws, before
any statistic is taken.

## Countries from states

A country's total is the sum of its states' totals. Its ratio, such as
damages over GDP, is the sum of its states' numerators over the sum of
their denominators. So a country's ratio is not a mean of its states'
ratios.

A [`[regroup]`](../reference.md#the-regroup-config) config takes a
country from its states' leaves, year by year and before the window
means. It reads nothing from the tree. A ratio has to be grouped year
by year. Its window mean over a country cannot be rebuilt from its
states' window means. A country has no value in a year where one of its
states has none, or lacks one side of its ratio. A sum over fewer states
is a different country.

[`regroup`](../reference.md#regroup) groups the window means of each
draw instead, which a pipeline writes with
`output.write_reduced = true`. It sums totals and weights averages, such
as a death rate, by each state's population or crop area. It cannot take
a ratio. Statistics are pooled after either way, and a country's share
says how much of its basis its states cover.

A country whose states have no population or crop area at all, as one
fed by the area fallback alone, takes its share from their weights, as
a run aggregated to countries does. An average over such a country is
refused, since nothing says how large each state is, and a run
aggregated straight to the countries can measure it.

## Sums of runs

A [`[combine]`](../reference.md#the-combine-config) config adds or
subtracts whole runs, draw by draw. A total over crops adds each crop's
run. A change takes one run from another. Rates do not add, so only
totals are summed.

Runs are paired by their level values, such as the same batch and the
same climate model. Where each run drew its batches separately, a batch
of one run has nothing to do with the same batch of another. The
combination then pairs independent draws, which is fine for a sum and
worth knowing for a spread.
