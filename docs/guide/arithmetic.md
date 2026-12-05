# Countries and sums of runs

Some results are built from others. A country is built from its states,
a total over crops from each crop, and a change from two runs.
Statistics do not add up, so this arithmetic is done on draws, before
any statistic is taken.

## Countries from states

[`regroup`](../reference.md#regroup) takes the window means of each
draw, which a pipeline writes with `output.write_reduced = true`, and
groups its targets into coarser ones. Statistics are pooled after.

A total such as damages is summed over the states. A country with a
state that has no value in some draw has no total in that draw, since a
sum over fewer states is a different country. An average such as a
death rate is weighted by each state's population or crop area. Its
share says how much of the country's basis its states cover.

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
