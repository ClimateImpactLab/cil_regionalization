# Running a whole tree

Projections come as a tree of files. Each folder level is one source of
uncertainty, such as the batch, the RCP, the climate model and the
socioeconomic scenario. Each file at the bottom is a leaf. `cilreg
pipeline config.toml` runs the weights and the statistics over every
leaf. Its config declares the levels and their values, so nothing is
guessed from folder names.

## What a leaf holds

In the mortality, labor and energy trees, the effect of climate change
is a file's `rebased` variable minus the same variable of its
`-histclim` sibling. `rebased` alone is not the effect.

## Order inside a leaf

Each leaf goes through the same steps in the same order.

1. Joins and steps declared at `"file"`, on each file before the
   difference.
2. Histclim difference.
3. Joins and steps declared at `"source"`, on the difference, one row
   for each region and year.
4. Weights.
5. Window means.

Statistics are then taken across leaves.

Order matters because these steps do not commute. A step at `"file"`
changes levels before they are differenced. Taking `exp` of a log level
there gives a difference of levels. At `"source"` the same step would
change the difference itself. A ratio is a ratio of totals, so its
denominator joins at `"source"` and is summed with the same weights as
its numerator.

A [`[[join]]`](../reference.md#join) adds a column from a table. A
[`[[step]]`](../reference.md#step) changes each value. Joins and steps
listed out of this order are refused before any leaf is read.

## Stages

A run has two halves. `--stage aggregate` applies the weights and keeps
each leaf on disk. `--stage reduce` takes the statistics from those
files, without the tree or the weights. Other windows or quantiles then
cost one pass over the leaf files, not a new aggregation. `--stage all`
does both. Reducing works on blocks of targets sized to a memory
budget, set under [`[reduce.pandas]`](../reference.md#reducepandas).

## What a run records

A manifest sits beside each statistics file and names what made the
numbers. It holds the hash of the weights and of each joined table, the
config and the model weight rows used. It also says how much of each
target the data covered. Paths are recorded and never compared. Weights
or a tree moved to another place are noted, not refused.
