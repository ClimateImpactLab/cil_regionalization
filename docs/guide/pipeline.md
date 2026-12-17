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

## Roots

A config says once where the machine keeps the files a run reads, in a
`[roots]` table of names and absolute paths:

```toml
[roots]
cil = "/project/cil"
```

Every rooted path the config names has to lie under one of them. A run
that reads from two places declares two. On another machine the table's
values change and the rooted paths with them, and the documents the two
runs write name the same roots and the same parts below.

A path given relative needs no root of its own. It is read from the
config file's folder, and the root `config` is the folder that holds
the config file and every such path. `output.dir` needs no root, and
neither does a `gs://` path.

## Stages

A run has two halves. `--stage aggregate` applies the weights and keeps
each leaf on disk. `--stage reduce` takes the statistics from those
files, without the tree or the weights. Other windows or quantiles then
cost one pass over the leaf files, not a new aggregation. `--stage all`
does both. Reducing works on blocks of targets sized to a memory
budget, set under [`[reduce.pandas]`](../reference.md#reducepandas).

## What a run records

A document names where the machine kept its files once, under `roots`.
Below that, every file the run read is a root's name and the part under
it, and every file the run wrote is named from the document's own
folder. No path in a document starts at the root of the disk, so two
runs on two machines can be set against each other field by field.
`compare_manifests` does that. Told the two are from two machines, it
leaves the roots and the fields that describe a machine out of its
verdict and gives both sides' values of each.

A manifest sits beside each statistics file and names what made the
numbers. It holds the hash of the weights and of each joined table, the
config and the model weight rows used. It also says how much of each
target the data covered, and which targets had no basis of their own
and were measured by their weights. Paths are recorded and never
compared. Weights or a tree moved to another place are noted, not
refused.

The manifest names the statistics file by its size and SHA256, and
every other file it names in the same way. A statistics file that does
not hash to its record is not the file the manifest describes. That
happens when a run stops between writing the two, or when a refused
run's manifest sits beside an earlier run's statistics.

Two hashes say what made the numbers. `aggregation_digest` covers
everything that decides the leaves, such as the weights, the data, how
the data is read, the levels and the policies. `statistics_digest` adds
the statistics settings and the leaves pooled. Two statistics files
with the same `statistics_digest` were made the same way. Each manifest
says which version of its layout it is, under `manifest_version`.

A manifest that names another document records two hashes of it, as a
statistics manifest does of its leaves manifest.
`leaves_manifest_sha256` is of the file, and says whether a file at
hand is the one the run read. `leaves_manifest_content_sha256` is of
what the file says, without its roots, the fields that describe a
machine and what its run measured. Two machines that wrote the same
leaves give the second the same value and the first two values. A
combined and a regrouped run are told apart by the second.
