# Warming levels

Calendar years mix futures that warmed by very different amounts. A
warming level groups futures by how much the planet has warmed
instead. Impacts are then compared at 2 degrees or at 3 degrees,
whatever year each model reaches them.

## Placing a member at a level

A member is one series of global mean temperature, such as one model
under one RCP.

1. Each series is rebased. Its own mean over a reference period is
   taken off, and an offset is added. That offset is the warming from
   before industry to the reference period. AR5 gives 0.61 for 1986 to
   2005, so the two always go together.
2. Each period has a temperature span. Its mean temperature picks a
   level.
3. A level holds means from a half-width below it up to a half-width
   above it, the lower end included and the upper one left out. With a
   half-width of 0.25, the band of 2 runs from 1.75 up to 2.25, and a
   mean of 2.5 belongs to neither 2 nor 3. That member has no level in
   that period.

Each period declares its own levels, since the levels the models reach
by mid century are not the ones they reach by its end.

A period has two spans. Its temperature span is averaged to pick the
level. Its impact span is the years of impacts pooled under that level.
They can differ, since a projection may average its impacts over other
years than its temperature.

[`assign_warming_levels`](../reference.md#assign_warming_levels) does
these steps, and [`[stats.warming_levels]`](../reference.md#statswarming_levels)
runs them over a tree.

## Reading the results

A leaf goes under the level its member reaches in a period. So the
draws at a level mix models and scenarios, and their number changes
from level to level. Each statistic records how many draws, models and
temperature series stand behind it. Read a 95th percentile over four
models by those counts. The manifest counts, for each period and level,
the members and the distinct models at it, and the members in no band.
`examples/warming_levels/` holds a block for the CMIP5 models and says
where each number comes from.
