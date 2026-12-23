# Weights

Climate projections are computed for impact regions. Most questions are
asked about countries, states or districts instead. A weight says how
much of an impact region belongs to one of those units. Weights come
from laying the two sets of boundaries over a population or crop area
raster.

## Totals and averages

Some quantities add up across regions. Dollars, deaths and hectares are
totals. A region's total is split between the units it touches, so the
weights of one region sum to one. These are per-source weights, and
`kind = "extensive"` uses them.

    value(unit) = sum over regions r of w(r, unit) * value(r)
    with the weights of each region r summing to 1

Other quantities are averages. A death rate or a temperature does not
add up across regions. A unit's value is the population weighted mean
of the regions inside it, so the weights of one unit sum to one. These
are per-destination weights, and `kind = "intensive"` uses them.

A ratio at the unit, such as damages as a share of GDP, is a third
case. Its numerator and denominator are summed separately with
per-source weights, and divided after. `kind = "ratio"` does that.
Averaging the ratios of the regions would give another number.

- Dollars, deaths and counts take per-source weights and `extensive`.
- Rates, temperatures and shares take per-destination weights and
  `intensive`.
- A ratio needed at the unit takes per-source weights and `ratio`.

Weights built one way cannot do the other job. See
[`apply_weights`](../reference.md#apply_weights) for what it checks.

## How much of a unit is covered

Data can cover a unit only in part. A region may be missing from the
projections, or have no value in some years. Each aggregated value
records `weight_share`, the share of its unit's population or crop
area that stands behind it. A unit with nothing behind it is left out,
with the reason recorded.

Every later step keeps the smallest share it meets. A window mean keeps
the smallest share of its years, a statistic the smallest of its draws,
and a country the share of its basis its states cover. So a reader can
drop any value below a threshold, at any stage.

## Boundaries

Weights exist for two versions of GADM, on Zenodo for
[GADM 2.0](https://doi.org/10.5281/zenodo.21934155) and
[GADM 4.1](https://doi.org/10.5281/zenodo.21935431). Their units and
keys differ, so results on one cannot be compared with the other.
GADM 4.1 draws coastlines differently from the impact regions, so some
coastal regions are only partly covered. A Monte Carlo run and a delta
run take such a table only where the config declares, under
`[weights.partial_coverage]`, how many such units it accepts and how
small a share.

## Making your own weights

A weights config names the target boundaries, the source boundaries or
grid, the rasters and the direction of the weights. `cilreg run` writes
the weights and a manifest of what made them. `cilreg validate` checks a
config without computing anything. Configs for the GADM weights live
under `examples/gadm20/` and `examples/gadm41/`.
