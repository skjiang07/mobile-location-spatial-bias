# Measures

Code of the measures defined in Materials and Methods and in the SI Appendix (Supplementary Methods). The modules
need only `numpy` and `scipy` and can be imported from the top folder of the package (the script `run_measures.py`,
described in its own section below, also needs `pandas`):

```python
from measure import sampling_rate, spatial_representativeness, joint_outcomes, ranks, bootstrap
```

The same functions apply to every dataset. The scripts that read the record files are not part of the
package; the functions start from the inputs listed below.

## Which function implements which step

| Step in Materials and Methods | Function |
| --- | --- |
| **Sampling rate** | `sampling_rate.py` |
| Records per 100 residents of an area, and of the state | `sampling_rate`, `statewide_sampling_rate` |
| Relative sampling rate, (n_i / N) / (w_i / W) | `relative_sampling_rate` |
| Near-proportional (0.8 to 1.25), under-sampled, over-sampled | `classify`, constants `NEAR_LOW`, `NEAR_HIGH` |
| Share of residents in near-proportional areas | `near_proportional_share`, `resident_shares_by_class` |
| Total variation distance | `total_variation_distance` |
| **Spatial representativeness** | `spatial_representativeness.py` |
| r: mean distance from each record to its five nearest other records, averaged over records | `mean_neighbor_distance` |
| Reference residents: a population cell with probability proportional to its residents, then a point uniformly inside the cell | `ReferenceCells`, `ReferenceCells.sample` |
| Residents of a cell counted on residential land, P_j a_ij / A_j | `residents_on_residential_land` |
| h: the same distance for reference samples with as many points as records, averaged over 100 samples | `reference_distances` |
| Spatial representativeness, min(r / h, h / r) | `representativeness` |
| All steps for one area, with the conditions under which the measure is defined | `spatial_representativeness` |
| Alternative versions (SI Appendix): sampled homes on residential land only; each home location counted once | arguments `on_residential_land` and `each_location_once` of `spatial_representativeness`; `select_points` |
| **Representative areas and joint outcomes** (Table 1, Fig. 2B, SI Appendix, Fig. S3B, Tables S3 and S4) | `joint_outcomes.py` |
| Representative areas: spatial representativeness of 0.8 or more | constant `REPRESENTATIVE`, `representative_share` |
| Share of analyzed residents in areas with a defined value; among the residents of these areas, the shares in areas that are representative, both near-proportional and representative, near-proportional only, representative only, neither, and exactly one of the two | `joint_outcome_shares`; `joint_outcome` gives the outcome of each area |
| The same share of "both" for other thresholds c (SI Appendix, Table S4): sampling rate between c and 1/c times the statewide rate, spatial representativeness of c or more | `both_share_by_threshold`, constant `THRESHOLDS`; argument `c` of `joint_outcome_shares` |
| Resident-weighted mean spatial representativeness over the areas with a defined value | `mean_spatial_representativeness` |
| **Sampling rate and spatial representativeness** | `ranks.py`, `bootstrap.py` |
| Resident-weighted ranks | `ranks.weighted_rank` |
| Resident-weighted Spearman correlation | `ranks.weighted_spearman` |
| Correlation adjusted for population-density rank and county | `ranks.adjusted_spearman` |
| Sampling-rate deciles (each holds about one tenth of the residents of the areas with a defined value), with their mean spatial representativeness and median sampling rate (Fig. 2A) | `ranks.sampling_rate_deciles`, `ranks.summarize_deciles`, `ranks.weighted_quantile` |
| County-cluster bootstrap, 95% percentile intervals, 1,000 resamples | `bootstrap.county_cluster_bootstrap`, `bootstrap.county_multiplicities`, `bootstrap.percentile_interval`, `bootstrap.repeat_index` |
| **Discrepancy and regression models** | `ranks.py` |
| Ranks Q and S, discrepancy D = max(0, Q - S) / (1 - S) | `ranks.weighted_rank`, `ranks.discrepancy` |

The regression models are in the folder `models`.

## Inputs a user must supply

Sampling rate, joint outcomes, ranks, discrepancy and bootstrap work on one row per area of one dataset, state and
scale:

- `records`: number of records whose home location lies in the area (0 if none);
- `residents`: residents of the area (areas without residents are not analyzed);
- `county`: the county of the area, for the bootstrap;
- for the joint outcomes, the deciles and the correlations: the spatial representativeness of the area, with NaN
  where the measure is not defined.

Spatial representativeness is computed for one area at a time and needs

- the home locations of the records of that area as projected coordinates in meters, one row per record (the
  paper uses EPSG:32617 for Florida and EPSG:3310 for California). Records at the same home location are
  repeated rows;
- the population grid cells on the residential land of that area, in the same coordinates: for each cell the
  bounding box of its part on residential land and the residents counted there (`residents_on_residential_land`).
  Where a cell is only partly residential, also pass a function that tells whether a point of the bounding box
  lies on the residential part.

```python
import numpy as np
from measure.spatial_representativeness import ReferenceCells, spatial_representativeness

# four cells of 100 m with 40, 30, 20 and 10 residents on residential land
cells = ReferenceCells.squares([0, 100, 0, 100], [0, 0, 100, 100], 100.0, [40, 30, 20, 10])
xy = cells.sample(60, np.random.default_rng(1))          # here: 60 records drawn like residents
result = spatial_representativeness(xy, cells, n_reference=100, rng=2)
print(result.r, result.h, result.value, result.defined)
```

With polygon data, the pieces of the cells on residential land can be prepared with any geometry library. For
example, with `shapely` (not needed by this package), `pieces = shapely.intersection(cell_polygons, residential_land)`
gives `shapely.bounds(pieces)` for the bounding boxes, `shapely.area(pieces)` for `residents_on_residential_land`,
and `inside = lambda c, x, y: shapely.contains_xy(pieces[c], x, y)`.

## Conventions

- Six records are the minimum (five neighbors per record). With fewer, `r` and the value are missing.
- The measure is defined for an area with at least six records, residential land with gridded population, and
  r > 0 (`Result.defined`). If r is 0 the value is 0 and the area is not analyzed.
- Every reference sample has as many points as enter r. The paper uses 100 reference samples per area, and 50
  for the versions that count each home location once at the block-group scale.
- A home location is a distinct pair of coordinates. `each_location_once=True` keeps one point per distinct pair.
- `on_residential_land` keeps the records on the land on which reference residents are drawn (inside the
  residential land of the area and on a cell of the population grid). `ReferenceCells.contains` gives this
  indicator if all such cells are supplied, those with zero residents included.
- Areas with a defined value. `joint_outcomes.py`, `ranks.sampling_rate_deciles` and `ranks.summarize_deciles`
  select the areas with a defined value of spatial representativeness themselves (`ranks.has_value`): a finite
  value above 0. Pass NaN for the areas where the measure is not defined; a value of 0 (r = 0) is treated the
  same way. The other functions use the areas as they are passed.
- Joint outcomes. The statewide sampling rate is the rate of all analyzed areas, so pass every analyzed area, with
  or without a value. "In areas with a value" is a share of the residents of all analyzed areas; the shares by
  outcome are shares of the residents of the areas with a defined value. All shares are fractions between 0 and 1
  (the result files and the tables give percent).
- Ranks give tied areas the same rank: residents in areas with lower values plus half the residents in areas
  with the same value, divided by all residents. An area with weight 0 adds nothing to the ranks of the other
  areas; its own rank can be exactly 0 or 1. The discrepancy is 0 wherever Q does not exceed S, also when S is 1.
- Sampling-rate deciles are formed across the areas with a defined value of spatial representativeness (and with
  positive residents and a positive sampling rate). The functions number the deciles from 0 (lowest sampling
  rates) to 9: an area is in decile floor(10 x rank), at most 9, where the rank is the resident-weighted rank of
  the logarithm of its sampling rate among these areas. Areas are not split, so each decile holds about one tenth
  of their residents. All other areas are left out (decile -1). The result files number the deciles from 1 to 10.
- The median sampling rate of a decile is a resident-weighted median: the areas are sorted by sampling rate, each
  area is placed at the midpoint of its share of the cumulative residents (residents of the areas before it plus
  half of its own, divided by all residents of the decile), and the median is read at 0.5 with linear
  interpolation between the two neighboring areas (`ranks.weighted_quantile`).
- In a bootstrap resample, counties are drawn with replacement and every area enters as many times as its
  county was drawn. Statewide totals, ranks, classes and every statistic are recomputed in each resample, with one
  exception: for the decile means of Fig. 2A every census tract keeps the decile that it has in the full sample in
  every resample, and the mean of each decile is recomputed from the resampled census tracts. The deciles are not
  formed again. The rank correlation between sampling rate and spatial representativeness is recomputed with new
  ranks in every resample.
- For ranks, means, shares and correlations, weights of residents times multiplicity give the same result as
  repeated areas. For the weighted median they do not; `bootstrap.repeat_index` gives the repeated areas.
- Reference samples and bootstrap resamples are random. With a seed (`rng=` or `seed=`) the functions return the
  same numbers on every run; without one (the default, `None`) every call draws new random numbers.
- `ranks.adjusted_spearman` needs more areas than counties (at least two more areas with residents than counties
  with residents) and returns NaN otherwise, for example when every area is its own county.

## From an area-level table to the tables of the paper: `run_measures.py`

`run_measures.py` applies the functions of this folder to one area-level table and writes one CSV file per table or
figure panel of the paper that rests on the sampling rate and on spatial representativeness (Table 1, Fig. 2;
SI Appendix, Fig. S1B and C, Fig. S3, Tables S2 to S4). It computes no measure itself: every number comes from
`sampling_rate.py`, `joint_outcomes.py`, `ranks.py` and `bootstrap.py`. It needs numpy and pandas.

The area-level table is not part of this package. Spatial representativeness is an input column of the table; it is
computed beforehand, one area at a time, with `spatial_representativeness.py` (see "Inputs a user must supply").

### Use

```
python -B run_measures.py --input <area-level table> --out <folder>
python -B run_measures.py --input <area-level table> --out <folder> --resamples 1000 --seed 1 --areas
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--input` | required | CSV file with one row per area, dataset and scale (next section) |
| `--out` | required | Folder for the output files; it is created if it does not exist |
| `--resamples` | 1000 | Number of resamples of the county-cluster bootstrap (1,000 in the paper). With 0 the estimates are written and the interval columns are empty |
| `--seed` | 1 | Whole number of 0 or more that fixes the resamples |
| `--areas` | off | Also write `areas.csv` with the values of every area (see "On to the regression models") |

From Python, `run_measures.run(table, n_resamples=1000, seed=1, areas=False)` takes the same table as a data frame
and returns the output tables in a dictionary keyed by file name without the extension. The script prints one line
per dataset and scale and one line per file, and a line for a dataset and scale in which a statistic is not defined
in every resample (see "Intervals" below); it prints nothing per area.

### Input: one row per area, dataset and scale

One row per analyzed area of a dataset at the county, census-tract or block-group scale. A dataset needs every
analyzed area of a scale, with or without a value of spatial representativeness, because the statewide sampling
rate is the rate of all analyzed areas. The scales of a dataset are independent of each other, and a dataset may
have one, two or three of them.

| Column | Required | Definition |
| --- | --- | --- |
| `dataset` | yes | Name of the dataset |
| `state` | no | State of the dataset. If the table has this column, the rows of one dataset and state are analyzed together, and the column is copied to the output after `dataset` |
| `scale` | yes | `county`, `census_tract` or `block_group` |
| `area` | no | Label of the area, for example its census code. Read as text. If the table has this column, a label may appear only once within a dataset and scale |
| `county` | yes | Any label of the county that contains the area (cluster of the bootstrap). Read as text. At the county scale, the label of the county itself |
| `residents` | yes | Residents of the area; above 0. Areas without residents are not analyzed and must be left out of the table |
| `records` | yes | Records of the dataset with a home location in the area; 0 or more |
| `spatial_representativeness` | no | Spatial representativeness of the area, between 0 and 1; empty where the measure is not defined. A value of 0 counts as not defined (see "Conventions") |
| `population_density` | no | Population density of the area, for the adjusted correlation of the census tracts (note of Table S3). The correlation uses its rank only. In the paper: the natural logarithm of 1 plus residents per square mile, the same column as in `../models/` |

Other columns are not used in the computation. With `--areas`, every column of the input, these included, is
copied to `areas.csv` with exactly the text of the input file. Column names that repeat another name or are empty
are renamed as pandas reads them (for example `note.1` or `Unnamed: 10`), and row names (a first field in every
data row that has no field of its own in the header) are not copied.

A dataset and scale in which no area has a value of spatial representativeness, or a table without the column,
appears in the four sampling-rate files only. This is not an error and gives no warning.

### Checks of the input

The script stops with a `ValueError` before any resample is drawn when

- a required column is missing (`column missing from the area-level table: records`), the table has no rows, or a
  label of dataset, state, scale, county or area is missing;
- `scale` holds another label than the three above;
- a count column, `spatial_representativeness` or `population_density` holds text, a value of spatial
  representativeness lies outside 0 to 1, or a population density is infinite;
- an area label is repeated within a dataset and scale, or a county label is repeated at the county scale;
- residents are 0, negative or missing in an area, records are negative or missing, or a dataset has no records at
  a scale;
- an area has a value of spatial representativeness and no records;
- the areas of a dataset and scale lie in fewer than two counties (only when intervals are asked for);
- with `--areas`, the table already has a column of one of the names that `areas.csv` adds.

Messages about the areas name the dataset, the state if the table has it, and the scale, for example
`<dataset>, <state>, block_group: records must be 0 or more in every area: 1 of 13284 areas has a negative or a
missing number`.

The first data row of the file decides whether pandas reads row names: if that row has one field more than the
header (a row name, or a comma at the end of the row that the header lacks), the first field of every data row is
read as a row name. If the other data rows have no row name, or if the extra field is a comma at the end of every
row, the fields of these rows are read one column to the left. The table is then refused by one of the checks above,
usually with `unknown scale labels [...]` and labels that belong to the column after `scale` in the file (for
example county labels). A later data row with one field more than the header stops the reading with a pandas
`ParserError` that names the line.

### Output: one CSV file per table or figure panel

Thirteen files, four of them for every dataset and nine for the datasets and scales with values of spatial
representativeness (a file without rows is not written). Each has a file of the same name in `../results/main/` or
`../results/si/`, with the columns of that file first and in the same order; three have further columns after them,
named after "then" in the table below. `../results/README.md` defines the columns. Shares are in percent, numbers
are written with full precision, and line ends are LF on every system.

Every file starts with `dataset`, `state` (if the input has it) and, where the table has the three scales,
`scale`. Datasets are in the order in which they first appear in the input, whatever the order of their rows;
scales are in the order county, census tract, block group; deciles run from 1 (lowest sampling rates) to 10;
thresholds run from 0.7 to 0.9; outcomes are in the order of the stored file.

| File | Table or panel | Rows and columns |
| --- | --- | --- |
| `table1_sampling_rate.csv` | Table 1, upper part | Dataset and scale: `n_areas` (analyzed areas), `near_proportional_residents_pct`, `total_variation_distance` |
| `table1_spatial_representativeness.csv` | Table 1, lower part | Dataset and scale: `n_areas` (areas with a defined value), `residents_in_areas_with_value_pct`, `mean_spatial_representativeness`, `representative_residents_pct`, `near_proportional_and_representative_residents_pct`, `correlation_with_sampling_rate`, `correlation_ci_low`, `correlation_ci_high` |
| `fig2_panel_a.csv` | Fig. 2A | Dataset and sampling-rate decile of the census tracts: `decile`, `relative_sampling_rate` (median sampling rate of the decile divided by the statewide sampling rate), `mean_spatial_representativeness`, `ci_low`, `ci_high`; then `median_sampling_rate`, `n_areas` (census tracts of the decile) |
| `fig2_panel_b.csv` | Fig. 2B | Dataset and joint outcome of the census tracts: `outcome`, `residents_pct` |
| `table_S02_sampling_rate_metrics.csv` | Table S2 | Dataset and scale: `total_variation_distance`, `sampling_rate` (statewide, records per 100 residents), `near_proportional_residents_pct`, `under_sampled_residents_pct` (areas without records included), `over_sampled_residents_pct`, `records_in_over_sampled_areas_pct`, each followed by its `_ci_low` and `_ci_high`; then `n_areas`, `n_counties`, `records`, `residents` (totals of the analyzed areas) |
| `table_S03a_joint_outcomes.csv` | Table S3, upper part | Dataset and scale: `residents_in_areas_with_value_pct`, `representative_residents_pct`, `near_proportional_and_representative_residents_pct`, `near_proportional_only_residents_pct`, `representative_only_residents_pct`, `neither_residents_pct`, `exactly_one_residents_pct`, each with `_ci_low` and `_ci_high` |
| `table_S03b_mean_and_correlation.csv` | Table S3, lower part | Dataset and scale: `mean_spatial_representativeness`, `correlation_with_sampling_rate`, each with `_ci_low` and `_ci_high` |
| `table_S03_note_adjusted_correlation.csv` | Table S3, note | Dataset, census tracts (needs `population_density`): `adjusted_correlation_with_sampling_rate` with `_ci_low` and `_ci_high`; then `n_areas` (census tracts with a defined value and a population density) |
| `table_S04_thresholds.csv` | Table S4 | Dataset, scale and threshold: `threshold`, `near_proportional_and_representative_residents_pct` |
| `figS1_panel_b.csv` | Fig. S1B | Dataset and scale: `near_proportional_residents_pct` with `_ci_low` and `_ci_high` |
| `figS1_panel_c.csv` | Fig. S1C | Dataset and scale: `total_variation_distance` with `_ci_low` and `_ci_high` |
| `figS3_panel_a.csv` | Fig. S3A | Dataset and scale: `p10`, `p25`, `median`, `p75`, `p90`, `mean` of spatial representativeness, weighted by residents, over the areas with a defined value |
| `figS3_panel_b.csv` | Fig. S3B | Dataset and joint outcome of the census tracts: `outcome`, `residents_pct`, `residents_pct_ci_low`, `residents_pct_ci_high` |
| `areas.csv` | none (with `--areas`) | The rows and columns of the input in their order, each cell with exactly the text of the input file (codes keep their leading zeros, empty cells stay empty, whole numbers stay whole numbers; from Python, `run` returns the columns of the data frame as they were passed); then `sampling_rate` (records per 100 residents), `relative_sampling_rate`, `sampling_rate_class` (`no_records`, `under_sampled`, `near_proportional`, `over_sampled`), `joint_outcome` (`both`, `near_proportional_only`, `representative_only`, `neither`, `no_value`), `rank_sampling_rate`, `rank_spatial_representativeness`, `discrepancy`, `decile`. The last five columns are left out if the input has no column `spatial_representativeness` |

Table S1 has no output file, because two of its columns are text. Its numbers are in two of the files above: the
columns `counties`, `census_tracts` and `block_groups` of `../results/si/table_S01_datasets.csv` are the `n_areas`
of `table1_sampling_rate.csv` at the three scales, and its `records`, `residents` and `sampling_rate` are the
columns of these names in the county rows of `table_S02_sampling_rate_metrics.csv`.

`areas.csv` holds one value per area. The package contains no such file for the datasets of the paper.

### Details of the computation

- **Intervals.** 95% percentile intervals of the county-cluster bootstrap (`bootstrap.county_cluster_bootstrap`).
  The counties of all analyzed areas of a dataset and scale are drawn with replacement, and all statistics of this
  dataset and scale are computed from the same resamples (`Areas.statistics` in `run_measures.py` returns them for
  one resample). A statistic that is not defined in a resample is left out of its percentiles. If a statistic with
  an estimate is not defined in every resample, the script prints one line for the dataset and scale that names
  these statistics, each with the number of resamples in which it is defined; its interval rests on these
  resamples only.
- **Seed.** The resamples of a dataset and scale come from `numpy.random.default_rng([seed, i, j])`, where i is
  the position of the dataset in the table (from 0) and j is 0, 1 or 2 for county, census tract or block group.
  The intervals of a dataset and scale therefore do not depend on the other scales in the table; they do depend on
  the position of the dataset.
- **Deciles (Fig. 2A).** Formed once, across the census tracts with a defined value. In a resample every census
  tract keeps its decile, and the mean of each decile is recomputed (see "Conventions"). `relative_sampling_rate`
  divides the median sampling rate of the decile by the statewide sampling rate of all analyzed census tracts.
- **Percentiles of Fig. S3A.** `ranks.weighted_quantile(..., midpoint=False)`: the areas with a defined value are
  sorted by spatial representativeness, each area is placed at the upper end of its share of the cumulative
  residents, and the percentile is read with linear interpolation. The median sampling rate of a decile uses the
  midpoint rule of "Conventions". The two rules read a percentile between the same or neighboring areas.
- **Adjusted correlation.** `ranks.adjusted_spearman` on the census tracts with a defined value and a population
  density; ranks, county means and residuals are recomputed in every resample.
- **`areas.csv`.** The two ranks, the discrepancy and the decile are those among the areas of the dataset and scale
  with a defined value of spatial representativeness, and are empty for the other areas. The sampling rate relative
  to the statewide rate and the class refer to all analyzed areas.

### What a rerun gives

- A second run with the same table, seed and number of resamples writes the same bytes. On another installation
  the last one or two digits of some numbers can differ (in runs with two installations of Python and numpy, for
  example, the adjusted correlation and the median sampling rate of a decile).
- The estimates do not depend on the seed or on the number of resamples. The interval ends do, within Monte Carlo
  error.
- With the area-level tables of the paper, the script writes the estimates of the stored files. The stored files
  hold some values rounded as the tables of the paper print them (`../results/README.md`, "Stored rounded"); the
  script writes these values unrounded, and the comparisons of the next section rounded them in the same way first.
  Its intervals come from new resamples and differ from the stored interval ends within Monte Carlo error (numbers in
  the next section). The stored intervals rest on other random numbers; those of the correlation, the decile means
  and the adjusted correlation were drawn among the counties that hold areas with a defined value, where the script
  draws among the counties of all analyzed areas.
- Runtime: about 15 to 30 seconds for a random table of three datasets with 67 counties, 5,025 census tracts
  and 15,075 block groups each and 1,000 resamples, on a laptop.

### How the script was checked

The script was checked on the census-tract rows of the stored results: the area-level tables of the paper with
all analyzed census tracts were passed to `run_measures.run`, and each of the thirteen output tables was compared
with the census-tract rows of the stored file of the same name. The county and block-group rows of the stored
files were not part of this comparison.

- Leading columns, rows and the order of the rows within a dataset are those of the stored files.
- The 242 estimates and counts agree with the stored values within 1.5e-14.
- The 262 interval ends, from new resamples with seed 1, differ from the stored ends by 2.0 to 2.4 percent of the
  stored interval width on average, depending on the file, and by 8.7 percent at most. In the units of the columns
  the largest differences are 0.504 for the columns in percent and the statewide sampling rate, 0.007 for a
  correlation or a mean, and 0.002 for the total variation distance.
- With the resamples of the stored results, `Areas.statistics` returns the stored interval ends within 1.5e-14.
- The stored files of the upper part of Table 1, of Table S2 and of Fig. S1B and C hold every value as the tables
  of the paper print it; the values of the script were rounded in the same way before these comparisons.

`../tests/test_run_measures.py` (18 tests, about 5 to 10 seconds) runs the script on random areas generated in memory:
small cases whose result can be worked out by hand, every column of every output table against a direct call of
the functions of this folder, the order of rows, seeds, the input checks, the columns of the input in `areas.csv`
(also from a file with row names), and the command line on a table written to a temporary folder.

### On to the regression models

`../models/run_models.py` reads one row per census tract or block group with the ranks Q and S, the discrepancy,
ten factors and the coordinates `x`, `y` (`../models/README.md`). To prepare this table from `areas.csv`:

1. keep the census-tract and block-group rows that have a discrepancy (the areas with a defined value of spatial
   representativeness; they have records);
2. join the ten factors and `x`, `y` by area, and drop the areas in which a factor is missing;
3. if step 2 dropped areas, compute the two ranks and the discrepancy again on the remaining areas. The ranks are
   defined on exactly the areas of the model, and `run_models.py` refuses ranks that belong to other rows.

```python
import pandas as pd
from measure import ranks

areas = pd.read_csv("<folder>/areas.csv", dtype={"dataset": str, "state": str, "county": str, "area": str})
rows = areas[areas["scale"].isin(["census_tract", "block_group"]) & areas["discrepancy"].notna()]
# ... join the ten factors and x, y by area, and drop the areas with a missing factor ...


def with_new_ranks(g):
    q = ranks.weighted_rank(g["sampling_rate"], g["residents"])
    s = ranks.weighted_rank(g["spatial_representativeness"], g["residents"])
    return g.assign(rank_sampling_rate=q, rank_spatial_representativeness=s, discrepancy=ranks.discrepancy(q, s))


rows = pd.concat([with_new_ranks(g) for _, g in rows.groupby(["dataset", "scale"], sort=False)])
rows.to_csv("<area-level table of the models>", index=False)
```

`run_models.py` forms its models by `dataset` and `scale`; a dataset that covers two states needs one name per
state in its table. `population_density` is one of the ten factors of the models and enters them with its value, so
supply it in the units of `../models/README.md`.

## Tests

Tests that need no dataset are in `../tests/test_measure.py` (the functions) and `../tests/test_run_measures.py`
(the script).
