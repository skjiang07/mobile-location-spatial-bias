# Aggregated results

This folder holds the aggregated results behind the tables and the summary figures of the paper, one file per table or figure panel. Every value is the unrounded result, except the values that an entry below lists as "Stored rounded" (every value of the upper part of Table 1, of Table S2 and of Fig. S1B and C; the county-scale shares of the lower part of Table 1 and of Tables S3 and S4; the residents retained in Tables S13 and S14; and the shares of representative residents of Table S14), which are written as the tables of the paper print them. The paper prints every value with the rounding given below (the paper rounds once, from the unrounded value). A value stored rounded, rounded again to fewer decimals, can differ by one unit in its last digit from what the paper prints, because the paper rounds from the unrounded value. The scripts in `../figures_tables/` rebuild Table 1, Table 2 and Fig. 2 from the files in `main/`. From an area-level table, which is not part of the package, `../measure/run_measures.py` and `../models/run_models.py` write files with the names used here, with the columns defined below first.

## Conventions

- `dataset`: Gravy, Undisclosed, Unacast, Advan, Replica. Spatial representativeness requires home locations and covers Gravy, Undisclosed and Unacast. Replica counts synthetic households calibrated to census data and is shown as a reference. Tables S13 to S16 are for Gravy and Unacast.
- `state`: FL (Florida), CA (California). `scale`: `county`, `census_tract`, `block_group`.
- Sampling rate: records per 100 residents. Near-proportional: sampling rate between 0.8 and 1.25 times the statewide rate. Representative: spatial representativeness of 0.8 or higher.
- Discrepancy: max(0, Q - S) / (1 - S), where Q and S are the resident-weighted percentile ranks (0 to 1) of an area's sampling rate and spatial representativeness within a dataset.
- Columns ending in `_pct` are percentages (0 to 100). Columns ending in `_ci_low` and `_ci_high` are the ends of the 95% interval of the column they follow.
- An empty cell means that the paper has no value in that place (the table prints a dash).
- Rounding in the paper: each value is rounded once, from the unrounded number, as Python's `format(value, '.1f')` does. A negative value that rounds to zero is printed with its minus sign.
- Some quantities appear in more than one file. They were written by separate steps of the analysis, so the same quantity can differ between two files in its last digits (by less than 1e-12). Where one file stores a value rounded ("Stored rounded" in the sections below), another file can hold the same quantity unrounded: the county rows of `si/table_S02_sampling_rate_metrics.csv` hold the statewide sampling rate of `si/table_S01_datasets.csv`, and the shares of representative residents of the reported version in `si/table_S14_versions_without_model.csv` are those of `main/table1_spatial_representativeness.csv` and `si/table_S03a_joint_outcomes.csv`.

## Not included

Maps show one value per census tract, and this folder has no table with one row per county, census tract or block group. Fig. S1A (maps of the census-tract sampling rate relative to the statewide rate) and Fig. S2 (maps of census-tract spatial representativeness) are therefore not included. Their summaries are in `si/table_S02_sampling_rate_metrics.csv` and `si/table_S03a_joint_outcomes.csv`.

The files of the simulated census tract of Fig. 1 (`main/fig1_simulated_tract/`) and of Table S17 (`si/table_S17_simulated_sets.csv`) are written by the simulation code. Their columns are defined in `../simulation/README.md`, not here.

A few numbers appear only in the text or in a figure caption of the paper and have no file here: the residents of the areas excluded from the analysis, the areas without records and their residents, the number of counties that hold the census tracts of Fig. 2, and the number of census tracts with a discrepancy of 0.

## Main text: `main/`

### `table1_sampling_rate.csv`

Table 1, upper part (sampling rate). Share of residents in near-proportional areas and total variation distance, by dataset, state and scale. 21 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed, Unacast, Advan or Replica. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: county, census_tract or block_group. |
| `n_areas` | Number of areas in the analysis (the note of Table 1 gives these numbers by state). |
| `near_proportional_residents_pct` | Residents of areas with a sampling rate between 0.8 and 1.25 times the statewide rate, in percent of all analyzed residents. |
| `total_variation_distance` | Half the sum of the absolute differences between each area's share of records and its share of residents (0 to 1). |

Rounding in the paper: near_proportional_residents_pct one decimal; total_variation_distance three decimals.

Stored rounded as the tables of the paper print these values: `near_proportional_residents_pct` in every row with one decimal; `total_variation_distance` in every row with three decimals.

### `table1_spatial_representativeness.csv`

Table 1, lower part (spatial representativeness). Spatial representativeness by dataset and scale: mean, residents in representative areas, residents in areas that meet both criteria, and correlation with the sampling rate. 9 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: county, census_tract or block_group. |
| `n_areas` | Number of areas with a defined spatial representativeness. At county scale this is the number of counties with a defined value; it is not the number of counties that hold the census tracts of Fig. 2, which the caption of Fig. 2 gives. |
| `residents_in_areas_with_value_pct` | Residents of areas with a defined spatial representativeness, in percent of all analyzed residents (range given in the note of Table 1). |
| `mean_spatial_representativeness` | Resident-weighted mean of spatial representativeness over the areas with a value (0 to 1). |
| `representative_residents_pct` | Residents of areas with a spatial representativeness of 0.8 or higher, in percent of the residents of areas with a value. |
| `near_proportional_and_representative_residents_pct` | Residents of areas that are near-proportional (sampling rate 0.8 to 1.25 times the statewide rate) and representative (0.8 or higher), in percent of the residents of areas with a value. |
| `correlation_with_sampling_rate` | Resident-weighted Spearman correlation between sampling rate and spatial representativeness across the areas with a value. |
| `correlation_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of the correlation (county values are printed in the note of Table 1). |
| `correlation_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of the correlation. |

Rounding in the paper: mean and correlation two decimals; the two shares one decimal; interval ends two decimals.

Stored rounded as the tables of the paper print these values: `residents_in_areas_with_value_pct`, `representative_residents_pct`, `near_proportional_and_representative_residents_pct` in the county rows with one decimal.

### `table2_estimates.csv`

Table 2, estimates. Ten-factor models of the discrepancy across census tracts: one row per dataset and factor. 30 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas (census_tract). |
| `group` | Group of the factor: built_environment or population. |
| `factor` | Factor: population_density, building_density, multifamily_housing, residential_land_share, distance_to_coast, non_white_share, aged_65_or_older, bachelors_degree, poverty or no_home_internet (definitions in table_S05_factors.csv). |
| `estimate` | Average change in the discrepancy per one-standard-deviation increase in the factor (resident-weighted fractional-logit model of one dataset at one scale). |
| `se` | Standard error of the estimate, clustered by county. |
| `ci_low` | Lower end of the 95% interval from standard errors clustered by county. |
| `ci_high` | Upper end of the 95% interval from standard errors clustered by county. |
| `p` | P value of the estimate. |
| `q` | Benjamini-Hochberg adjusted P value within the model (bold in Table 2 when below 0.05). |
| `n_areas` | Number of areas in the model. |
| `n_counties` | Number of counties (clusters) in the model. |

Rounding in the paper: estimate and interval ends three decimals (a negative value that rounds to zero keeps its minus sign); an estimate is bold when q is below 0.05.

### `table2_deviance.csv`

Table 2, rows on residual deviance. Residual deviance accounted for by each group of factors and by all ten factors, census tracts. 9 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas (census_tract). |
| `group` | Group of factors: built_environment, population, or all_ten_factors (their total). |
| `residual_deviance_accounted_pct` | Share of the residual deviance of the controls-only model that the factors of the group account for together with their county means, in percent (Shapley decomposition over the two groups; the two groups add up to the total). |

Rounding in the paper: one decimal.

### `table2_models.csv`

Table 2, last two rows. Mean discrepancy and size of each census-tract model. 3 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas (census_tract). |
| `mean_discrepancy` | Resident-weighted mean of the discrepancy over the census tracts of the model (0 to 1). |
| `n_areas` | Number of census tracts in the model. |
| `n_counties` | Number of counties (clusters) in the model. |

Rounding in the paper: mean_discrepancy three decimals; census tracts with a thousands separator.

### `fig2_panel_a.csv`

Fig. 2A. Mean census-tract spatial representativeness by decile of the sampling rate. The deciles are formed across the census tracts with a defined spatial representativeness, and each holds about one tenth of their residents (census tracts are not split). 30 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `decile` | Decile of the census-tract sampling rate, 1 (lowest) to 10 (highest). |
| `relative_sampling_rate` | Resident-weighted median sampling rate of the census tracts of the decile divided by the statewide sampling rate (position on the horizontal axis). For the median, the census tracts of the decile are sorted by sampling rate, each is placed at the midpoint of its share of the cumulative residents, and the median is read with linear interpolation. |
| `mean_spatial_representativeness` | Resident-weighted mean spatial representativeness of the census tracts of the decile (0 to 1). |
| `ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of the mean (shaded band). In a resample every census tract keeps the decile it has in the full sample. |
| `ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of the mean. |

Rounding in the paper: plotted without rounding; the text gives the means of the first and last decile with two decimals.

### `fig2_panel_b.csv`

Fig. 2B. Share of residents by the two criteria, census tracts with a defined spatial representativeness. 12 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `outcome` | near_proportional_only, both, representative_only or neither. Near-proportional: sampling rate 0.8 to 1.25 times the statewide rate. Representative: spatial representativeness of 0.8 or higher. |
| `residents_pct` | Residents of the census tracts with this outcome, in percent of the residents of census tracts with a defined spatial representativeness (the four outcomes add up to 100). |

Rounding in the paper: plotted without rounding; the text gives whole percentages.

## SI Appendix: `si/`

### `table_S01_datasets.csv`

Table S1. Datasets, periods, statewide totals and numbers of areas in the analysis. 7 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed, Unacast, Advan or Replica. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `record_definition` | What a record of the dataset is (text of the table in the paper). |
| `period` | Period covered by the records (text of the table in the paper; empty for Replica, a synthetic population). |
| `records` | Statewide number of records, unrounded (the paper prints whole numbers). |
| `residents` | Statewide number of residents (American Community Survey 2020-2024 five-year estimates). |
| `sampling_rate` | Statewide sampling rate: records per 100 residents. |
| `counties` | Number of counties in the analysis. |
| `census_tracts` | Number of census tracts in the analysis. |
| `block_groups` | Number of block groups in the analysis. |

Rounding in the paper: sampling_rate two decimals; records rounded to whole numbers; counts with a thousands separator.

### `table_S02_sampling_rate_metrics.csv`

Table S2. Sampling-rate metrics by dataset, state and scale, each with its interval. 21 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed, Unacast, Advan or Replica. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: county, census_tract or block_group. |
| `total_variation_distance` | Half the sum of the absolute differences between each area's share of records and its share of residents (0 to 1). |
| `total_variation_distance_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of total_variation_distance. |
| `total_variation_distance_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of total_variation_distance. |
| `sampling_rate` | Statewide sampling rate over the areas of the scale: records per 100 residents. |
| `sampling_rate_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of sampling_rate. |
| `sampling_rate_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of sampling_rate. |
| `near_proportional_residents_pct` | Residents of areas with a sampling rate between 0.8 and 1.25 times the statewide rate, in percent of all analyzed residents. |
| `near_proportional_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of near_proportional_residents_pct. |
| `near_proportional_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of near_proportional_residents_pct. |
| `under_sampled_residents_pct` | Residents of areas below this band (areas without records included), in percent. |
| `under_sampled_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of under_sampled_residents_pct. |
| `under_sampled_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of under_sampled_residents_pct. |
| `over_sampled_residents_pct` | Residents of areas above this band, in percent. |
| `over_sampled_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of over_sampled_residents_pct. |
| `over_sampled_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of over_sampled_residents_pct. |
| `records_in_over_sampled_areas_pct` | Records in the areas above this band, in percent of all records. |
| `records_in_over_sampled_areas_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of records_in_over_sampled_areas_pct. |
| `records_in_over_sampled_areas_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of records_in_over_sampled_areas_pct. |

Rounding in the paper: total_variation_distance three decimals; sampling_rate two decimals; shares one decimal (estimates and interval ends).

Stored rounded as the tables of the paper print these values: `total_variation_distance` with the interval ends in every row with three decimals; `sampling_rate` with the interval ends in every row with two decimals; `near_proportional_residents_pct`, `under_sampled_residents_pct`, `over_sampled_residents_pct`, `records_in_over_sampled_areas_pct` with the interval ends in every row with one decimal.

### `table_S03a_joint_outcomes.csv`

Table S3, upper part. Residents by spatial representativeness and by the joint outcome of the two criteria, each with its interval. 9 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: county, census_tract or block_group. |
| `residents_in_areas_with_value_pct` | Residents of areas with a defined spatial representativeness, in percent of all analyzed residents. |
| `residents_in_areas_with_value_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of residents_in_areas_with_value_pct. |
| `residents_in_areas_with_value_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of residents_in_areas_with_value_pct. |
| `representative_residents_pct` | Residents of areas with a spatial representativeness of 0.8 or higher, in percent of the residents of areas with a value. |
| `representative_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of representative_residents_pct. |
| `representative_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of representative_residents_pct. |
| `near_proportional_and_representative_residents_pct` | Residents of areas that are near-proportional (sampling rate 0.8 to 1.25 times the statewide rate) and representative, in percent of the residents of areas with a value (column Both). |
| `near_proportional_and_representative_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of near_proportional_and_representative_residents_pct. |
| `near_proportional_and_representative_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of near_proportional_and_representative_residents_pct. |
| `near_proportional_only_residents_pct` | Residents of areas that are near-proportional and not representative, in percent. |
| `near_proportional_only_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of near_proportional_only_residents_pct. |
| `near_proportional_only_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of near_proportional_only_residents_pct. |
| `representative_only_residents_pct` | Residents of areas that are representative and not near-proportional, in percent. |
| `representative_only_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of representative_only_residents_pct. |
| `representative_only_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of representative_only_residents_pct. |
| `neither_residents_pct` | Residents of areas that meet neither criterion, in percent. |
| `neither_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of neither_residents_pct. |
| `neither_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of neither_residents_pct. |
| `exactly_one_residents_pct` | Residents of areas that meet exactly one of the two criteria, in percent. |
| `exactly_one_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of exactly_one_residents_pct. |
| `exactly_one_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of exactly_one_residents_pct. |

Rounding in the paper: one decimal (estimates and interval ends).

Stored rounded as the tables of the paper print these values: `residents_in_areas_with_value_pct`, `representative_residents_pct`, `near_proportional_and_representative_residents_pct`, `near_proportional_only_residents_pct`, `representative_only_residents_pct`, `neither_residents_pct`, `exactly_one_residents_pct` with the interval ends in the county rows with one decimal.

### `table_S03b_mean_and_correlation.csv`

Table S3, lower part. Mean spatial representativeness and its correlation with the sampling rate, each with its interval. 9 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: county, census_tract or block_group. |
| `mean_spatial_representativeness` | Resident-weighted mean of spatial representativeness over the areas with a value (0 to 1). |
| `mean_spatial_representativeness_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of mean_spatial_representativeness. |
| `mean_spatial_representativeness_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of mean_spatial_representativeness. |
| `correlation_with_sampling_rate` | Resident-weighted Spearman correlation between sampling rate and spatial representativeness across the areas with a value. |
| `correlation_with_sampling_rate_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of correlation_with_sampling_rate. |
| `correlation_with_sampling_rate_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of correlation_with_sampling_rate. |

Rounding in the paper: mean three decimals; correlation two decimals (estimates and interval ends).

### `table_S03_note_adjusted_correlation.csv`

Table S3, note (and the main text). Census-tract correlations after adjustment for population density and county. 3 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas (census_tract). |
| `adjusted_correlation_with_sampling_rate` | Correlation between sampling rate and spatial representativeness across census tracts after adjustment for population-density rank and county. |
| `adjusted_correlation_with_sampling_rate_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of adjusted_correlation_with_sampling_rate. |
| `adjusted_correlation_with_sampling_rate_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of adjusted_correlation_with_sampling_rate. |

Rounding in the paper: two decimals.

### `table_S04_thresholds.csv`

Table S4. Residents in areas that are both near-proportional and representative as the threshold changes. 45 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: county, census_tract or block_group. |
| `threshold` | Threshold c: an area counts when its sampling rate lies between c and 1/c times the statewide rate and its spatial representativeness is c or more (the paper uses 0.80). |
| `near_proportional_and_representative_residents_pct` | Residents of the areas that count, in percent of the residents of areas with a defined spatial representativeness. |

Rounding in the paper: one decimal; thresholds two decimals.

Stored rounded as the tables of the paper print these values: `near_proportional_and_representative_residents_pct` in the county rows with one decimal.

### `table_S05_factors.csv`

Table S5. The ten factors of the regression models (text of the table in the paper, without the citation marks). 10 rows.

| Column | Definition |
|---|---|
| `group` | Group of the factor: built_environment or population. |
| `factor` | Name of the factor in the files of this folder. |
| `label` | Name of the factor in the paper. |
| `definition` | Definition of the factor. |
| `source` | Data source of the factor. |

Rounding in the paper: no numbers.

### `table_S06_estimates.csv`

Table S6. Ten-factor models of the discrepancy at census-tract and block-group scales: one row per dataset, scale and factor. The census-tract rows are the rows of main/table2_estimates.csv. 60 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `group` | Group of the factor: built_environment or population. |
| `factor` | Factor: population_density, building_density, multifamily_housing, residential_land_share, distance_to_coast, non_white_share, aged_65_or_older, bachelors_degree, poverty or no_home_internet (definitions in table_S05_factors.csv). |
| `estimate` | Average change in the discrepancy per one-standard-deviation increase in the factor (resident-weighted fractional-logit model of one dataset at one scale). |
| `se` | Standard error of the estimate, clustered by county. |
| `ci_low` | Lower end of the 95% interval from standard errors clustered by county. |
| `ci_high` | Upper end of the 95% interval from standard errors clustered by county. |
| `p` | P value of the estimate. |
| `q` | Benjamini-Hochberg adjusted P value within the model (bold in Table 2 when below 0.05). |
| `n_areas` | Number of areas in the model. |
| `n_counties` | Number of counties (clusters) in the model. |

Rounding in the paper: estimate and interval ends four decimals (a negative value that rounds to zero keeps its minus sign); q three decimals, printed as <0.001 below 0.001; areas with a thousands separator.

### `table_S07_robustness.csv`

Table S7. Sign and significance of each factor in the reported model and in seven robustness models. 30 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `group` | Group of the factor: built_environment or population. |
| `factor` | Factor: population_density, building_density, multifamily_housing, residential_land_share, distance_to_coast, non_white_share, aged_65_or_older, bachelors_degree, poverty or no_home_internet (definitions in table_S05_factors.csv). |
| `sign_reported` | Sign of the estimate (positive or negative) in the reported census-tract model (Table S6). |
| `significant_reported` | True when q is below 0.05 in the reported census-tract model (Table S6) (the table prints the sign in parentheses when False). |
| `sign_model_1` | Sign of the estimate (positive or negative) in robustness model 1, Moran eigenvector filtering (census tracts). |
| `significant_model_1` | True when q is below 0.05 in robustness model 1, Moran eigenvector filtering (census tracts) (the table prints the sign in parentheses when False). |
| `sign_model_2` | Sign of the estimate (positive or negative) in robustness model 2, county indicators in place of county means (counties with at least 10 census tracts). |
| `significant_model_2` | True when q is below 0.05 in robustness model 2, county indicators in place of county means (counties with at least 10 census tracts) (the table prints the sign in parentheses when False). |
| `sign_model_3` | Sign of the estimate (positive or negative) in robustness model 3, unweighted. |
| `significant_model_3` | True when q is below 0.05 in robustness model 3, unweighted (the table prints the sign in parentheses when False). |
| `sign_model_4` | Sign of the estimate (positive or negative) in robustness model 4, weighted least squares on the signed difference between the sampling-rate rank and the spatial-representativeness rank. |
| `significant_model_4` | True when q is below 0.05 in robustness model 4, weighted least squares on the signed difference between the sampling-rate rank and the spatial-representativeness rank (the table prints the sign in parentheses when False). |
| `sign_model_5` | Sign of the estimate (positive or negative) in robustness model 5, two-part model, probability that the discrepancy is above 0. |
| `significant_model_5` | True when q is below 0.05 in robustness model 5, two-part model, probability that the discrepancy is above 0 (the table prints the sign in parentheses when False). |
| `sign_model_6` | Sign of the estimate (positive or negative) in robustness model 6, two-part model, level of the discrepancy where it is above 0. |
| `significant_model_6` | True when q is below 0.05 in robustness model 6, two-part model, level of the discrepancy where it is above 0 (the table prints the sign in parentheses when False). |
| `sign_model_7` | Sign of the estimate (positive or negative) in robustness model 7, block-group scale. |
| `significant_model_7` | True when q is below 0.05 in robustness model 7, block-group scale (the table prints the sign in parentheses when False). |
| `models_same_sign_and_significant` | Number of the seven robustness models that give the sign of the reported model with q below 0.05 (last column of the table). |

Rounding in the paper: no rounding (signs and counts).

### `table_S08_model_fit.csv`

Table S8. Fit of the regression models. 12 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `model` | controls_only (cubic B-spline of the sampling-rate rank and log record count) or controls_and_ten_factors (the ten factors and their county means added). |
| `deviance_r2` | One minus the ratio of the model deviance to the null deviance. |
| `increment_over_controls_only_pct_points` | Deviance R2 of the model minus that of the controls-only model, in percentage points. |
| `residual_deviance_accounted_pct` | Share of the residual deviance of the controls-only model that the model accounts for, in percent. |
| `qic` | Quasi-likelihood information criterion (lower is better). |

Rounding in the paper: deviance_r2 three decimals; increment two decimals; residual deviance one decimal; qic one decimal with a thousands separator.

### `table_S09_deviance_by_group.csv`

Table S9. Residual deviance accounted for by each group of factors at both scales. The census-tract rows are the rows of main/table2_deviance.csv. 18 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `group` | Group of factors: built_environment, population, or all_ten_factors (their total). |
| `residual_deviance_accounted_pct` | Share of the residual deviance of the controls-only model that the factors of the group account for together with their county means, in percent (Shapley decomposition over the two groups; the two groups add up to the total). |
| `share_of_all_ten_factors_pct` | The group's share of the total accounted for by the ten factors, in percent (in parentheses in the table; 100 in the rows of the total). |

Rounding in the paper: one decimal.

### `table_S10_variance_inflation.csv`

Table S10. Variance inflation factors of the ten factors. 60 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `group` | Group of the factor: built_environment or population. |
| `factor` | Factor: population_density, building_density, multifamily_housing, residential_land_share, distance_to_coast, non_white_share, aged_65_or_older, bachelors_degree, poverty or no_home_internet (definitions in table_S05_factors.csv). |
| `vif_factors_only` | Variance inflation factor computed among the ten factors only. |
| `vif_with_county_means` | Variance inflation factor with the county means of the factors added. |

Rounding in the paper: two decimals.

### `table_S11_residual_autocorrelation.csv`

Table S11. Spatial autocorrelation of the model residuals. 6 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `n_areas` | Number of areas in the model. |
| `morans_i` | Moran's I of the Pearson residuals of the reported model, with row-standardized weights of the eight nearest areas. |
| `p` | Pseudo P value of Moran's I from 999 random permutations of the residuals over the areas. It is one-sided, in the direction of the observed value, and its smallest possible value is 0.001. |
| `n_eigenvectors` | Number of Moran eigenvectors added when the census-tract model was refitted (empty at block-group scale, where no eigenvectors were added; the table prints a dash). |
| `morans_i_with_eigenvectors` | Moran's I of the residuals of the refitted model (census tracts). |
| `p_with_eigenvectors` | The same pseudo P value for the refitted model (census tracts). Eigenvectors were added in blocks of 25 until this value was 0.05 or more, up to 300 eigenvectors. |

Rounding in the paper: Moran's I four decimals; P values three decimals; areas with a thousands separator.

### `table_S12_jackknife.csv`

Table S12. Estimates of Table S6 with the clustered interval and the delete-one-county jackknife interval. 60 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `group` | Group of the factor: built_environment or population. |
| `factor` | Factor: population_density, building_density, multifamily_housing, residential_land_share, distance_to_coast, non_white_share, aged_65_or_older, bachelors_degree, poverty or no_home_internet (definitions in table_S05_factors.csv). |
| `estimate` | Estimate of Table S6. |
| `ci_low` | Lower end of the 95% interval from standard errors clustered by county. |
| `ci_high` | Upper end of the 95% interval from standard errors clustered by county. |
| `jackknife_ci_low` | Lower end of the 95% interval from the delete-one-county jackknife. |
| `jackknife_ci_high` | Upper end of the 95% interval from the delete-one-county jackknife. |
| `se_ratio` | Jackknife standard error divided by the clustered standard error. |
| `n_counties` | Number of counties in the model (given in the block heads of the table). |

Rounding in the paper: estimates and interval ends four decimals (a negative value that rounds to zero keeps its minus sign); se_ratio two decimals.

### `table_S13_alternative_versions.csv`

Table S13. Estimates for residential land share when the model of Table S6 is refitted with alternative versions of spatial representativeness, for Gravy and Unacast. 28 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `version` | Code of the version in the table: A0 (as reported), R1, R2, U1, U2, U3 or U4. |
| `version_label` | Description of the version (text of the table). |
| `n_areas` | Number of areas in the model of the version. |
| `residents_retained_pct` | Residents of the areas of the version in percent of the residents of the reported model. |
| `factor` | Factor of the estimate (residential_land_share). |
| `estimate` | Estimate for residential land share: average change in the discrepancy per one-standard-deviation increase. |
| `ci_low` | Lower end of the 95% interval from standard errors clustered by county. |
| `ci_high` | Upper end of the 95% interval from standard errors clustered by county. |
| `jackknife_ci_low` | Lower end of the 95% interval from the delete-one-county jackknife. |
| `jackknife_ci_high` | Upper end of the 95% interval from the delete-one-county jackknife. |
| `largest_absolute_population_estimate` | Largest absolute estimate among the five population factors. |

Rounding in the paper: estimates and interval ends four decimals; residents_retained_pct two decimals; areas with a thousands separator.

Stored rounded as the tables of the paper print these values: `residents_retained_pct` in every row with two decimals.

### `table_S14_versions_without_model.csv`

Table S14. Spatial representativeness computed in four ways, without any model, for Gravy and Unacast. 16 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `version` | Version of spatial representativeness, one of four: `Records, all sampled homes` (the version reported in the paper), `Records, sampled homes on residential land`, `Each home location once, all sampled homes` and `Each home location once, sampled homes on residential land`. Records: a home location with several records is counted once per record. Each home location once: it is counted once. All sampled homes: sampled homes anywhere in the area. Sampled homes on residential land: only the sampled homes on the residential land on which the reference residents are drawn. |
| `n_areas` | Number of areas with a value of the version. |
| `residents_retained_pct` | Residents of these areas in percent of the residents of the areas with a reported value. |
| `correlation_with_sampling_rate` | Resident-weighted Spearman correlation of the version with the reported sampling rate. |
| `correlation_with_sampling_rate_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of correlation_with_sampling_rate. |
| `correlation_with_sampling_rate_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of correlation_with_sampling_rate. |
| `mean_spatial_representativeness` | Resident-weighted mean of the version over the areas with a value (0 to 1). |
| `mean_spatial_representativeness_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of mean_spatial_representativeness. |
| `mean_spatial_representativeness_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of mean_spatial_representativeness. |
| `representative_residents_pct` | Residents of areas at 0.8 or more, in percent of the residents of the areas with a value. |
| `representative_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of representative_residents_pct. |
| `representative_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of representative_residents_pct. |

Rounding in the paper: correlation three decimals with its sign; mean three decimals; share one decimal; residents_retained_pct two decimals; areas with a thousands separator.

Stored rounded as the tables of the paper print these values: `residents_retained_pct` in every row with two decimals; `representative_residents_pct` with the interval ends in every row with one decimal.

### `table_S15_shared_home_locations_by_fifth.csv`

Table S15. Records at the same home location by fifth of the sampling rate, for Gravy and Unacast. Values are resident-weighted means over the areas of a fifth. 24 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `sampling_rate_fifth` | Fifth of residents by the reported sampling rate, 1 (lowest) to 5 (highest), or all (all areas). |
| `n_areas` | Number of areas. |
| `sampling_rate` | Records per 100 residents. |
| `home_locations_per_100_residents` | Distinct home locations per 100 residents. |
| `records_per_home_location` | Observed records per home location. |
| `records_per_home_location_expected_on_grid` | Records per home location when the same number of records is drawn like residents and placed on the grid nodes of the dataset, mean of five draws per census tract (census-tract scale; empty at block-group scale, where the table prints a dash). |
| `records_sharing_home_location_pct` | Records that share their home location with another record, in percent of records. |
| `records_at_home_locations_with_5_or_more_pct` | Records at home locations with 5 or more records, in percent of records. |
| `records_at_home_locations_with_20_or_more_pct` | Records at home locations with 20 or more records, in percent of records. |

Rounding in the paper: rates and records per home location two decimals; shares one decimal; areas with a thousands separator.

### `table_S16_home_locations_by_records.csv`

Table S16. Home locations grouped by their number of records, for Gravy and Unacast. 24 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: census_tract or block_group. |
| `records_at_home_location` | Group of home locations by their number of records: 1, 2 to 4, 5 to 19, 20 or more, fewer than 20, or all. |
| `home_locations` | Number of home locations in the group. |
| `home_locations_pct` | Home locations of the group in percent of the home locations of the dataset at that scale. |
| `records_pct` | Records of the group in percent of the records of the dataset at that scale. |
| `records_off_residential_land_pct` | Records of the group outside the residential polygons of the state land-use layer, in percent. |
| `records_off_residential_land_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of records_off_residential_land_pct. |
| `records_off_residential_land_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of records_off_residential_land_pct. |
| `home_locations_off_residential_land_pct` | Home locations of the group off residential land, in percent. |
| `records_on_high_density_residential_land_pct` | Records of the group on high-density residential land, in percent. |
| `records_on_high_density_residential_land_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of records_on_high_density_residential_land_pct. |
| `records_on_high_density_residential_land_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of records_on_high_density_residential_land_pct. |
| `residents_in_nine_cells_median` | Median number of residents that the population grid places in the cell of the home location and its eight neighbors. |
| `residents_in_nine_cells_median_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of residents_in_nine_cells_median. |
| `residents_in_nine_cells_median_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of residents_in_nine_cells_median. |
| `implied_residents_ratio_median` | Median of the implied residents (records at the home location divided by the sampling rate of its area) relative to the residents of the nine cells. |
| `implied_residents_ratio_median_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of implied_residents_ratio_median. |
| `implied_residents_ratio_median_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of implied_residents_ratio_median. |
| `home_locations_beyond_poisson_pct` | Home locations whose number of records has a probability below 0.001 under a Poisson distribution with mean equal to the sampling rate of the area times the residents of the nine cells, in percent. |
| `home_locations_beyond_poisson_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of home_locations_beyond_poisson_pct. |
| `home_locations_beyond_poisson_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of home_locations_beyond_poisson_pct. |

Rounding in the paper: home_locations_pct and the ratio two decimals; residents in the nine cells whole numbers; other shares one decimal; home locations with a thousands separator.

### `table_S16_note_residents_by_land_use.csv`

Table S16, note. Residents of the population grid by land use, the comparison values in the note of Table S16. 2 rows.

| Column | Definition |
|---|---|
| `state` | FL (Florida) or CA (California). |
| `residents_off_residential_land_pct` | Residents of the population grid off residential land, in percent. |
| `residents_on_high_density_residential_land_pct` | Residents of the population grid on high-density residential land, in percent. |

Rounding in the paper: one decimal.

### `figS1_panel_b.csv`

Fig. S1B. Share of residents in near-proportional areas at the three scales (points and whiskers). 21 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed, Unacast, Advan or Replica. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: county, census_tract or block_group. |
| `near_proportional_residents_pct` | Residents of areas with a sampling rate between 0.8 and 1.25 times the statewide rate, in percent of all analyzed residents. |
| `near_proportional_residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of near_proportional_residents_pct. |
| `near_proportional_residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of near_proportional_residents_pct. |

Rounding in the paper: plotted without rounding.

Stored rounded as the tables of the paper print these values: `near_proportional_residents_pct` with the interval ends in every row with one decimal. The figure was drawn from the unrounded values; the stored values differ from them by at most half a unit of their last decimal.

### `figS1_panel_c.csv`

Fig. S1C. Total variation distance at the three scales (points and whiskers). 21 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed, Unacast, Advan or Replica. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: county, census_tract or block_group. |
| `total_variation_distance` | Half the sum of the absolute differences between each area's share of records and its share of residents (0 to 1). |
| `total_variation_distance_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of total_variation_distance. |
| `total_variation_distance_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of total_variation_distance. |

Rounding in the paper: plotted without rounding.

Stored rounded as the tables of the paper print these values: `total_variation_distance` with the interval ends in every row with three decimals. The figure was drawn from the unrounded values; the stored values differ from them by at most half a unit of their last decimal.

### `figS3_panel_a.csv`

Fig. S3A. Resident-weighted distribution of spatial representativeness at the three scales (boxes, whiskers and diamonds). For a percentile, the areas with a defined value are sorted by spatial representativeness, each area is placed at the upper end of its share of the cumulative residents, and the percentile is read with linear interpolation between two areas. 9 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `scale` | Geographic scale of the areas: county, census_tract or block_group. |
| `p10` | Resident-weighted 10th percentile of spatial representativeness (lower whisker). |
| `p25` | Resident-weighted 25th percentile (lower edge of the box). |
| `median` | Resident-weighted median (line). |
| `p75` | Resident-weighted 75th percentile (upper edge of the box). |
| `p90` | Resident-weighted 90th percentile (upper whisker). |
| `mean` | Resident-weighted mean (diamond). |

Rounding in the paper: plotted without rounding.

### `figS3_panel_b.csv`

Fig. S3B. Share of residents by joint outcome across census tracts, with intervals (bars and whiskers). 12 rows.

| Column | Definition |
|---|---|
| `dataset` | Dataset: Gravy, Undisclosed or Unacast. |
| `state` | State of the dataset: FL (Florida) or CA (California). |
| `outcome` | both, near_proportional_only, representative_only or neither. |
| `residents_pct` | Residents of the census tracts with this outcome, in percent of the residents of census tracts with a defined spatial representativeness (the shares of Fig. 2B). |
| `residents_pct_ci_low` | Lower end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of residents_pct. |
| `residents_pct_ci_high` | Upper end of the 95% county-cluster percentile bootstrap interval (1,000 resamples) of residents_pct. |

Rounding in the paper: plotted without rounding.
