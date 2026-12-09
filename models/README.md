# Regression models of the discrepancy

Code for the regression models of the paper (main text Table 2; SI Appendix Tables S6 to S13): for each dataset and
geographic scale, a resident-weighted fractional-logit model of the discrepancy between sampling rate and spatial
representativeness on ten built-environment and population factors.

The area-level input table is not part of this package.

## Files

| File | Content |
| --- | --- |
| `discrepancy_model.py` | Data preparation with input checks (resident-weighted standardization, county means of every factor, cubic B-spline of the sampling-rate rank with 4 degrees of freedom, log record count), the resident-weighted fractional logit with its convergence test, standard errors clustered by county, the average change in the discrepancy per one-standard-deviation increase of a factor with its standard error and interval, Benjamini-Hochberg q within a model |
| `robustness_models.py` | The seven robustness models of Table S7, Moran's I of model residuals, Moran eigenvector filtering |
| `model_diagnostics.py` | Model fit (Table S8), residual deviance accounted for by each group of factors (Shapley decomposition, Table S9), variance inflation factors (Table S10), residual Moran's I (Table S11), delete-one-county jackknife (Table S12) |
| `alternative_versions.py` | Refit of the model on an area-level table built with an alternative version of spatial representativeness (Table S13) |
| `run_models.py` | Command line: all models and one CSV file per table |

The resident-weighted ranks and the discrepancy are the functions of `../measure/ranks.py`; the model files import
them from there. Software tests on random areas generated in memory are in `../tests/test_models.py`.

## Requirements

Python 3.10 with numpy, pandas, scipy, statsmodels and patsy; libpysal and esda for Moran's I and the eigenvector
filtering. The results of the paper were computed with numpy 1.26.4, pandas 2.3.3, scipy 1.15.3, statsmodels 0.13.5,
patsy 1.0.1, libpysal 4.13.0 and esda 2.7.0.

## Use

```
python -B run_models.py --input <area-level table> --out <folder>
python -B run_models.py --input <area-level table> --out <folder> --alternative-input <area-level table of the versions>
python -B run_models.py --input <area-level table> --out <folder> --eigenvectors 100 --eigenvector-step 25
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--input` | required | CSV file with one row per area and dataset (next section) |
| `--out` | required | Folder for the output files; it is created if it does not exist |
| `--alternative-input` | none | CSV file with one row per area, dataset, scale and version of spatial representativeness (Table S13) |
| `--eigenvectors` | 300 | Largest number of Moran eigenvectors that robustness model 1 may add (300 in the paper). A census-tract table with fewer than about 1,200 areas needs a smaller number; see "Size of the table" |
| `--eigenvector-step` | 25 | Number of eigenvectors added at a time (25 in the paper); `--eigenvectors` has to be a multiple of it |

From Python, `run_models.run(areas, alternative, n_eigenvectors=300, eigenvector_step=25)` takes the same tables as
data frames and returns the output tables.

## Input: one row per area and dataset

One row per census tract or block group and dataset. Rows of one dataset at one scale form one model; they must be
complete (no missing values in the required columns).

| Column | Required | Definition |
| --- | --- | --- |
| `dataset` | yes | Name of the dataset (in the paper: Gravy, Undisclosed, Unacast) |
| `state` | no | State of the dataset (FL, CA); copied to the output |
| `scale` | yes | `census_tract` or `block_group` |
| `county` | yes | Any label of the county that contains the area (cluster of the standard errors, county means, jackknife). Read as text |
| `residents` | yes | Residents of the area (weight); above 0 |
| `records` | yes | Records of the dataset with a home location in the area; above 0. Its natural logarithm is a control |
| `rank_sampling_rate` | yes | Q: resident-weighted percentile rank (0 to 1) of the sampling rate among the areas of the dataset and scale. The rank of an area is the residents of the areas with lower values plus half the residents of the areas with the same value, divided by all residents |
| `rank_spatial_representativeness` | yes | S: the same rank for spatial representativeness |
| `discrepancy` | yes | D = max(0, Q - S) / (1 - S); the outcome (0 to 1) |
| `population_density` | yes | Natural logarithm of 1 plus residents per square mile |
| `building_density` | yes | Natural logarithm of 1 plus mapped buildings per square mile |
| `multifamily_housing` | yes | Percent of housing units in structures with two or more units |
| `distance_to_coast` | yes | Natural logarithm of 1 plus miles from the centroid of the area to the nearest coastline |
| `residential_land_share` | yes | Residential land area divided by the land area of the area (0 to 1) |
| `non_white_share` | yes | Percent of residents who are not White alone |
| `aged_65_or_older` | yes | Percent of residents aged 65 or older |
| `bachelors_degree` | yes | Percent of residents aged 25 or older with a bachelor's degree or higher |
| `poverty` | yes | Percent of residents (census tracts) or of families (block groups) below the poverty level |
| `no_home_internet` | yes | Percent of households without internet access |
| `x`, `y` | yes | Projected coordinates of the internal point of the area, in meters (in the paper: the internal point of the census tract or block group, projected to EPSG:3086 for Florida and EPSG:3310 for California). They give the eight nearest areas for Moran's I and the eigenvector filtering; the run stops without them |
| `sampling_rate`, `spatial_representativeness` | no | Records per 100 residents, and spatial representativeness of the area. The model uses their ranks only; the columns may be present |

The ranks and the discrepancy are defined on the areas of analysis, that is, on exactly the rows of the dataset and
scale in the table. `../measure/run_measures.py --areas` writes the sampling rate, the two ranks and the discrepancy
of every area; `../measure/README.md` ("On to the regression models") shows how to join the factors and how to
compute the ranks again on the areas that remain. Compute the sampling rate with
`measure.sampling_rate.sampling_rate`, that is, as 100 x (records / residents): areas with the same ratio of
records to residents then have exactly the same sampling rate and the same rank. The factors are standardized by the
code (resident-weighted mean 0 and standard deviation 1 within a dataset and scale); the columns hold the values in the
units above. The groups of factors are `built_environment` (population density, building density, multifamily housing,
residential land share, distance to coast) and `population` (the other five).

### Checks of the input

`run_models.py` stops with a `ValueError` that names the problem and, where it belongs to one model, the dataset and
the scale when

- the area-level table has no rows, a label in `dataset`, `state`, `scale` or `county` is missing, or a label in
  `scale` is not `census_tract` or `block_group` (these checks come before any model is fitted, and so do the checks
  of the labels of the table of the alternative versions in the next section);
- a required column is missing, a value of a required column is missing or infinite, or residents or records are
  not above 0 (in the table of the alternative versions, a row with a missing or infinite value in `residents`,
  `records` or a factor, or with `residents` or `records` of 0 or below, is left out of the model of its version
  instead, while a missing label stops the run; see the next section);
- the rows of a dataset have more than one state (the rows of a dataset form one model per scale; a dataset that
  covers two states needs one name per state), or a dataset that is in both tables has another state in the table
  of the alternative versions than in the area-level table (checked before any model is fitted, when both tables
  have a column `state`; the states are compared as values, so ` FL` is not `FL`, and in the Python function the
  number 12 is not the text `12`; a dataset in one table only is not compared);
- the areas of a dataset and scale lie in fewer than two counties;
- the discrepancy lies outside 0 to 1, or a rank lies outside 0 to 1;
- the ranks do not belong to the rows: the resident-weighted mean of Q or of S differs from 0.5 by more than 1e-9
  (ranks computed on exactly the rows of the table have a mean of 0.5);
- the discrepancy differs from max(0, Q - S) / (1 - S) by more than 1e-9;
- a factor has the same value in every area;
- the design matrix of the reported model has not full column rank (for example, a factor with one value per county
  equals its county mean);
- a robustness model cannot be fitted: too few areas for the eigenvectors (next section), fewer than two counties with
  at least 10 areas (model 2), or a discrepancy that is above 0 in every area, in no area, or in fewer than two
  counties (models 5 and 6).

A fit that does not converge stops the run with a `ConvergenceError` that names the dataset, the scale and the model
(see "Details of the computation"). The area-level tables of the paper pass all checks.

### Size of the table

The eigenvector filtering (robustness model 1) needs more census tracts per dataset than eigenvectors, and it uses
only eigenvectors with a positive eigenvalue: the eigenvector with eigenvalue zero is the constant vector, which the
model cannot hold beside its intercept. In tests on random areas with 300 to 3,000 areas, 22 to 30 percent of the
eigenvalues were positive. With the default of 300 eigenvectors, tables of 1,000 random test areas were refused and
tables of 1,050 or more ran, so the default needs about 1,100 to 1,200 census tracts per dataset or more. A table
that is too small is refused with a message of this kind:

```
ValueError: <dataset>, census_tract: the eigenvector filtering was asked for 300 eigenvectors, but only 205 of the
leading eigenvectors of the table with 720 areas have a positive eigenvalue; to run the models on this table,
request fewer eigenvectors (...)
```

For a smaller table, pass `--eigenvectors` with at most a fifth of the number of census tracts, as a multiple of
`--eigenvector-step` (for example `--eigenvectors 100` for 500 census tracts). The other models have no such
requirement beyond the checks above.

## Input for the alternative versions (optional): one row per area, dataset, scale and version

Columns `version`, `version_label` (optional text, copied to the output), `dataset`, `state` (optional), `scale`,
`county`, `residents`, the ten factors, and the three values of the version: `spatial_representativeness`,
`sampling_rate` (records per 100 residents) and `records` (the count that enters the model as the log count). The
rows of one dataset, scale and version form the model of that version. The version named `A0` is the reported model;
residents retained are relative to its areas (empty if the table has no version `A0`).

For each version the code keeps the areas in which `residents`, `records`, `sampling_rate` and
`spatial_representativeness` are finite and above 0 and all ten factors are finite. It leaves the other rows of the
version out of its model without an error: areas with a missing or infinite value in one of these fourteen columns,
and areas with a value of 0 or below in one of the first four (for example an area in which the version has no value
of spatial representativeness). It then recomputes the ranks, the discrepancy, the standardized factors and the
county means on the areas kept, and refits the model; `n_areas` and `residents_retained_pct` of the output show how
many areas and residents were kept. The area-level table of the reported models, whose ranks and discrepancy are
given, has to be complete instead: there a missing or infinite value in `residents`, `records` or a factor, or a
value of 0 or below in `residents` or `records`, stops the run (previous section); its columns `sampling_rate` and
`spatial_representativeness` are not used.

Before any model is fitted, the run stops with a `ValueError` if the table of the versions has no column `dataset`,
`scale` or `version`, has no rows, has a missing label in `dataset`, `state`, `scale`, `version` or `county`, has a
label in `scale` other than `census_tract` and `block_group`, has rows of one dataset in more than one state (as
in the area-level table), or gives a dataset another state than the area-level table (when both tables have a
column `state`; see the previous section). A missing column of a version (for example a factor), a version in which no area is kept,
and the checks of the model (two counties, a factor with variation, full column rank, convergence) stop the run when
the version is fitted, after the models of the area-level table; the message names the dataset, the scale and the
version.

The paper reports the versions A0, R1, R2 and U1 to U4 for Gravy and Unacast (SI Appendix, "Alternative versions of
spatial representativeness"):

| Version | `spatial_representativeness` | `sampling_rate` and `records` |
| --- | --- | --- |
| A0 | all sampled homes (reported model) | all records |
| R1 | sampled homes on residential land | all records |
| R2 | sampled homes on residential land | records of the sampled homes on residential land |
| U1 | each home location counted once | all records |
| U2 | each home location counted once | home locations, each counted once |
| U3 | each home location on residential land counted once | all records |
| U4 | each home location on residential land counted once | home locations on residential land, each counted once |

## Output: one CSV file per table

Thirteen files (eleven without `--alternative-input`). A file without rows is not written: a table with block-group
rows only, for example, gives no Table 2 and no Table S7 file. A dataset with census-tract rows only has robustness
models 1 to 6 in `table_S07_robustness_estimates.csv`, and its rows of `table_S07_robustness.csv` leave the columns of
model 7 empty (the file has no such columns if no dataset has block-group rows); `models_same_sign` and
`models_same_sign_and_significant` then count six models. Line ends are LF on every system. Eleven of the thirteen
output files have a file of the same name in `../results/`, with the columns of that file first and in the same order;
some have further columns after them, named after "then" in the table below. The file of Table S13 in `../results/`
stores `residents_retained_pct` with two decimals, as the paper prints it; the code writes it unrounded. The two files
with "estimates" in their name beyond Table 2 and Table S6, `table_S07_robustness_estimates.csv` and
`table_S13_alternative_versions_estimates.csv`, hold all estimates behind Tables S7 and S13. The paper prints their
signs (Table S7) and, of each version, the estimate of residential land share and the largest absolute estimate among
the population factors (Table S13); `../results/` has no file of these two names.

Every file starts with `dataset`, `state` (if the input has it) and, where the table has both scales, `scale`.
Datasets are in the order in which they first appear in the input, census tracts come before block groups, factors
are in the order of the tables of the paper, robustness models are in the order 1 to 7, and the version `A0` comes
before the other versions.

| File | Table | Rows and columns |
| --- | --- | --- |
| `table2_estimates.csv` | Table 2 | The census-tract rows of `table_S06_estimates.csv` |
| `table2_deviance.csv` | Table 2 | The census-tract rows of `table_S09_deviance_by_group.csv`: `group`, `residual_deviance_accounted_pct` |
| `table2_models.csv` | Table 2 | Dataset: `mean_discrepancy` (resident-weighted), `n_areas`, `n_counties` of the census-tract model |
| `table_S06_estimates.csv` | Table S6 | Dataset, scale and factor: `group`, `factor`, `estimate` (average change in the discrepancy per one-standard-deviation increase in the factor), `se` (clustered by county), `ci_low`, `ci_high` (estimate plus or minus 1.96 standard errors), `p`, `q` (Benjamini-Hochberg within the model), `n_areas`, `n_counties` |
| `table_S07_robustness.csv` | Table S7 | Dataset and factor: `group`, `factor`, `sign_reported` (`positive` or `negative`; `zero` for an estimate of exactly 0) and `significant_reported` (q < 0.05) of the reported census-tract model; `sign_model_1`, `significant_model_1` to `sign_model_7`, `significant_model_7` of the seven robustness models; `models_same_sign_and_significant` counts the robustness models with the sign of the reported model and q < 0.05; then `models_same_sign` counts those with the same sign |
| `table_S07_robustness_estimates.csv` | behind Table S7 | Dataset, robustness model (`model_number`, `model`) and factor, with the columns of Table S6 from `group` on. Models: `moran_eigenvectors` (1), `county_indicators` (2), `unweighted` (3), `signed_rank_difference` (4), `two_part_probability` (5), `two_part_level` (6), `block_group` (7). Models 4 and 5 have other outcome scales and are compared by sign and significance only |
| `table_S08_model_fit.csv` | Table S8 | Dataset, scale and `model` (`controls_only`, `controls_and_ten_factors`): `deviance_r2`, `increment_over_controls_only_pct_points`, `residual_deviance_accounted_pct` (percent of the residual deviance of the controls-only model), `qic`; then `n_areas`, `n_counties`, `n_parameters`, `deviance`, `null_deviance` |
| `table_S09_deviance_by_group.csv` | Table S9 | Dataset, scale and `group` (`built_environment`, `population`, `all_ten_factors`): `residual_deviance_accounted_pct` (Shapley decomposition over the two groups), `share_of_all_ten_factors_pct`; then `deviance_r2_pct_points` |
| `table_S10_variance_inflation.csv` | Table S10 | Dataset, scale and factor: `group`, `factor`, `vif_factors_only`, `vif_with_county_means` |
| `table_S11_residual_autocorrelation.csv` | Table S11 | Dataset and scale: `n_areas`, `morans_i` and `p` of the residuals of the reported model (Pearson residuals, row-standardized weights of the eight nearest areas, pseudo P value of 999 permutations; see "Details of the computation"); at the census-tract scale `n_eigenvectors`, `morans_i_with_eigenvectors` and `p_with_eigenvectors` after the eigenvector filtering (empty at the block-group scale) |
| `table_S12_jackknife.csv` | Table S12 | Dataset, scale and factor: `group`, `factor`, `estimate`, `ci_low`, `ci_high` (clustered by county), `jackknife_ci_low`, `jackknife_ci_high` (delete-one-county jackknife), `se_ratio` (jackknife over clustered standard error), `n_counties`; then `se`, `jackknife_se`, `jackknife_excludes_zero` |
| `table_S13_alternative_versions.csv` | Table S13 | Dataset, scale and version: `version`, `version_label` (if the input has it), `n_areas`, `residents_retained_pct`, `factor` (residential land share) with `estimate`, `ci_low`, `ci_high`, `jackknife_ci_low`, `jackknife_ci_high`, `largest_absolute_population_estimate`; then `largest_absolute_population_factor`, `n_counties`, `q` |
| `table_S13_alternative_versions_estimates.csv` | behind Table S13 | Dataset, scale, version and factor: `version`, `version_label` (if the input has it), the columns of Table S6 from `group` on, then `jackknife_se`, `jackknife_ci_low`, `jackknife_ci_high` and `residents_retained_pct` |

## Details of the computation

The paper describes the models; this section states what the code does where the paper gives no detail.

- **Knots of the spline.** The cubic B-spline of the sampling-rate rank Q has one interior knot at the median of Q
  over the areas of the model (the plain median over areas, not weighted by residents) and boundary knots at the
  smallest and the largest Q of these areas. Of its five basis functions the first is left out because the model
  has an intercept, which leaves four columns (`patsy`: `bs(Q, df=4, degree=3, include_intercept=False)`).
- **Weights.** The weight of an area is its residents divided by the mean residents of the areas of the model, so
  the weights add up to the number of areas. Estimates, standard errors, deviance R2 and the shares of the deviance
  do not depend on this scaling. The columns `deviance`, `null_deviance` and `qic` of `table_S08_model_fit.csv` do:
  with unscaled residents as weights they would be larger by the factor mean residents.
- **QIC.** -2 times the quasi-log-likelihood plus 2 times the trace of the product of the model-based information
  matrix and the covariance matrix clustered by county.
- **Convergence.** The fractional logit is fitted by iteratively reweighted least squares (statsmodels `GLM`, at
  most 200 iterations, tolerance 1e-10 on the deviance). A fit counts as converged if statsmodels reports
  convergence and one further Newton step would move every coefficient by less than 1e-6; a fit that reproduces
  the outcome exactly (a perfectly separated outcome has no finite coefficients) is refused. This is tested for
  every fit: the reported models, the controls-only models, the models of the deviance decomposition, the
  robustness models and the alternative versions. The delete-one-county refits use a plain iteratively reweighted
  least squares routine on the design matrix of the full fit and are tested with the same Newton step. If a test
  fails, the run stops with an error that names the model. No warning of statsmodels is silenced.
- **Robustness models 2 and 6 (subsets of the areas).** Model 2 uses the areas in counties with at least 10 areas,
  model 6 the areas with a discrepancy above 0. On the subset, the spline basis is computed again (knots from the Q
  of the subset), model 6 computes the county means again from the areas of the subset, and the weights are divided
  by the mean residents of the subset. Q, S, the discrepancy and the standardized factors keep the values they have
  on all areas: the ranks are not computed again and the factors are not standardized again.
- **Robustness model 5** is a logit model of the indicator "discrepancy above 0" with the same design matrix,
  weights and clustered standard errors as the reported model; its estimate is the average change in that
  probability.
- **Moran's I.** Computed on the Pearson residuals (outcome minus fitted value, divided by the square root of fitted
  value times one minus fitted value), not multiplied by the resident weights. The spatial weights link every area to
  its eight nearest areas by the distance between the points `x`, `y`, and are row-standardized (each of the eight
  has weight 1/8; the weights are not symmetric).
- **P value of Moran's I.** The pseudo P value of esda (`p_sim`) from 999 random permutations of the residuals over
  the areas: (m + 1) / 1000, where m is the number of permutations with an I at least as large as the observed I, or
  the number with a smaller I, whichever is smaller. It is one-sided in the direction of the observed I, it cannot
  be smaller than 0.001, and a strongly negative I gives a small P value as a strongly positive I does.
- **Moran eigenvectors.** Eigenvectors of the matrix C (A + A') / 2 C, where A is the binary matrix of the eight
  nearest areas (1 where the column area is among the eight nearest areas of the row area), A' its transpose and C
  the centering matrix I - 11'/n. This symmetric matrix is not the row-standardized matrix of Moran's I. The
  eigenvectors with the largest eigenvalues come first (sparse solver, tolerance 1e-6); they are added to the reported
  model in blocks until the P value of Moran's I of the residuals is at least 0.05 or all are used. The filtering
  adds at least one block: Moran's I is tested after each block, also when it is already not significant for the
  reported model.
- **Jackknife.** One county is left out at a time and the model is refitted on the design matrix of the full fit.
  The variance is (G - 1) / G times the sum over the G counties of the squared difference between the estimate
  without the county and the mean of these G estimates; the interval is the estimate of the full fit plus or minus
  1.96 jackknife standard errors.
- **Variance inflation factors.** Resident-weighted. `vif_factors_only`: each standardized factor regressed on the
  other nine. `vif_with_county_means`: on the other nine and the ten county means; the spline and the log record
  count are not among the regressors.
- **P values** are two-sided and come from the standard normal distribution. A P value below the smallest positive
  floating-point number is written as 0.

## Notes

- The six refits of Table S7, the eigenvector filtering and Table S13 use the census-tract rows (Table S13: both
  scales); model 7 of Table S7 is the reported model of the block-group rows of the same dataset.
- Random numbers are used in two places, both with a fixed seed (`SEED` in `robustness_models.py`): the permutation
  test of Moran's I and the start vector of the eigenvector solver. A second run gives the same files. The
  permutation test seeds the global random generator of numpy and then sets it back to its earlier state, so a
  program that calls the functions keeps its own random numbers.
- libpysal warns when the graph of the eight nearest areas has more than one connected component. Neither Moran's I
  nor the eigenvectors need a connected graph, and this one warning is silenced.
- Runtime for the tables of the paper (18,939 census-tract rows and 51,040 block-group rows of three datasets, and
  the 28 models of Table S13): one to three minutes on a laptop with two threads
  (`OPENBLAS_NUM_THREADS=2`).
- With the area-level tables of the paper, this code reproduces the estimates of Tables 2 and S6 to S13
  (absolute differences below 1e-8).
- `../tests/test_models.py` (26 tests, about 15 seconds) compares the functions of this folder with the same
  quantities computed a second time inside the tests, checks the errors listed above, and runs the command line on a
  small random table written to a temporary folder. Six of the tests need libpysal and esda and are reported as
  skipped without them.
