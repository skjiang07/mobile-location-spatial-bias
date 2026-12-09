# Code and aggregated results for "Larger samples can mask spatial biases in mobile device location data"

This package holds the code of the measures, the simulation and the regression models of the paper, and the
aggregated results that underlie its figures and tables.

## Contents

| Folder | Content |
| --- | --- |
| `measure/` | The measures of the paper as functions: sampling rate, near-proportional areas and total variation distance; spatial representativeness; representative areas and the joint outcomes of the two criteria; resident-weighted ranks, rank correlations, sampling-rate deciles and the discrepancy; county-cluster bootstrap intervals. `run_measures.py` applies them to an area-level table and writes the summary files |
| `simulation/` | The simulated census tract of Fig. 1B to D and SI Appendix, Table S17: the simulation, the script that draws Fig. 1 (with the schematic of panel A), and the figure |
| `models/` | The regression models of the discrepancy (Table 2; SI Appendix, Tables S6 to S13). `run_models.py` fits them to an area-level table and writes one file per table |
| `results/` | The aggregated results behind the tables and the summary figures of the paper, one CSV file per table or figure panel, with a data dictionary |
| `figures_tables/` | Scripts that rebuild Table 1, Table 2 and Fig. 2 from the files in `results/main/`, and their output |
| `tests/` | Software tests of the measures, the script `measure/run_measures.py`, the simulation, the models and the table and figure scripts; they need no dataset |

Every folder except `tests/` has a `README.md` with the details.

## What the package does not contain

- The mobile device location records. They are subject to data agreements and cannot be shared by the authors.
- A table with one row per county, census tract or block group. The files in `results/` hold summaries over areas
  and the simulated values of Fig. 1B to D. The maps of the SI Appendix (Fig. S1A and Fig. S2) show one value per census
  tract and are therefore not rebuilt here. `measure/run_measures.py` and `models/run_models.py` read such a table;
  `measure/README.md` and `models/README.md` describe it column by column, so the code runs on a reader's own
  table, and the tests run the functions, the two scripts and every model on random areas generated in memory.
- The scripts that read the record files and prepare the inputs of spatial representativeness (the home locations
  of each area, and the population grid on residential land). The functions in `measure/` start from these inputs,
  which `measure/README.md` lists. For the same reason SI Appendix, Tables S15 and S16, which summarize the record
  files, come with their results only, and for Table S14 the package has the alternative versions of spatial
  representativeness (arguments of the function `spatial_representativeness`) but no script that writes the table.
- The scripts that prepare the public data: the ten factors of the regression models, the population grid and the
  land-use layers. `results/si/table_S05_factors.csv` gives the definition and the source of every factor, and the
  last section lists the public data.
- The scripts that draw the figures of the SI Appendix (Fig. S1 to Fig. S3) and that typeset its tables. The values
  behind Fig. S1B and C, Fig. S3 and every table of the SI Appendix are in `results/si/`.
- A file for a few numbers that appear only in the running text or in a figure caption of the paper: the
  residents of the areas excluded from the analysis, the areas without records and their residents, the number of
  counties that hold the census tracts of Fig. 2, and the number of census tracts with a discrepancy of 0
  (`results/README.md`, "Not included").

## Requirements

Python with numpy, scipy, pandas, statsmodels, patsy and matplotlib; libpysal and esda for Moran's I and the
eigenvector filtering in `models/`. The results of the paper were computed with Python 3.10.14 and the versions in
`requirements.txt`:

```
pip install -r requirements.txt
```

The tests also pass with Python 3.12, scipy 1.13, pandas 2.2, statsmodels 0.14 and patsy 0.5; the six tests that
need esda were run with the versions of the paper only. The functions of the measures need only numpy and scipy
(`measure/run_measures.py` also needs pandas), the two table scripts need only the Python standard library, and
Fig. 1 and Fig. 2 are set in Arial.

## How to run

From the top folder of the package (the folder of this file):

```
python -B tests/test_measure.py           # 29 tests, about one second
python -B tests/test_run_measures.py      # 18 tests, about 5 to 10 seconds
python -B tests/test_simulation.py        # 16 tests, about 15 seconds
python -B tests/test_models.py            # 26 tests, about 15 seconds
python -B tests/test_figures_tables.py    # 7 tests, about one second

python -B figures_tables/make_table1.py   # Table 1
python -B figures_tables/make_table2.py   # Table 2
python -B figures_tables/make_fig2.py     # Fig. 2

python -B simulation/simulate_tract.py    # the simulation behind Fig. 1B to D and Table S17, two to four minutes
python -B simulation/draw_fig1.py         # Fig. 1

python -B measure/run_measures.py --input <area-level table> --out <folder>
python -B models/run_models.py --input <area-level table> --out <folder>
```

The scripts find their files relative to their own location, so they can be started from any folder. The test
files are plain scripts that print one line per test; pytest collects them as well (`python -B -m pytest tests`). A
test that needs a library that is not installed is reported as skipped: six tests of `test_models.py` need
libpysal and esda, and one test of `test_figures_tables.py` needs matplotlib.

The last two commands need an area-level table, which is not part of the package (see above).
`measure/run_measures.py` writes the files of Table 1, Fig. 2 and SI Appendix, Fig. S1B and C, Fig. S3 and Tables S2
to S4; its options are `--resamples` (1,000 by default), `--seed` and `--areas`. With `--areas` it also writes one
row per area with the sampling rate, the two ranks and the discrepancy, from which the table of the models is
prepared (`measure/README.md`, "On to the regression models"). `models/run_models.py` needs about 1,200 census
tracts or more per dataset with its default options; for a smaller table pass `--eigenvectors` with a smaller number
(`models/README.md`, "Size of the table").

## Which file belongs to which figure or table

| Item of the paper | Aggregated results | Code |
| --- | --- | --- |
| Fig. 1 | `results/main/fig1_simulated_tract/` (B to D; A is a schematic) | `simulation/simulate_tract.py`, `simulation/draw_fig1.py`, `simulation/icons.py` |
| Table 1 | `results/main/table1_sampling_rate.csv`, `results/main/table1_spatial_representativeness.csv` | `measure/sampling_rate.py`, `measure/joint_outcomes.py`, `measure/ranks.py`, `measure/bootstrap.py`; `measure/run_measures.py`; `figures_tables/make_table1.py` |
| Fig. 2 | `results/main/fig2_panel_a.csv`, `results/main/fig2_panel_b.csv` | Panel A: deciles in `measure/ranks.py`; panel B: `measure/joint_outcomes.py`; `measure/run_measures.py`; `figures_tables/make_fig2.py` |
| Table 2 | `results/main/table2_estimates.csv`, `results/main/table2_deviance.csv`, `results/main/table2_models.csv` | `models/`; `figures_tables/make_table2.py` |
| Fig. S1 | Panels B and C: `results/si/figS1_panel_b.csv`, `results/si/figS1_panel_c.csv`. Panel A is a map | `measure/sampling_rate.py`, `measure/bootstrap.py`; `measure/run_measures.py` |
| Fig. S2 | Maps; not included | |
| Fig. S3 | `results/si/figS3_panel_a.csv`, `results/si/figS3_panel_b.csv` | `measure/joint_outcomes.py`; `measure/run_measures.py` |
| Table S1 | `results/si/table_S01_datasets.csv` | `measure/sampling_rate.py` (statewide sampling rate). `measure/run_measures.py` writes no file of this name; the numbers of the table are in two of its files (`measure/README.md`) |
| Tables S2 to S4 | `results/si/table_S02_*.csv` to `results/si/table_S04_*.csv` | `measure/sampling_rate.py`, `measure/joint_outcomes.py`, `measure/ranks.py`, `measure/bootstrap.py`; `measure/run_measures.py` |
| Table S5 | `results/si/table_S05_factors.csv` (definitions and sources of the ten factors) | |
| Tables S6 to S13 | `results/si/table_S06_*.csv` to `results/si/table_S13_*.csv` | `models/` |
| Table S14 | `results/si/table_S14_versions_without_model.csv` | `measure/` (the alternative versions are arguments of `spatial_representativeness`; no script writes the table) |
| Tables S15 and S16 | `results/si/table_S15_*.csv`, `results/si/table_S16_*.csv` | Summaries of the record files; results only |
| Table S17 | `results/si/table_S17_simulated_sets.csv` | `simulation/simulate_tract.py` |

`results/README.md` defines every column of these files and gives the rounding with which the paper prints each
value. The three files of the simulation (the two files in `results/main/fig1_simulated_tract/` and the file of
Table S17) are the exception: `simulation/README.md` defines their columns and keys.

## What a rerun gives

- The files in `results/` hold unrounded values, except some that they store rounded as the tables of the paper
  print them: every value of the upper part of Table 1, of SI Appendix, Table S2 and of SI Appendix, Fig. S1B and
  C; the shares at the county scale of the lower part of Table 1 and of Tables S3 and S4; the residents retained in
  Tables S13 and S14; and the shares of representative residents of Table S14 (`results/README.md` names them under
  "Stored rounded"). `measure/run_measures.py` and `models/run_models.py` write every value unrounded; the
  comparisons with the stored files in the next bullets rounded these values in the same way first.
- `figures_tables/` rebuilds Table 1, Table 2 and Fig. 2 from the files in `results/main/`. The files in
  `figures_tables/output/` were written by these scripts; a rerun writes the same files.
- `simulation/` uses fixed seeds. With the versions in `requirements.txt`, a rerun writes the stored numbers again,
  and `draw_fig1.py` draws the stored figure from them. `simulate_tract.py --table` rebuilds the two CSV files of
  the simulation from the stored `example_sets.json` without running the simulation.
- `measure/run_measures.py` writes one file per table or figure panel, with the names of the files in `results/`
  and the columns of these files first. With the area-level tables of the paper it writes the stored estimates
  (checked on the census-tract rows of the stored results; absolute differences below 1e-12). Its intervals come
  from new resamples and differ from the stored interval ends within Monte Carlo error (in that check by 2 percent
  of the stored interval width on average and by 8.7 percent at most). A second run with the same seed writes the
  same bytes. A run on a table of the size of the paper's takes less than a minute.
- `models/run_models.py` writes one file per table. Eleven of its thirteen output files have a file of the same
  name in `results/`, with the columns of that file first; the other two hold the estimates behind SI Appendix,
  Tables S7 and S13. With the area-level tables of the paper the code reproduces the estimates of Tables 2 and S6
  to S13 (absolute differences below 1e-8). A run on the tables of the paper takes one to three minutes.
- Two steps of the measures rest on random draws: the reference samples behind spatial representativeness and the
  resamples behind the bootstrap intervals. With a fixed seed, a function returns the same numbers on every run.
  With another seed or another order of the random calls, these numbers differ within Monte Carlo error.

## License

The files in `results/` (the aggregated results and their data dictionary) and the tables and figures in
`figures_tables/output/` and `simulation/output/` are licensed under the Creative Commons Attribution 4.0
International License, CC BY 4.0 (`LICENSE-results.md`). Every other file, that is the code, the tests and the
other documentation, is licensed under the MIT License (`LICENSE`).

## Public data used in the paper

The paper combines the datasets with public data, which it cites:

- American Community Survey 2020-2024 five-year estimates and 2025 TIGER/Line shapefiles (U.S. Census Bureau);
- WorldPop constrained population counts at 3 arc-seconds, release R2025A v1, for 2022
  (https://doi.org/10.5258/SOTON/WP00839);
- the statewide land use and land cover layer of the Florida Department of Environmental Protection, and the
  California general plan land use layer;
- OpenStreetMap building features.

Home locations were inferred with GHOST (https://arxiv.org/abs/2605.20429). The reference lists of the paper and
of its SI Appendix give the addresses of the other sources. The ten factors of the regression models and their
sources are listed in `results/si/table_S05_factors.csv`.
