# Simulated census tract of Fig. 1

Fig. 1B to D and SI Appendix, Table S17 illustrate spatial representativeness in a simulated census tract with
4,000 residents. Every point in them is simulated; no dataset is read. The simulation is described in SI Appendix,
Supplementary Methods ("Simulated census tract of Fig. 1"). Fig. 1A is a schematic of the two measures: its points
and cells are invented, are not drawn to scale and do not come from the simulation.

## Run

From this folder (or from anywhere; the scripts find their files relative to their own location):

```
python -B simulate_tract.py      # two to four minutes; writes the three result files
python -B draw_fig1.py           # about 20 seconds; draws Fig. 1 (B to D from example_sets.json)
```

`simulate_tract.py --table` only rebuilds the two CSV files from the stored `example_sets.json`.

The scripts need `numpy`, `scipy` and, for the figure, `matplotlib` and the Arial font. The measure itself is
imported from `../measure/spatial_representativeness.py`, so the simulation uses the same functions as any other
application of the measure. Every random stream has a fixed seed: a rerun writes the same numbers. The stored
files were written with Python 3.10, numpy 1.26, scipy 1.15 and matplotlib 3.10.

## Files

| File | Content |
| --- | --- |
| `simulate_tract.py` | The tract, the simulated sets of records and their summaries |
| `draw_fig1.py` | Fig. 1: the schematic of panel A, and panels B to D from `example_sets.json` |
| `icons.py` | The house, the people and the two color scales of the schematic in Fig. 1A (matplotlib only) |
| `output/fig1.pdf`, `output/fig1.png` | The figure (vector, and 600 dpi), without metadata |
| `../results/main/fig1_simulated_tract/example_sets.json` | The tract, the sets of records drawn in Fig. 1B and C and the summaries of all simulated cases |
| `../results/main/fig1_simulated_tract/simulation_summary.csv` | One row per simulated case |
| `../results/si/table_S17_simulated_sets.csv` | The values behind SI Appendix, Table S17, one row per printed entry |

The JSON file is the output of the simulation. The two CSV files are built from it and hold the same numbers
under the column names below. All numbers are stored at full precision; coordinates of points are stored with two
decimals (centimeters). Distances and coordinates are in meters. The sampling rate is in records per 100
residents. The two shares (`share_of_sets_below_0_8` and `share_added_at_sampled_home_locations`) are fractions
between 0 and 1, not percentages. Both CSV files are UTF-8 with line feeds; whole numbers are written without a
decimal point, and an empty cell means that the column does not apply to the row.

A simulated case is a rule for drawing a set of records. Each case has 10,000 simulated sets, and for each set
spatial representativeness is min(r / h, h / r), where r is the mean distance from a record to its five nearest
other records and h is the same distance for reference residents, the mean over 10,000 reference samples with as
many points as the set has records.

### `simulation_summary.csv`

44 rows: the 27 cases of Fig. 1D, the ten arrangements of 240 records, records drawn like residents for five
small numbers of records, and records spread evenly over the tract for two other resident gradients.

| Column | Definition |
| --- | --- |
| `id` | Short name of the case. `grow_<share>_<rate>`: a case of Fig. 1D with that share of added records at sampled home locations and that sampling rate. `like_residents`, `loc_160`, `loc_120`, `loc_96`, `loc_80`, `densest_half`, `even_tract`, `even_land`, `outside_densest`, `even_loc_140`: the ten arrangements of 240 records. `like_residents_<n>`: n records drawn like residents. `even_tract_decay_<d>`: records spread evenly over the tract, residents with a decay length of d meters. |
| `fig1_panel` | Panel of Fig. 1 that shows the case ("B, first map" to "B, fourth map", "D", or "C and D"); empty if the case is not in the figure. |
| `case` | Description of the case. For the ten arrangements it is the label printed in the upper part of Table S17. |
| `records` | Number of records in each simulated set. |
| `sampling_rate` | Records per 100 residents: 100 x `records` / 4,000. |
| `share_added_at_sampled_home_locations` | Cases of Fig. 1D only: the share (0, 0.5 or 1) of the records added to the 120 starting records that fall on home locations already in the set; the other added records are new home locations drawn like residents. |
| `same_sets_as` | `id` of the case with the same sets of records, where two cases are the same; such a case is simulated once and both rows hold the same numbers. Empty otherwise. |
| `n_sim` | Number of simulated sets of records of the case (10,000). |
| `h_m` | h for this number of records, in meters. |
| `r_m` | Mean of r over the simulated sets, in meters. |
| `spatial_representativeness` | Mean of spatial representativeness over the simulated sets. |
| `interval_low`, `interval_high` | Central 95% of spatial representativeness over the simulated sets (2.5th and 97.5th percentile). |
| `share_of_sets_below_0_8` | Share of the simulated sets with a spatial representativeness below 0.8 (0 to 1). |

### `table_S17_simulated_sets.csv`

45 rows, one per printed entry of SI Appendix, Table S17, in the order of the table. The columns `records`,
`sampling_rate`, `share_added_at_sampled_home_locations`, `h_m`, `r_m`, `spatial_representativeness`,
`interval_low`, `interval_high`, `share_of_sets_below_0_8` and `fig1_panel` are defined as in
`simulation_summary.csv`.

| Column | Definition |
| --- | --- |
| `part` | Part of the table: "arrangements of 240 records" (upper part, 10 rows), "records drawn like residents, by number of records" (middle part, 8 rows) or "records added to 120 records at 120 home locations" (lower part, 27 rows). |
| `case` | Upper part: the label of the row as the table prints it. Middle and lower part: a description of the case; the table identifies these entries by the number of records, and by the sampling rate and the share of added records. |

Rounding in the paper. Table S17 prints `h_m` and `r_m` with one decimal, `spatial_representativeness`,
`interval_low` and `interval_high` with three decimals, and `share_of_sets_below_0_8` in percent with one decimal
(the fraction times 100). Not every column is printed in every part. The upper part prints `records`,
`sampling_rate` and `h_m` once, in its heading, and `r_m`, `spatial_representativeness`, `interval_low`,
`interval_high`, `share_of_sets_below_0_8` and `fig1_panel` in its rows. The middle part prints `records`, `h_m`,
`spatial_representativeness`, `interval_low`, `interval_high` and `share_of_sets_below_0_8`. The lower part prints
`sampling_rate`, `records`, `h_m`, `spatial_representativeness`, `interval_low` and `interval_high`, with one row
per sampling rate and one column per share of added records; the note of the table names the panels of Fig. 1 that
show it. The other cells of the file are not printed: `r_m` of the middle and lower parts,
`share_of_sets_below_0_8` and `fig1_panel` of the lower part, and `sampling_rate` of the middle part. In the lower
part the three rows with 120 records (3 records per 100 residents) are the same case, because no record is added.

### `example_sets.json`

One JSON object with six keys.

`meta`: the constants of the simulation and the tract.

| Key | Definition |
| --- | --- |
| `seed` | Seed from which every random stream is derived. |
| `k` | Number of nearest other records per record (5). |
| `cell_m`, `cells_per_side`, `side_m` | Size of a population cell (100 m), cells per side of the tract (15) and side of the tract (1,500 m). |
| `residents` | Residents of the tract (4,000). |
| `scale_m`, `peak_m` | Decay length of the resident gradient (300 m) and its peak (x, y). Residents per residential cell are proportional to exp(-d / `scale_m`), where d is the distance of the cell center from the peak. |
| `strip_x_m`, `block_from_m` | Land that is not residential: the strip `strip_x_m`[0] <= x < `strip_x_m`[1], and the block with x and y of at least `block_from_m`. |
| `n_ref` | Reference samples behind each value of h in the simulation (10,000). |
| `n_ref_analysis` | Reference samples per area in the analysis of the datasets (100). |
| `n_sim` | Simulated sets of records per case (10,000). |
| `n_base` | Records, and home locations, at the start of the cases of Fig. 1C and D (120). |
| `rates` | Sampling rates of Fig. 1D, records per 100 residents. |
| `shares` | Shares of added records at sampled home locations in Fig. 1D. |
| `small` | Small numbers of records for records drawn like residents. |
| `alt_scales` | The two other decay lengths of the resident gradient, in meters. |
| `residential_cells` | Number of residential cells (174 of 225). |
| `densest_cells`, `densest_residents` | Number of the densest cells that together hold half of the residents (33), and their residents. |
| `cell_x`, `cell_y` | Lower-left corner of each of the 225 cells. |
| `cell_residents` | Residents of each cell (not whole numbers; they sum to 4,000; 0 for cells that are not residential). |
| `cell_residential`, `cell_densest` | 1 if the cell is residential land, and 1 if it is one of the densest cells; otherwise 0. |
| `h_by_records` | h for each number of records that occurs in the simulation (key: number of records). |
| `h_rel_sd_with_100_samples` | For each number of records, the standard deviation that a mean of 100 reference samples would leave in h, divided by h. |

`examples`: the sets of records that Fig. 1B and C draw.

| Key | Definition |
| --- | --- |
| `B1`, `B2`, `B3`, `B4` | The sets of records of the four maps of Fig. 1B. `B2` is the same set as `C2`. |
| `C1`, `C2`, `C3` | The sets of records of the three maps of Fig. 1C: the same 120 home locations with 120, 240 and 480 records. |
| keys of `B1` to `C3` | `xy`: coordinates of the records (one pair per record; records at the same home location repeat the pair); `value`: spatial representativeness of the set; `r` and `h`; `records`; `home_locations`: number of distinct home locations; `draw_number`: position of the set in its random stream (the first set that met the rule of selection given in the SI Appendix). |

The other four keys hold summaries of simulated cases. Every summary has the same six keys:

| Key of a summary | Column in the CSV files | Definition |
| --- | --- | --- |
| `h` | `h_m` | h for the number of records of the case. |
| `r_mean` | `r_m` | Mean of r over the simulated sets. |
| `value_mean` | `spatial_representativeness` | Mean of spatial representativeness over the simulated sets. |
| `value_lo`, `value_hi` | `interval_low`, `interval_high` | Central 95% of spatial representativeness over the simulated sets. |
| `share_below_08` | `share_of_sets_below_0_8` | Share of the simulated sets below 0.8 (0 to 1). |

| Key | Definition |
| --- | --- |
| `growth` | List of the 27 cases of Fig. 1D. Each entry has `share` (share of added records at sampled home locations), `rate` (records per 100 residents), `records` and the six keys of a summary. |
| `summary` | The ten arrangements of 240 records, by the `id` used in `simulation_summary.csv`. |
| `like_residents_by_records` | Records drawn like residents, by number of records (eight numbers: the middle part of Table S17). |
| `even_tract_by_decay_length` | Records spread evenly over the tract, by decay length of the resident gradient in meters (300 is the tract of the paper). |

Software tests of the simulation and of the three stored files are in `../tests/test_simulation.py`.
