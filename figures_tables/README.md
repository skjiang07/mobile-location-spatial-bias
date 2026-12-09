# Tables and Fig. 2 of the main text

The three scripts rebuild Table 1, Table 2 and Fig. 2 of the paper from the aggregated results in `../results/main/`. They read nothing else.

| Script | Reads (`../results/main/`) | Writes (`output/`) |
|---|---|---|
| `make_table1.py` | `table1_sampling_rate.csv`, `table1_spatial_representativeness.csv` | `table1_upper_part.csv`, `table1_lower_part.csv`, `table1.tex` |
| `make_table2.py` | `table2_estimates.csv`, `table2_deviance.csv`, `table2_models.csv` | `table2.csv`, `table2.tex` |
| `make_fig2.py` | `fig2_panel_a.csv`, `fig2_panel_b.csv` | `fig2.pdf`, `fig2.png` |

## How to run

```
python -B make_table1.py
python -B make_table2.py
python -B make_fig2.py
```

The scripts can be started from any folder; they find `../results/main/` from their own location. The two table scripts need Python 3.8 or later and only the standard library. `make_fig2.py` also needs matplotlib.

## Output

- The CSV files hold the tables as the paper prints them, one row per row of the table, with the values rounded as in the paper (`table1_upper_part.csv`: sampling rate; `table1_lower_part.csv`: spatial representativeness). In `table2.csv` an asterisk after a cell marks an estimate that is bold in the paper (q < 0.05).
- The `.tex` files hold each table as the LaTeX float of the paper, with its note. They use the table commands of the journal template (`\addtabletext`) and the `booktabs` and `array` packages. The numbers in the notes are computed from the result files.
- `fig2.pdf` is the vector figure (17.8 cm wide) and `fig2.png` is the same figure at 600 dpi. Both are saved without a creation date, so a rerun gives the same files.

## Rounding

Every number is rounded once, from the value in the result files: percentages to one decimal; total variation distance, model estimates and the mean discrepancy to three decimals; mean spatial representativeness and correlations to two decimals. These values are unrounded, except every value of the upper part of Table 1 and the county-scale shares of its lower part, which the result files store as the tables of the paper print them, so that rounding them again leaves them as they are. The note of Table 1 gives the range of the residents in areas with a value in whole percentages, rounded from the stored values. A negative value that rounds to zero keeps its minus sign. A value rounded once, from the unrounded value, can differ in the last digit from a value that was rounded twice.

## Font

Fig. 2 is set in Arial. Without Arial, matplotlib uses Helvetica or DejaVu Sans, and the positions of the text change slightly; the plotted values do not change.

The files in `output/` were written by these scripts and are replaced on every run.
