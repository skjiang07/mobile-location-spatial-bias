"""Rebuild Table 1 (sampling rate and spatial representativeness at three geographic scales).

    python -B make_table1.py

Reads   ../results/main/table1_sampling_rate.csv
        ../results/main/table1_spatial_representativeness.csv
Writes  output/table1_upper_part.csv   upper part of the table (sampling rate), values rounded as in the paper
        output/table1_lower_part.csv   lower part of the table (spatial representativeness), rounded as in the paper
        output/table1.tex              the table in LaTeX, with its note

Every number is rounded once, from the value in the result files (unrounded, except every value of the upper part
and the county-scale shares of the lower part, which are stored as the paper prints them; README.md, "Rounding").
Only the Python standard library is used.
"""
from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "main"
OUTPUT = HERE / "output"

ORDER = [("Gravy", "FL"), ("Undisclosed", "FL"), ("Unacast", "CA"), ("Advan", "FL"), ("Advan", "CA"),
         ("Replica", "FL"), ("Replica", "CA")]                       # row order of the upper part
HOME = [("Gravy", "FL"), ("Undisclosed", "FL"), ("Unacast", "CA")]    # datasets with home locations (lower part)
SCALES = ["county", "census_tract", "block_group"]
SCALE_HEAD = {"county": "County", "census_tract": "Census tract", "block_group": "Block group"}
STATE_NAME = {"FL": "Florida", "CA": "California"}
RESAMPLES = 1000                                                      # bootstrap resamples behind every interval


def read(name: str) -> dict:
    """Rows of a result file, keyed by (dataset, state, scale)."""
    with open(RESULTS / name, newline="", encoding="utf-8") as fh:
        return {(r["dataset"], r["state"], r["scale"]): r for r in csv.DictReader(fh)}


def tex_number(value: float, decimals: int) -> str:
    """A number with a fixed number of decimals and a minus sign in math mode."""
    text = f"{abs(value):.{decimals}f}"
    return ("$-$" + text) if value < 0 else text


def head(width: str, text: str, span: int = 1, last: bool = False) -> str:
    """A centered, bottom-aligned column head of fixed width."""
    end = "@{}" if last else ""
    return rf"\multicolumn{{{span}}}{{>{{\centering\arraybackslash}}b{{{width}}}{end}}}{{{text}}}"


def wide(text: str, last: bool = False) -> str:
    """A centered cell over two of the twelve columns (upper part)."""
    return rf"\multicolumn{{2}}{{c{'@{}' if last else ''}}}{{{text}}}"


def series(items: list) -> str:
    return ", ".join(items[:-1]) + ", and " + items[-1]


def main() -> None:
    rate = read("table1_sampling_rate.csv")
    rep = read("table1_spatial_representativeness.csv")

    # ---- rounded values
    upper = {}
    for ds, st in ORDER:
        for sc in SCALES:
            r = rate[(ds, st, sc)]
            upper[(ds, st, sc)] = dict(near=f"{float(r['near_proportional_residents_pct']):.1f}",
                                       tvd=f"{float(r['total_variation_distance']):.3f}")
    lower = {}
    for ds, st in HOME:
        for sc in SCALES:
            r = rep[(ds, st, sc)]
            lower[(ds, st, sc)] = dict(
                mean=f"{float(r['mean_spatial_representativeness']):.2f}",
                rep=f"{float(r['representative_residents_pct']):.1f}",
                both=f"{float(r['near_proportional_and_representative_residents_pct']):.1f}",
                rho=float(r["correlation_with_sampling_rate"]), lo=float(r["correlation_ci_low"]),
                hi=float(r["correlation_ci_high"]), areas=int(r["n_areas"]),
                with_value=float(r["residents_in_areas_with_value_pct"]))

    # ---- the two parts as CSV files
    OUTPUT.mkdir(exist_ok=True)
    with open(OUTPUT / "table1_upper_part.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["dataset"] + [f"near_proportional_residents_pct_{sc}" for sc in SCALES]
                   + [f"total_variation_distance_{sc}" for sc in SCALES])
        for ds, st in ORDER:
            w.writerow([f"{ds}, {st}"] + [upper[(ds, st, sc)]["near"] for sc in SCALES]
                       + [upper[(ds, st, sc)]["tvd"] for sc in SCALES])
    with open(OUTPUT / "table1_lower_part.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        names = ["mean_spatial_representativeness", "representative_residents_pct",
                 "near_proportional_and_representative_residents_pct", "correlation_with_sampling_rate"]
        w.writerow(["dataset"] + [f"{n}_{sc}" for n in names for sc in SCALES])
        for ds, st in HOME:
            v = [lower[(ds, st, sc)] for sc in SCALES]
            w.writerow([f"{ds}, {st}"] + [x["mean"] for x in v] + [x["rep"] for x in v] + [x["both"] for x in v]
                       + [f"{x['rho']:.2f}" for x in v])

    # ---- facts for the note
    with_value = [v["with_value"] for v in lower.values()]
    county = {ds: lower[(ds, st, "county")] for ds, st in HOME}
    counties = sorted(v["areas"] for v in county.values())
    fine = [v for (ds, st, sc), v in lower.items() if sc != "county"]
    if not all((v["lo"] > 0) == (v["hi"] > 0) for v in fine):
        raise SystemExit("a census-tract or block-group correlation interval includes zero: the note needs a new sentence")
    areas = {}
    for st in STATE_NAME:
        for sc in SCALES:
            n = {int(r["n_areas"]) for (ds, s, c), r in rate.items() if s == st and c == sc}
            if len(n) != 1:
                raise SystemExit(f"the datasets of {st} do not have the same number of areas at scale {sc}")
            areas[(st, sc)] = n.pop()

    # ---- LaTeX. All columns have fixed widths (TeX points): the first column, then twelve columns.
    w0, wcol, sep = 57.0, 33.9, 2.0
    w1 = f"{wcol:.1f}pt"
    w6 = f"{6 * wcol + 10 * sep:.1f}pt"
    w3 = f"{3 * wcol + 4 * sep:.1f}pt"
    L = [r"\begin{table*}[t!]", r"\centering",
         r"\caption{Sampling rate and spatial representativeness at county, census-tract, and block-group scales.}",
         r"\label{tab:measures}",
         rf"\setlength{{\tabcolsep}}{{{sep:.0f}pt}}",
         rf"\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{{w0:.0f}pt}}*{{12}}{{>{{\centering\arraybackslash}}p{{" + w1 + r"}}@{}}",
         r"\toprule",
         r"\multicolumn{13}{@{}l}{\textbf{Sampling rate}} \\[1pt]",
         " & " + head(w6, r"Residents in near-proportional areas (\%)", 6) + " & "
         + head(w6, "Total variation distance", 6, last=True) + r" \\",
         r"\cmidrule(lr){2-7}\cmidrule(l){8-13}",
         "Dataset & " + " & ".join(wide(SCALE_HEAD[sc], last=(i == 5)) for i, sc in enumerate(SCALES * 2)) + r" \\",
         r"\midrule"]
    for ds, st in ORDER:
        cells = [wide(upper[(ds, st, sc)]["near"]) for sc in SCALES]
        cells += [wide(upper[(ds, st, sc)]["tvd"], last=(sc == SCALES[-1])) for sc in SCALES]
        L.append(f"{ds}, {st} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule",
          r"\multicolumn{13}{@{}l}{\textbf{Spatial representativeness}} \\[1pt]",
          " & " + head(w3, "Mean", 3) + " & " + head(w3, r"Residents in representative\newline areas (\%)", 3) + " & "
          + head(w3, r"Residents in near-proportional\newline and representative areas (\%)", 3) + " & "
          + head(w3, "Correlation with the sampling rate", 3, last=True) + r" \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}",
          "Dataset & " + " & ".join(head(w1, SCALE_HEAD[sc], last=(i == 11)) for i, sc in enumerate(SCALES * 4)) + r" \\",
          r"\midrule"]
    for ds, st in HOME:
        v = [lower[(ds, st, sc)] for sc in SCALES]
        cells = [x["mean"] for x in v] + [x["rep"] for x in v] + [x["both"] for x in v] + [tex_number(x["rho"], 2) for x in v]
        L.append(f"{ds}, {st} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", ""]

    intervals = [f"{tex_number(v['lo'], 2)} to {tex_number(v['hi'], 2)} ({ds})" for ds, v in county.items()]
    intervals = "; ".join(intervals[:-1]) + "; and " + intervals[-1]
    fl = [f"{areas[('FL', sc)]:,}" for sc in SCALES]
    ca = [f"{areas[('CA', sc)]:,}" for sc in SCALES]
    note = (
        r"Near-proportional areas have a sampling rate between 0.8 and 1.25 times the statewide rate. "
        r"Total variation distance is half the sum of the absolute differences between each area's share of records and its share of residents. "
        r"Spatial representativeness requires home locations and therefore covers Gravy, Undisclosed, and Unacast. "
        r"It was computed separately at each scale, and its mean is resident-weighted. "
        r"Representative areas have a spatial representativeness of 0.8 or higher. "
        r"SI Appendix, Table S4 gives the shares in near-proportional and representative areas for other thresholds. "
        r"Shares in the upper part refer to all analyzed residents. "
        rf"In the lower part, shares refer to residents of areas with a defined spatial representativeness ({min(with_value):.0f}--{max(with_value):.0f}\% of analyzed residents). "
        r"Correlation is the resident-weighted Spearman correlation between sampling rate and spatial representativeness across areas. "
        rf"The 95\% intervals of the county correlations ({counties[0]} to {counties[-1]} counties) are {intervals}. "
        r"Those of the census-tract and block-group correlations exclude zero. "
        rf"All intervals are percentile intervals from a county-cluster bootstrap with {RESAMPLES:,} resamples. "
        r"SI Appendix, Tables S2 and S3 give the interval of every estimate. "
        r"Values in the text are rounded from the unrounded estimates. "
        rf"The analysis covers {fl[0]} counties, {fl[1]} census tracts, and {fl[2]} block groups in Florida, and {series(ca)} in California. "
        r"Replica counts synthetic households calibrated to census data and is shown as a reference. FL, Florida. CA, California."
    )
    L += [r"\vspace{3pt}", r"\begin{minipage}{\textwidth}",
          r"\addtabletext{\leftskip=0pt \sffamily " + note + r"\par}", r"\end{minipage}", r"\end{table*}"]
    (OUTPUT / "table1.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("written: output/table1_upper_part.csv, output/table1_lower_part.csv, output/table1.tex")


if __name__ == "__main__":
    main()
