"""Rebuild Table 2 (factors associated with the discrepancy across census tracts).

    python -B make_table2.py

Reads   ../results/main/table2_estimates.csv   estimates, intervals and q values of the ten factors
        ../results/main/table2_deviance.csv    residual deviance accounted for by each group of factors
        ../results/main/table2_models.csv      mean discrepancy, census tracts and counties of each model
Writes  output/table2.csv   the table with values rounded as in the paper (an asterisk marks a bold estimate, q < 0.05)
        output/table2.tex   the table in LaTeX, with its note

Every number is rounded once, from the unrounded value in the result files. Only the Python standard library is used.
"""
from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "main"
OUTPUT = HERE / "output"

DATASETS = [("Gravy", "FL"), ("Undisclosed", "FL"), ("Unacast", "CA")]
GROUPS = [("built_environment", "Built environment"), ("population", "Population")]
FACTORS = [("population_density", "Population density"), ("building_density", "Building density"),
           ("multifamily_housing", "Multifamily housing"), ("residential_land_share", "Residential land share"),
           ("distance_to_coast", "Distance to coast"), ("non_white_share", "Non-White share"),
           ("aged_65_or_older", "Aged 65 or older"), ("bachelors_degree", "Bachelor's degree"), ("poverty", "Poverty"),
           ("no_home_internet", "No home internet")]
SPACE = r"\phantom{$-$}"      # as wide as a minus sign, so that numbers with and without a sign line up


def read(name: str) -> list:
    with open(RESULTS / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def signed(value: float, decimals: int) -> str:
    """A number with a fixed number of decimals. A negative value that rounds to zero keeps its minus sign."""
    text = f"{abs(value):.{decimals}f}"
    return ("-" + text) if value < 0 else text


def tex_number(value: float, decimals: int) -> str:
    return signed(value, decimals).replace("-", "$-$")


def tex_estimate(value: float, decimals: int, bold: bool) -> str:
    """An estimate; the minus sign stays outside the bold text, so bold and regular numbers have the same width."""
    text = f"{abs(value):.{decimals}f}"
    return ("$-$" if value < 0 else SPACE) + (r"\textbf{" + text + "}" if bold else text)


def padded(value: float, decimals: int, width: int) -> str:
    """A number that starts with a space as wide as the digits it lacks, so that decimal points line up."""
    text = f"{value:.{decimals}f}"
    return (r"\phantom{" + "0" * (width - len(text)) + "}" if len(text) < width else "") + text


def main() -> None:
    est = {(r["dataset"], r["factor"]): r for r in read("table2_estimates.csv")}
    dev = {(r["dataset"], r["group"]): float(r["residual_deviance_accounted_pct"]) for r in read("table2_deviance.csv")}
    mod = {r["dataset"]: r for r in read("table2_models.csv")}
    group_of = {r["factor"]: r["group"] for r in read("table2_estimates.csv")}

    def value(ds: str, factor: str) -> tuple:
        r = est[(ds, factor)]
        return float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]), float(r["q"]) < 0.05

    # ---- CSV
    OUTPUT.mkdir(exist_ok=True)
    with open(OUTPUT / "table2.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["row"] + [f"{ds}, {st}" for ds, st in DATASETS])
        for group, group_label in GROUPS:
            for factor, label in FACTORS:
                if group_of[factor] != group:
                    continue
                cells = []
                for ds, _ in DATASETS:
                    e, lo, hi, bold = value(ds, factor)
                    cells.append(f"{signed(e, 3)} [{signed(lo, 3)}, {signed(hi, 3)}]" + (" *" if bold else ""))
                w.writerow([f"{group_label}: {label}"] + cells)
        for group, group_label in GROUPS:
            w.writerow([f"Residual deviance accounted for (%): {group_label}"] + [f"{dev[(ds, group)]:.1f}" for ds, _ in DATASETS])
        w.writerow(["Residual deviance accounted for (%): All ten factors"] + [f"{dev[(ds, 'all_ten_factors')]:.1f}" for ds, _ in DATASETS])
        w.writerow(["Mean discrepancy"] + [f"{float(mod[ds]['mean_discrepancy']):.3f}" for ds, _ in DATASETS])
        w.writerow(["Census tracts (counties)"] + [f"{int(mod[ds]['n_areas']):,} ({int(mod[ds]['n_counties'])})" for ds, _ in DATASETS])

    # ---- LaTeX
    not_bold_but_excludes_zero = sum(1 for ds, _ in DATASETS for factor, _ in FACTORS
                                     if not value(ds, factor)[3] and (value(ds, factor)[1] > 0 or value(ds, factor)[2] < 0))
    L = [r"\begin{table*}[t!]", r"\centering",
         r"\caption{Built-environment and population factors associated with the discrepancy between sampling rate and spatial representativeness across census tracts.}",
         r"\label{tab:factors}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llll@{}}",
         r"\toprule",
         "Factor & " + " & ".join(f"{SPACE}{ds}, {st}" for ds, st in DATASETS) + r" \\",
         r"\midrule"]
    for group, group_label in GROUPS:
        L.append(rf"\multicolumn{{4}}{{@{{}}l}}{{{group_label}}} \\")
        for factor, label in FACTORS:
            if group_of[factor] != group:
                continue
            cells = []
            for ds, _ in DATASETS:
                e, lo, hi, bold = value(ds, factor)
                cells.append(f"{tex_estimate(e, 3, bold)} {{[}}{tex_number(lo, 3)}, {tex_number(hi, 3)}{{]}}")
            L.append(r"\quad " + label + " & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", r"\multicolumn{4}{@{}l}{Residual deviance accounted for (\%)} \\"]
    keys = [g for g, _ in GROUPS] + ["all_ten_factors"]
    width = {ds: max(len(f"{dev[(ds, k)]:.1f}") for k in keys) for ds, _ in DATASETS}
    for group, group_label in GROUPS:
        L.append(r"\quad " + group_label + " & " + " & ".join(SPACE + padded(dev[(ds, group)], 1, width[ds]) for ds, _ in DATASETS) + r" \\")
    L.append(r"\quad All ten factors & " + " & ".join(SPACE + padded(dev[(ds, "all_ten_factors")], 1, width[ds]) for ds, _ in DATASETS) + r" \\")
    L.append(r"\midrule")
    L.append("Mean discrepancy & " + " & ".join(f"{SPACE}{float(mod[ds]['mean_discrepancy']):.3f}" for ds, _ in DATASETS) + r" \\")
    L.append("Census tracts (counties) & " + " & ".join(f"{SPACE}{int(mod[ds]['n_areas']):,} ({int(mod[ds]['n_counties'])})" for ds, _ in DATASETS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}", ""]
    note = (
        r"Each estimate is the average change in the discrepancy per one-standard-deviation increase in a factor. "
        r"It comes from a resident-weighted fractional-logit model fitted to the census tracts of one dataset. "
        r"The discrepancy (0 to 1) is the excess of a census tract's sampling-rate rank over its spatial-representativeness rank "
        r"as a share of the maximum possible excess. "
        r"Standard deviations and the mean discrepancy are resident-weighted within the dataset. "
        r"The controls in every model are a cubic B-spline of the sampling-rate rank and the log record count. "
        r"Every model also includes the county means of the ten factors. "
        r"Brackets give 95\% intervals from standard errors clustered by county. "
        r"Bold estimates have $q<0.05$, where $q$ is the Benjamini--Hochberg adjusted $P$ value within the model. "
        + (r"An estimate whose interval excludes zero is therefore not always bold. " if not_bold_but_excludes_zero else "") +
        r"The rows on residual deviance give the share of the residual deviance of the controls-only model "
        r"that the factors account for together with their county means. "
        r"Group shares come from a Shapley decomposition and add up to the total before rounding. "
        r"Estimates and $q$ values at both scales are in SI Appendix, Table S6, and the shares for block groups are in Table S9. "
        r"Values are rounded from the unrounded estimates and can differ in the last digit from the rounded values in SI Appendix, Table S6. "
        r"FL, Florida. CA, California."
    )
    L += [r"\vspace{3pt}", r"\begin{minipage}{\textwidth}",
          r"\addtabletext{\leftskip=0pt \sffamily " + note + r"\par}", r"\end{minipage}", r"\end{table*}"]
    (OUTPUT / "table2.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("written: output/table2.csv, output/table2.tex")


if __name__ == "__main__":
    main()
