"""Tests of the scripts in ../figures_tables/ and of the result files they read.

Each script is run with its output sent to a temporary folder. The tables it writes are compared byte for byte with
the files stored in ../figures_tables/output/, and every printed value is computed a second time from the result
files in ../results/main/. For Fig. 2 the points, bands and bars of the drawn figure are compared with the result
files. No dataset is needed. The tests take a few seconds.

    python -B tests/test_figures_tables.py     (from the package folder; also runs under pytest)

The tests of the two tables need only the Python standard library. The test of Fig. 2 needs matplotlib and is
skipped without it.
"""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import struct
import sys
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
SCRIPTS = PACKAGE / "figures_tables"
STORED = SCRIPTS / "output"
MAIN = PACKAGE / "results" / "main"
SI = PACKAGE / "results" / "si"

HOME = ["Gravy, FL", "Undisclosed, FL", "Unacast, CA"]                # datasets with home locations
ALL = HOME + ["Advan, FL", "Advan, CA", "Replica, FL", "Replica, CA"]
SCALES = ["county", "census_tract", "block_group"]
GROUP_LABEL = {"built_environment": "Built environment", "population": "Population"}
FACTOR_LABEL = {"population_density": "Population density", "building_density": "Building density",
                "multifamily_housing": "Multifamily housing", "residential_land_share": "Residential land share",
                "distance_to_coast": "Distance to coast", "non_white_share": "Non-White share",
                "aged_65_or_older": "Aged 65 or older", "bachelors_degree": "Bachelor's degree", "poverty": "Poverty",
                "no_home_internet": "No home internet"}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class Skipped(Exception):
    """A test that cannot run on this installation because a library is missing."""


def skip(message: str) -> None:
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(message)
    raise Skipped(message)


def rows(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def label(row: dict) -> str:
    return f"{row['dataset']}, {row['state']}"


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def load(name: str):
    """A script of ../figures_tables/ as a module. Loading it does not run it."""
    spec = importlib.util.spec_from_file_location(f"figures_tables_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(module, folder: Path) -> None:
    """Run a script with its output folder replaced, so that ../figures_tables/output/ is not touched."""
    module.OUTPUT = folder
    with contextlib.redirect_stdout(io.StringIO()):
        module.main()


def rebuilt_equals_stored(script: str, names: list) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run(load(script), Path(tmp))
        assert sorted(p.name for p in Path(tmp).iterdir()) == sorted(names)
        for name in names:
            assert (Path(tmp) / name).read_bytes() == (STORED / name).read_bytes(), name


# ---------------------------------------------------------------- Table 1

def test_table1_is_rebuilt():
    rebuilt_equals_stored("make_table1", ["table1_upper_part.csv", "table1_lower_part.csv", "table1.tex"])


def test_table1_values():
    """Every cell of Table 1 is a value of the result files, rounded once."""
    tex = (STORED / "table1.tex").read_text(encoding="utf-8")

    source = {(label(r), r["scale"]): r for r in rows(MAIN / "table1_sampling_rate.csv")}
    table = rows(STORED / "table1_upper_part.csv")
    assert [r["dataset"] for r in table] == ALL and len(source) == len(ALL) * len(SCALES)
    for r in table:
        for scale in SCALES:
            s = source[(r["dataset"], scale)]
            assert r[f"near_proportional_residents_pct_{scale}"] == f"{float(s['near_proportional_residents_pct']):.1f}"
            assert r[f"total_variation_distance_{scale}"] == f"{float(s['total_variation_distance']):.3f}"
            assert r[f"near_proportional_residents_pct_{scale}"] in tex
            assert r[f"total_variation_distance_{scale}"] in tex

    source = {(label(r), r["scale"]): r for r in rows(MAIN / "table1_spatial_representativeness.csv")}
    table = rows(STORED / "table1_lower_part.csv")
    assert [r["dataset"] for r in table] == HOME and len(source) == len(HOME) * len(SCALES)
    decimals = {"mean_spatial_representativeness": 2, "representative_residents_pct": 1,
                "near_proportional_and_representative_residents_pct": 1, "correlation_with_sampling_rate": 2}
    for r in table:
        for scale in SCALES:
            s = source[(r["dataset"], scale)]
            for name, d in decimals.items():
                assert r[f"{name}_{scale}"] == f"{float(s[name]):.{d}f}", (r["dataset"], scale, name)
                assert r[f"{name}_{scale}"].replace("-", "$-$") in tex
            # the note prints the interval of each county correlation and says that the other intervals exclude zero
            low, high = float(s["correlation_ci_low"]), float(s["correlation_ci_high"])
            if scale == "county":
                interval = f"{low:.2f} to {high:.2f} ({r['dataset'].split(',')[0]})"
                assert interval.replace("-", "$-$") in tex, interval
            else:
                assert low * high > 0, (r["dataset"], scale)
    assert "census-tract and block-group correlations exclude zero" in tex


# ---------------------------------------------------------------- Table 2

def test_table2_is_rebuilt():
    rebuilt_equals_stored("make_table2", ["table2.csv", "table2.tex"])


def test_table2_values():
    """Every cell of Table 2 is a value of the result files, rounded once; an asterisk marks q < 0.05."""
    estimates = rows(MAIN / "table2_estimates.csv")
    deviance = {(label(r), r["group"]): float(r["residual_deviance_accounted_pct"])
                for r in rows(MAIN / "table2_deviance.csv")}
    models = {label(r): r for r in rows(MAIN / "table2_models.csv")}
    with open(STORED / "table2.csv", newline="", encoding="utf-8") as fh:
        lines = list(csv.reader(fh))
    assert lines[0] == ["row"] + HOME
    table = {line[0]: dict(zip(HOME, line[1:])) for line in lines[1:]}
    assert len(table) == len(lines) - 1 == 10 + 3 + 2 and len(estimates) == 10 * len(HOME)

    marked = 0
    for r in estimates:
        cell = f"{float(r['estimate']):.3f} [{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}]"
        if float(r["q"]) < 0.05:
            cell += " *"
            marked += 1
        assert table[f"{GROUP_LABEL[r['group']]}: {FACTOR_LABEL[r['factor']]}"][label(r)] == cell, (label(r), r["factor"])
    assert sum(cell.endswith(" *") for line in lines[1:11] for cell in line[1:]) == marked

    for ds in HOME:
        for group, text in list(GROUP_LABEL.items()) + [("all_ten_factors", "All ten factors")]:
            assert table[f"Residual deviance accounted for (%): {text}"][ds] == f"{deviance[(ds, group)]:.1f}"
        assert table["Mean discrepancy"][ds] == f"{float(models[ds]['mean_discrepancy']):.3f}"
        assert table["Census tracts (counties)"][ds] == f"{int(models[ds]['n_areas']):,} ({int(models[ds]['n_counties'])})"

    tex = (STORED / "table2.tex").read_text(encoding="utf-8")
    for r in estimates:                                                    # the same rounded numbers stand in the float
        for name in ("estimate", "ci_low", "ci_high"):
            assert f"{abs(float(r[name])):.3f}" in tex
    assert tex.count(r"\textbf{") == marked


def test_table2_marks_q_below_005():
    """The rule for the asterisk (bold in the paper), tested on changed q values: q < 0.05 is marked, q = 0.05 is not.
    The changed values exist only inside this test."""
    names = ["table2_estimates.csv", "table2_deviance.csv", "table2_models.csv"]
    with tempfile.TemporaryDirectory() as tmp:
        source, out = Path(tmp) / "in", Path(tmp) / "out"
        source.mkdir()
        out.mkdir()
        for name in names[1:]:
            (source / name).write_bytes((MAIN / name).read_bytes())
        estimates = rows(MAIN / names[0])
        changed = {0: "0.049999", 1: "0.05", 2: "0.03", 3: "0.2"}           # rows 0 to 3: the first four factors of the first dataset
        for i, q in changed.items():
            estimates[i]["q"] = q
        with open(source / names[0], "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(estimates[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(estimates)
        script = load("make_table2")
        script.RESULTS = source
        run(script, out)
        with open(out / "table2.csv", newline="", encoding="utf-8") as fh:
            table = {line[0]: line[1] for line in csv.reader(fh)}           # the column of the first dataset
    for i, q in changed.items():
        r = estimates[i]
        cell = table[f"{GROUP_LABEL[r['group']]}: {FACTOR_LABEL[r['factor']]}"]
        assert cell.endswith(" *") == (float(q) < 0.05), (r["factor"], q, cell)


# ---------------------------------------------------------------- Fig. 2

def test_fig2_marks():
    """Every point, band and bar of Fig. 2 is a value of the two panel files."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        skip("matplotlib is not installed: the test of Fig. 2 was skipped")
    script = load("make_fig2")
    plt = script.plt
    kept, really_close = [], plt.close
    plt.close = lambda fig=None: kept.append(fig)                         # keep the figure, so that its marks can be read
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run(script, Path(tmp))
            pdf, png = (Path(tmp) / "fig2.pdf").read_bytes(), (Path(tmp) / "fig2.png").read_bytes()
    finally:
        plt.close = really_close
    fig = kept[0]
    try:
        stored = (STORED / "fig2.png").read_bytes()
        assert pdf[:5] == b"%PDF-" and b"/CreationDate" not in pdf
        assert png[:8] == stored[:8] == PNG_SIGNATURE
        assert struct.unpack(">II", png[16:24]) == struct.unpack(">II", stored[16:24])      # the same size in pixels
        panel_a, panel_b = fig.axes

        # A: one line of ten points and one band per dataset
        deciles = {}
        for r in sorted(rows(MAIN / "fig2_panel_a.csv"), key=lambda r: int(r["decile"])):
            deciles.setdefault(label(r), []).append(r)
        assert list(deciles) == HOME and all(len(v) == 10 for v in deciles.values())
        lines = [line for line in panel_a.lines if len(line.get_xdata()) == 10]
        bands = list(panel_a.collections)
        assert len(lines) == len(bands) == len(HOME)
        for ds, line, band in zip(HOME, lines, bands):
            assert [float(v) for v in line.get_xdata()] == [float(r["relative_sampling_rate"]) for r in deciles[ds]]
            assert [float(v) for v in line.get_ydata()] == [float(r["mean_spatial_representativeness"]) for r in deciles[ds]]
            corners = {(round(float(x), 12), round(float(y), 12)) for x, y in band.get_paths()[0].vertices}
            for r in deciles[ds]:
                x = round(float(r["relative_sampling_rate"]), 12)
                assert (x, round(float(r["ci_low"]), 12)) in corners and (x, round(float(r["ci_high"]), 12)) in corners

        # B: four bars per dataset, one after the other, 100% in all
        shares = {(label(r), r["outcome"]): float(r["residents_pct"]) for r in rows(MAIN / "fig2_panel_b.csv")}
        assert len(shares) == 4 * len(HOME)
        bars = list(panel_b.patches)
        assert len(bars) == 4 * len(HOME)
        ticks = dict(zip([t.get_text() for t in panel_b.get_yticklabels()], panel_b.get_yticks()))
        assert sorted(ticks) == sorted(HOME)
        for i, ds in enumerate(HOME):
            left = 0.0
            for (outcome, _, _), bar in zip(script.OUTCOMES, bars[4 * i:4 * i + 4]):
                assert close(bar.get_width(), shares[(ds, outcome)]) and close(bar.get_x(), left)
                assert close(bar.get_y() + bar.get_height() / 2, ticks[ds])
                left += shares[(ds, outcome)]
            assert close(left, 100.0)
    finally:
        really_close(fig)


# ---------------------------------------------------------------- result files

def test_result_files_agree():
    """The same quantity has the same value in every result file that holds it."""
    # Fig. 2B and Table 1 (census tracts): residents of representative tracts, and of tracts that meet both criteria
    table1 = {label(r): r for r in rows(MAIN / "table1_spatial_representativeness.csv") if r["scale"] == "census_tract"}
    shares = {(label(r), r["outcome"]): float(r["residents_pct"]) for r in rows(MAIN / "fig2_panel_b.csv")}
    for ds in HOME:
        assert close(sum(shares[(ds, k)] for k in ("near_proportional_only", "both", "representative_only", "neither")), 100)
        assert close(shares[(ds, "both")], table1[ds]["near_proportional_and_representative_residents_pct"])
        assert close(shares[(ds, "both")] + shares[(ds, "representative_only")], table1[ds]["representative_residents_pct"])

    # Table 2 and the census-tract rows of Tables S6 and S9
    def keyed(path: Path, keys: tuple) -> dict:
        return {tuple(r[k] for k in keys): r for r in rows(path) if r.get("scale", "census_tract") == "census_tract"}

    main, si = keyed(MAIN / "table2_estimates.csv", ("dataset", "factor")), keyed(SI / "table_S06_estimates.csv", ("dataset", "factor"))
    assert main.keys() == si.keys() and len(main) == 30
    for key in main:
        assert all(close(main[key][c], si[key][c]) for c in ("estimate", "se", "ci_low", "ci_high", "p", "q")), key
    main, si = keyed(MAIN / "table2_deviance.csv", ("dataset", "group")), keyed(SI / "table_S09_deviance_by_group.csv", ("dataset", "group"))
    for key, r in si.items():
        assert close(main[key]["residual_deviance_accounted_pct"], r["residual_deviance_accounted_pct"]), key
    for ds in ("Gravy", "Undisclosed", "Unacast"):                          # the two groups add up to all ten factors
        assert close(float(main[(ds, "built_environment")]["residual_deviance_accounted_pct"])
                     + float(main[(ds, "population")]["residual_deviance_accounted_pct"]),
                     main[(ds, "all_ten_factors")]["residual_deviance_accounted_pct"])


def run_all() -> int:
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    skipped = 0
    for name, fn in tests:
        try:
            fn()
        except Skipped as reason:
            skipped += 1
            print(f"skipped  {name}: {reason}")
        else:
            print(f"ok  {name}")
    print(f"{len(tests) - skipped} tests passed" + (f", {skipped} skipped" if skipped else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
