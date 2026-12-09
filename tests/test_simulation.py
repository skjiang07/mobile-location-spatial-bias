"""Tests of the simulated census tract of Fig. 1: parts of ../simulation/simulate_tract.py are run again and
compared with the values stored in ../results/main/fig1_simulated_tract/ and
../results/si/table_S17_simulated_sets.csv, and the three stored files are compared with one another.
All points are simulated; no dataset is needed. The tests take about 15 seconds.

    python -B tests/test_simulation.py     (from the package folder; also runs under pytest)
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from measure import spatial_representativeness as m  # noqa: E402
from simulation import simulate_tract as sim  # noqa: E402

SUMMARY_FILE = sim.OUT / "simulation_summary.csv"
STORED = json.loads((sim.OUT / "example_sets.json").read_text(encoding="utf-8"))
META = STORED["meta"]
TOL = 1e-9          # relative; the stored values are reproduced to the last digits on the same library versions
# column of the two CSV files -> key of a summary in the JSON file
COLUMN_KEYS = dict(h_m="h", r_m="r_mean", spatial_representativeness="value_mean", interval_low="value_lo",
                   interval_high="value_hi", share_of_sets_below_0_8="share_below_08")


def same(a, b, tol=TOL):
    return bool(np.allclose(a, b, rtol=tol, atol=tol))


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cell_of(xy):
    """Number of the 100 m cell of each point (the order of sim.cx and sim.cy)."""
    xy = np.asarray(xy)
    return (xy[:, 1] // sim.CELL).astype(int) * sim.NC + (xy[:, 0] // sim.CELL).astype(int)


def many_sets(cid, stream, n=20):
    """n sets of records of one arrangement, stacked, from a random stream that the simulation does not use."""
    g = sim.rng(90, stream)
    return np.vstack([sim.GENERATORS[cid](g) for _ in range(n)])


# ---------------------------------------------------------------- the tract and the constants
def test_tract():
    assert int(sim.RESID.sum()) == 174 == META["residential_cells"]
    assert int(sim.CORE.sum()) == 33 == META["densest_cells"]
    assert same(sim.POP.sum(), 4000.0)
    assert sim.POP[~sim.RESID].sum() == 0.0                    # nobody lives off residential land
    assert same(sim.POP, META["cell_residents"])
    assert same(sum(META["cell_residents"]), 4000.0)           # stored at full precision
    assert sim.POP[sim.CORE].sum() >= 2000.0                   # the densest cells hold at least half of the residents
    assert sim.POP[sim.CORE].sum() - sim.POP[sim.CORE].min() < 2000.0      # and no fewer cells would
    assert sim.POP[sim.CORE].min() >= sim.POP[~sim.CORE].max()             # they are the densest cells
    assert same(sim.POP[sim.CORE].sum(), META["densest_residents"])
    assert sim.CORE.astype(int).tolist() == META["cell_densest"]
    assert sim.RESID.astype(int).tolist() == META["cell_residential"]
    assert sim.cx.tolist() == META["cell_x"] and sim.cy.tolist() == META["cell_y"]


def test_constants_are_those_of_the_stored_run():
    for name, key in [("SEED", "seed"), ("K", "k"), ("CELL", "cell_m"), ("NC", "cells_per_side"), ("SIDE", "side_m"),
                      ("RES", "residents"), ("SCALE", "scale_m"), ("BLOCK", "block_from_m"), ("N_REF", "n_ref"),
                      ("N_REF_ANALYSIS", "n_ref_analysis"), ("N_SIM", "n_sim"), ("N_BASE", "n_base"), ("RATES", "rates"),
                      ("SHARES", "shares"), ("SMALL", "small"), ("ALT_SCALES", "alt_scales")]:
        assert getattr(sim, name) == META[key], name
    assert list(sim.PEAK) == META["peak_m"] and list(sim.STRIP) == META["strip_x_m"]
    assert [(g["share"], g["rate"]) for g in STORED["growth"]] == [(s, r) for s in sim.SHARES for r in sim.RATES]
    assert [g["records"] for g in STORED["growth"]] == [40 * r for r in sim.RATES] * 3      # 4,000 residents
    assert list(STORED["summary"]) == [c[0] for c in sim.ARRANGEMENTS] and sim.N_B == 240 and sim.RATE_B == 6
    assert sorted(int(n) for n in STORED["like_residents_by_records"]) == sorted(sim.SMALL + [120, 240, 480])


def test_tracts_of_the_arrangements():
    # selection probabilities of the cells for the arrangements that are not drawn like all residents
    assert same(sim.TRACT_LAND.probability, sim.RESID / 174)                                  # evenly over residential land
    assert same(sim.TRACT_CORE.probability, np.where(sim.CORE, sim.P, 0) / sim.P[sim.CORE].sum())
    assert same(sim.TRACT_REST.probability, np.where(~sim.CORE, sim.P, 0) / sim.P[~sim.CORE].sum())
    assert same(sim.TRACT.probability, sim.POP / 4000.0)


# ---------------------------------------------------------------- how sets of records are drawn
def test_records_at_home_locations():
    # 240 records at 160 home locations: every home location has at least one record
    xy = sim.at_locations(240, 160)(sim.rng(90, 1))
    assert len(xy) == 240 and len(np.unique(xy, axis=0)) == 160
    xy = sim.at_locations(240, 140, even=True)(sim.rng(90, 5))
    assert len(np.unique(xy, axis=0)) == 140 and (~sim.RESID[cell_of(xy)]).any()           # anywhere in the tract


def test_added_records():
    # 640 records with half of the 520 added records at home locations of the set: 120 + 260 home locations
    xy = sim.grow(640, 0.5)(sim.rng(90, 2))
    assert len(xy) == 640 and len(np.unique(xy, axis=0)) == 380
    # the 260 repeated records fall on all 380 home locations, not only on the 120 starting ones
    first = {tuple(p) for p in xy[:120]}
    share = np.mean([tuple(p) in first for p in xy[380:]])
    assert abs(share - 120 / 380) < 0.1, share
    assert len(np.unique(sim.grow(480, 1.0)(sim.rng(90, 3)), axis=0)) == 120                # all added records repeat
    assert len(np.unique(sim.grow(480, 0.0)(sim.rng(90, 3)), axis=0)) == 480                # none repeats


def test_arrangements_of_240_records():
    core_share = {cid: sim.CORE[cell_of(many_sets(cid, 10 + i))].mean() for i, cid in enumerate(sim.GENERATORS)}
    land_share = {cid: sim.RESID[cell_of(many_sets(cid, 30 + i))].mean() for i, cid in enumerate(sim.GENERATORS)}
    assert abs(core_share["like_residents"] - sim.P[sim.CORE].sum()) < 0.04                 # about one half
    assert core_share["densest_half"] == 1.0 and core_share["outside_densest"] == 0.0
    assert abs(core_share["even_land"] - 33 / 174) < 0.03 and land_share["even_land"] == 1.0
    # evenly over the tract: also off residential land (51 of 225 cells), about 33 of 225 in the densest cells
    assert abs(land_share["even_tract"] - 174 / 225) < 0.03 and abs(core_share["even_tract"] - 33 / 225) < 0.03
    assert abs(land_share["even_loc_140"] - 174 / 225) < 0.04
    for cid in ("like_residents", "loc_160", "loc_120", "loc_96", "loc_80", "densest_half", "outside_densest"):
        assert land_share[cid] == 1.0, cid
    homes = {cid: len(np.unique(f(sim.rng(90, 50)), axis=0)) for cid, f in sim.GENERATORS.items()}
    assert homes == dict(like_residents=240, loc_160=160, loc_120=120, loc_96=96, loc_80=80, densest_half=240,
                         even_tract=240, even_land=240, outside_densest=240, even_loc_140=140)


# ---------------------------------------------------------------- stored summaries, run again
def test_h_for_six_records():
    # h for six records: the mean over 10,000 reference samples of six points
    assert same(sim.h_ref(6), META["h_by_records"]["6"])
    assert same(sim._H[(6, sim.SCALE)][1], META["h_rel_sd_with_100_samples"]["6"])


def test_six_records_drawn_like_residents():
    # the case "6 records drawn like residents" of SI Appendix, Table S17: 10,000 simulated sets of records
    s = sim.summarize(lambda g: sim.draw(6, g), sim.rng(7, 6))
    stored = STORED["like_residents_by_records"]["6"]
    for key in ("value_mean", "value_lo", "value_hi", "share_below_08", "r_mean", "h"):
        assert same(s[key], stored[key]), key
    assert round(s["value_mean"], 3) == 0.821 and round(100 * s["share_below_08"], 1) == 39.0     # as printed


# ---------------------------------------------------------------- the sets drawn in Fig. 1
def test_selection_rule():
    # a set is drawn in the figure if its value equals the mean of its case after rounding to two decimals and
    # the distances as printed (one decimal) give the printed value
    assert sim.printed_ok(0.84, 61.0, 72.6) and not sim.printed_ok(0.80, 61.0, 72.6)        # 61.0 / 72.6 = 0.840
    assert sim.printed_ok(0.84, 72.6, 61.0) and sim.printed_ok(0.8449, 61.04, 72.64)        # symmetric; rounded first
    for name, cid in [("B1", "like_residents"), ("B3", "densest_half"), ("B4", "even_tract")]:
        e = STORED["examples"][name]
        assert round(e["value"], 2) == round(STORED["summary"][cid]["value_mean"], 2), name
        assert sim.printed_ok(e["value"], e["r"], e["h"]), name
    # with a target away from the mean of the case, the first set of the stream is not taken
    xy, v, r, h, number = sim.first_match(sim.GENERATORS["like_residents"], sim.rng(91, 0), 0.93)
    assert round(v, 2) == 0.93 and number > 1 and sim.printed_ok(v, r, h)


def test_first_map_of_panel_b():
    # the set of records in the first map of Fig. 1B is the first set of its random stream
    target = STORED["summary"]["like_residents"]["value_mean"]
    xy, v, r, h, number = sim.first_match(sim.GENERATORS["like_residents"], sim.rng(4, 10), target)
    stored = STORED["examples"]["B1"]
    assert number == stored["draw_number"] == 1
    assert same(np.round(xy, 2), stored["xy"]) and same([v, r, h], [stored["value"], stored["r"], stored["h"]])
    assert same(h, META["h_by_records"]["240"])


def test_fourth_map_of_panel_b():
    # records spread evenly over the tract: the stored set is the first of its stream and has records off
    # residential land
    xy, v, r, h, number = sim.first_match(sim.GENERATORS["even_tract"], sim.rng(4, 12), STORED["summary"]["even_tract"]["value_mean"])
    stored = STORED["examples"]["B4"]
    assert number == stored["draw_number"] and same(np.round(xy, 2), stored["xy"]) and same([v, r], [stored["value"], stored["r"]])
    assert (~sim.RESID[cell_of(stored["xy"])]).sum() > 20


def test_nested_sets_of_panel_c():
    # the search for the three nested sets of Fig. 1C, run again: triple 1,168 of its stream
    targets = [g["value_mean"] for g in STORED["growth"] if g["share"] == 1.0 and g["rate"] in (3, 6, 12)]
    sets, vals, number = sim.nested_triple(targets, sim.rng(4, 0), limit=1500)
    assert number == 1168 == STORED["examples"]["C1"]["draw_number"]
    for name, xy, v in zip(("C1", "C2", "C3"), sets, vals):
        ex = STORED["examples"][name]
        assert same(np.round(xy, 2), ex["xy"]) and same(list(v), [ex["value"], ex["r"], ex["h"]]), name
    assert STORED["examples"]["B2"] == STORED["examples"]["C2"]


def test_stored_sets_of_records():
    # r, h and the value of each stored set agree with one another and with the measure applied to the stored
    # coordinates (stored with two decimals, so r agrees to a few millimeters)
    for name in ("B1", "B2", "B3", "B4", "C1", "C2", "C3"):
        ex = STORED["examples"][name]
        xy = np.array(ex["xy"])
        assert len(xy) == ex["records"]
        assert len(m.select_points(xy, each_location_once=True)) == ex["home_locations"]
        assert abs(m.mean_neighbor_distance(xy) - ex["r"]) < 0.01
        assert same(m.representativeness(ex["r"], ex["h"]), ex["value"])
        assert same(ex["h"], META["h_by_records"][str(ex["records"])])
    assert STORED["examples"]["C1"]["home_locations"] == STORED["examples"]["C3"]["home_locations"] == 120


# ---------------------------------------------------------------- the two CSV files against the JSON file
def summary_of(case_id):
    """Summary in the JSON file that belongs to one row (id) of simulation_summary.csv."""
    if case_id.startswith("grow_"):
        _, share, rate = case_id.split("_")
        return next(g for g in STORED["growth"] if g["share"] == float(share) and g["rate"] == int(rate))
    if case_id.startswith("like_residents_"):
        return STORED["like_residents_by_records"][case_id.rsplit("_", 1)[1]]
    if case_id.startswith("even_tract_decay_"):
        return STORED["even_tract_by_decay_length"][case_id.rsplit("_", 1)[1]]
    return STORED["summary"][case_id]


def test_summary_file():
    rows = read_csv(SUMMARY_FILE)
    assert len(rows) == 27 + 10 + 5 + 2 and list(rows[0]) == sim.SUMMARY_COLUMNS
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:                                             # every row and every number against the JSON file
        s = summary_of(r["id"])
        for column, key in COLUMN_KEYS.items():
            assert float(r[column]) == s[key], (r["id"], column)
        assert float(r["sampling_rate"]) == 100 * int(r["records"]) / 4000 and int(r["n_sim"]) == 10000, r["id"]
        if r["id"].startswith("grow_"):
            assert int(r["records"]) == s["records"] == 40 * s["rate"] and float(r["share_added_at_sampled_home_locations"]) == s["share"]
            assert float(r["sampling_rate"]) == s["rate"]
        else:
            assert r["share_added_at_sampled_home_locations"] == ""
        if r["same_sets_as"]:                                  # cases that are the same share their numbers
            other = next(x for x in rows if x["id"] == r["same_sets_as"])
            assert all(r[c] == other[c] for c in COLUMN_KEYS), r["id"]
        assert 0.0 <= float(r["share_of_sets_below_0_8"]) <= 1.0                             # a fraction, not percent
        assert float(r["interval_low"]) <= float(r["spatial_representativeness"]) <= float(r["interval_high"]) <= 1.0
    by_id = {r["id"]: r for r in rows}
    assert by_id["loc_120"]["same_sets_as"] == "grow_1.0_6" and by_id["like_residents"]["same_sets_as"] == "grow_0.0_6"
    assert [by_id[f"grow_{s}_3"]["same_sets_as"] for s in ("0.0", "0.5", "1.0")] == ["", "grow_0.0_3", "grow_0.0_3"]
    assert sum(1 for r in rows if r["same_sets_as"]) == 4
    assert [int(by_id[f"like_residents_{n}"]["records"]) for n in sim.SMALL] == sim.SMALL


def test_table_s17_file():
    rows = read_csv(sim.TABLE_S17)
    assert len(rows) == 10 + 8 + 27 and list(rows[0]) == sim.TABLE_COLUMNS
    upper, middle, lower = rows[:10], rows[10:18], rows[18:]
    assert [r["part"] for r in rows] == [sim.PARTS[0]] * 10 + [sim.PARTS[1]] * 8 + [sim.PARTS[2]] * 27
    # every row and every number against the JSON file
    expected = ([STORED["summary"][c[0]] for c in sim.ARRANGEMENTS]
                + [STORED["like_residents_by_records"][str(n)] for n in (6, 10, 20, 30, 60, 120, 240, 480)] + STORED["growth"])
    for r, s in zip(rows, expected):
        for column, key in COLUMN_KEYS.items():
            assert float(r[column]) == s[key], (r["case"], column)
        assert float(r["sampling_rate"]) == 100 * int(r["records"]) / 4000
    assert [int(r["records"]) for r in upper] == [240] * 10 and [int(r["records"]) for r in middle] == [6, 10, 20, 30, 60, 120, 240, 480]
    assert [(float(r["share_added_at_sampled_home_locations"]), float(r["sampling_rate"]), int(r["records"])) for r in lower] == [
        (g["share"], float(g["rate"]), g["records"]) for g in STORED["growth"]]
    assert all(r["share_added_at_sampled_home_locations"] == "" for r in upper + middle)
    # labels and panels as SI Appendix, Table S17 prints them
    assert [r["case"] for r in upper] == [c[2] for c in sim.ARRANGEMENTS]
    assert upper[0]["case"] == "Records drawn like residents" and upper[0]["fig1_panel"] == "B, first map"
    assert upper[1]["case"] == "Records at 160 home locations (a mean of 1.5 per home location)" and upper[1]["fig1_panel"] == ""
    assert [r["fig1_panel"] for r in upper if r["fig1_panel"]] == ["B, first map", "B, second map", "B, third map", "B, fourth map"]
    assert [r["fig1_panel"] for r in lower].count("C and D") == 3 and [r["fig1_panel"] for r in lower].count("D") == 24
    # values as printed in the table
    assert f"{float(upper[1]['r_m']):.1f}" == "60.6" and f"{float(upper[1]['spatial_representativeness']):.3f}" == "0.834"
    assert f"{100 * float(upper[1]['share_of_sets_below_0_8']):.1f}" == "18.2" and f"{float(middle[0]['h_m']):.1f}" == "539.0"


def test_csv_files_are_rebuilt_from_the_json_file():
    # the code that writes the two CSV files gives the stored files again, byte for byte
    with tempfile.TemporaryDirectory() as tmp:
        summary, table = Path(tmp) / "summary.csv", Path(tmp) / "table.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            sim.write_tables(summary, table)
        assert summary.read_bytes() == SUMMARY_FILE.read_bytes()
        assert table.read_bytes() == sim.TABLE_S17.read_bytes()
    for path in (SUMMARY_FILE, sim.TABLE_S17):                  # line feeds only
        assert b"\r" not in path.read_bytes() and path.read_bytes().endswith(b"\n")
    assert len(sim.summary_rows(STORED)) == 44 and len(sim.table_s17_rows(STORED)) == 45


def run_all() -> int:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
