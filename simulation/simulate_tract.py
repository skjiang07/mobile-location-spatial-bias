"""Simulated census tract of Fig. 1 and SI Appendix, Table S17. All points are simulated; no dataset is read.

    python -B simulate_tract.py            run the simulation and write the three files below (a few minutes)
    python -B simulate_tract.py --table    only rebuild the two CSV files from the stored example_sets.json

Writes
    ../results/main/fig1_simulated_tract/example_sets.json        the tract, the sets of records that Fig. 1B and
                                                                  C draw, and all summaries
    ../results/main/fig1_simulated_tract/simulation_summary.csv   one row per simulated case (mean and central
                                                                  95% of N_SIM sets of records)
    ../results/si/table_S17_simulated_sets.csv                    the values behind SI Appendix, Table S17
All numbers are written at full precision. The two CSV files are built from the content of the JSON file.
README.md in this folder defines every column and key.

The simulated census tract
    Square of 1,500 m by 1,500 m with population cells of 100 m. Residential land is every cell except a
    100 m strip (700 m <= x < 800 m) and a 600 m block (x >= 900 m and y >= 900 m): 174 of 225 cells.
    Residents per residential cell are proportional to exp(-d / 300 m), where d is the distance of the cell
    center from (1,000 m, 400 m), scaled to 4,000 residents.

The measure (functions of ../measure/spatial_representativeness.py, the steps of Materials and Methods)
    r = mean, over all records, of the mean distance from a record to its five nearest other records.
        Records at the same home location are at distance 0 from one another.
    h = the same statistic for a reference sample of residents with as many points as there are records,
        averaged over reference samples. A reference resident is drawn in two steps: a cell with
        probability proportional to its residents, then a point uniformly inside the cell.
    spatial representativeness = min(r / h, h / r).

Two choices keep simulation noise out of the printed numbers
    h is the mean over N_REF = 10,000 reference samples for each number of records (the analysis of the
    datasets uses 100 reference samples per area; the relative standard deviation that 100 samples would leave
    in h is stored in the JSON file), and every case has N_SIM = 10,000 sets of records.
    Cases that are the same are simulated once (for example 240 records drawn like residents).

Every random stream has a fixed seed, so a rerun gives the same files.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE))
from measure.spatial_representativeness import (  # noqa: E402
    N_NEIGHBORS, N_REFERENCE_SAMPLES, ReferenceCells, mean_neighbor_distance, reference_distances, representativeness)

OUT = PACKAGE / "results" / "main" / "fig1_simulated_tract"
TABLE_S17 = PACKAGE / "results" / "si" / "table_S17_simulated_sets.csv"

SEED = 20261205
K = N_NEIGHBORS          # nearest neighbors (5)
CELL = 100.0             # m
NC = 15                  # cells per side
SIDE = NC * CELL         # 1,500 m
RES = 4000               # residents
SCALE = 300.0            # m, decay length of the resident gradient
PEAK = (1000.0, 400.0)   # m
STRIP = (700.0, 800.0)   # m, x range of the non-residential strip
BLOCK = 900.0            # m, the non-residential block is x >= BLOCK and y >= BLOCK
N_REF = 10000            # reference samples behind h in the simulation
N_REF_ANALYSIS = N_REFERENCE_SAMPLES     # reference samples per area in the analysis of the datasets (100)
N_SIM = 10000            # simulated sets of records per case
N_BASE = 120             # home locations in panels C and D
RATES = [3, 4, 5, 6, 8, 10, 12, 14, 16]       # records per 100 residents (panel D)
SHARES = [0.0, 0.5, 1.0]                      # share of added records at home locations already sampled
N_B = 240                                     # records in panel B
SMALL = [6, 10, 20, 30, 60]                   # records drawn like residents, small numbers of records
ALT_SCALES = [150.0, 600.0]                   # other resident gradients for the evenly spread case

# ---------------------------------------------------------------- tract
cx, cy = np.meshgrid(np.arange(NC) * CELL, np.arange(NC) * CELL)      # lower-left corners of the cells
cx = cx.ravel()
cy = cy.ravel()
RESID = ~(((cx >= STRIP[0]) & (cx < STRIP[1])) | ((cx >= BLOCK) & (cy >= BLOCK)))
_d = np.hypot(cx + CELL / 2 - PEAK[0], cy + CELL / 2 - PEAK[1])


def cells(residents) -> ReferenceCells:
    """The 225 cells of the tract with the given residents per cell. Cells that are not residential land have
    zero residents and are never selected; they are listed so that every cell keeps its number."""
    return ReferenceCells.squares(cx, cy, CELL, residents)


def tract(scale: float) -> ReferenceCells:
    """The tract with a resident gradient of the given decay length."""
    return cells(np.where(RESID, np.exp(-_d / scale), 0.0))


TRACT = tract(SCALE)
P = TRACT.probability                         # share of residents per cell
POP = P * RES
_o = np.argsort(-P, kind="stable")
CORE = np.zeros(len(P), bool)                 # densest cells that hold half of the residents
CORE[_o[: int(np.searchsorted(np.cumsum(P[_o]), 0.5)) + 1]] = True
TRACT_CORE = cells(np.where(CORE, P, 0.0))    # residents of the densest cells only
TRACT_REST = cells(np.where(~CORE, P, 0.0))   # residents outside the densest cells only
TRACT_LAND = cells(RESID.astype(float))       # the same number of residents in every residential cell
_TRACTS = {SCALE: TRACT}


def rng(stream: int, sub: int = 0) -> np.random.Generator:
    return np.random.default_rng([SEED, stream, sub])


def draw(n: int, g: np.random.Generator, c: ReferenceCells = TRACT) -> np.ndarray:
    """n points: a cell with probability proportional to its residents, then a point uniformly inside the cell."""
    return c.sample(n, g)


def mean_nn(xy: np.ndarray) -> float:
    """Mean over points of the mean distance to the five nearest other points."""
    return mean_neighbor_distance(xy, K)


_H: dict = {}       # (records, decay length) -> (h, relative sd of a mean of N_REF_ANALYSIS samples)


def h_ref(n: int, scale: float = SCALE) -> float:
    """h for n records: the mean over N_REF reference samples of n points (computed once per n).

    For the tract of the paper the random stream of h is set by the number of records. For another decay length
    it is set by the decay length alone; the simulation uses other decay lengths with N_B records only.
    """
    key = (n, scale)
    if key not in _H:
        if scale not in _TRACTS:
            _TRACTS[scale] = tract(scale)
        g = rng(1, n) if scale == SCALE else rng(6, int(scale))
        stat = reference_distances(_TRACTS[scale], n, N_REF, g, K)
        _H[key] = (float(stat.mean()), float(stat.std(ddof=1) / np.sqrt(N_REF_ANALYSIS) / stat.mean()))
    return _H[key][0]


def value(xy: np.ndarray, scale: float = SCALE) -> tuple[float, float, float]:
    """Spatial representativeness, r and h of one set of records."""
    r = mean_nn(xy)
    h = h_ref(len(xy), scale)
    return representativeness(r, h), r, h


# ---------------------------------------------------------------- sets of records
def at_locations(n, m, even=False):
    """n records at m home locations; every home location has one record and the other n - m records fall on
    these home locations at random. Home locations are drawn like residents, or evenly over the tract."""
    def f(g):
        loc = g.random((m, 2)) * SIDE if even else draw(m, g)
        return loc[np.concatenate([np.arange(m), g.integers(0, m, n - m)])]
    return f


def grow(nn, share):
    """N_BASE records at N_BASE home locations, then nn - N_BASE added records. A share of the added records
    falls at random on home locations of the set; the others are new home locations drawn like residents."""
    def f(g):
        add = nn - N_BASE
        rep = int(round(share * add))
        loc = draw(N_BASE + add - rep, g)
        return np.vstack([loc, loc[g.integers(0, len(loc), rep)]]) if rep else loc
    return f


def summarize(f, g, scale: float = SCALE, n_sim: int = N_SIM):
    """Mean, central 95% and share below 0.8 of spatial representativeness over n_sim sets of records."""
    out = np.array([value(f(g), scale) for _ in range(n_sim)])
    v = out[:, 0]
    return dict(value_mean=float(v.mean()), value_lo=float(np.percentile(v, 2.5)), value_hi=float(np.percentile(v, 97.5)),
                share_below_08=float((v < 0.8).mean()), r_mean=float(out[:, 1].mean()), h=float(out[0, 2]))


def printed_ok(v: float, r: float, h: float) -> bool:
    """True if the distances as printed in the figure (one decimal) give the printed value (two decimals)."""
    rr, hh = round(r, 1), round(h, 1)
    return round(min(rr / hh, hh / rr), 2) == round(v, 2)


def first_match(f, g, target: float, limit: int = 200000):
    """First set of the stream whose value equals the target after rounding to two decimals."""
    for i in range(limit):
        xy = f(g)
        v, r, h = value(xy)
        if round(v, 2) == round(target, 2) and printed_ok(v, r, h):
            return xy, v, r, h, i + 1
    raise RuntimeError("no set of records found")


def nested_triple(targets, g, limit: int = 2000000):
    """First nested triple of the stream g for Fig. 1C: N_BASE home locations with N_BASE, 2 N_BASE and 4 N_BASE
    records (the added records fall at random on the same home locations). The three values have to equal the
    three targets after rounding to two decimals, and the printed distances of the middle set have to give its
    printed value. Returns the three sets, their (value, r, h) and the number of the triple in the stream."""
    for i in range(limit):
        loc = draw(N_BASE, g)
        i1 = g.integers(0, N_BASE, 120)
        i2 = g.integers(0, N_BASE, 240)
        sets = [loc, loc[np.concatenate([np.arange(N_BASE), i1])], loc[np.concatenate([np.arange(N_BASE), i1, i2])]]
        vals = [value(s) for s in sets]
        if all(round(v[0], 2) == round(t, 2) for v, t in zip(vals, targets)) and printed_ok(*vals[1]):
            return sets, vals, i + 1
    raise RuntimeError("no nested triple found")


# ---------------------------------------------------------------- the simulated cases
RATE_B = int(round(100 * N_B / RES))          # records per 100 residents in panel B (6)
# The ten arrangements of N_B records (Fig. 1B and the upper part of SI Appendix, Table S17): id, panel of
# Fig. 1, label as printed in the table, and the function that draws one set of records. A pair (share, rate)
# instead of a function names the case of Fig. 1D with the same sets, which is simulated once.
ARRANGEMENTS = [
    ("like_residents", "B, first map", "Records drawn like residents", (0.0, RATE_B)),
    ("loc_160", "", "Records at 160 home locations (a mean of 1.5 per home location)", at_locations(N_B, 160)),
    ("loc_120", "B, second map", "Records at 120 home locations (a mean of 2 per home location)", (1.0, RATE_B)),
    ("loc_96", "", "Records at 96 home locations (a mean of 2.5 per home location)", at_locations(N_B, 96)),
    ("loc_80", "", "Records at 80 home locations (a mean of 3 per home location)", at_locations(N_B, 80)),
    ("densest_half", "B, third map", "Records drawn like residents, only in the densest cells that hold half of the residents",
     lambda g: draw(N_B, g, TRACT_CORE)),
    ("even_tract", "B, fourth map", "Records spread evenly over the tract", lambda g: g.random((N_B, 2)) * SIDE),
    ("even_land", "", "Records spread evenly over residential land", lambda g: draw(N_B, g, TRACT_LAND)),
    ("outside_densest", "", "Records drawn like residents, only outside the densest cells that hold half of the residents",
     lambda g: draw(N_B, g, TRACT_REST)),
    ("even_loc_140", "", "Records at 140 home locations spread evenly over the tract (a mean of 1.7 per home location)",
     at_locations(N_B, 140, even=True)),
]
# function that draws one set of records, for each arrangement
GENERATORS = {cid: (grow(N_B, f[0]) if isinstance(f, tuple) else f) for cid, _, _, f in ARRANGEMENTS}
STATS = ("h", "r_mean", "value_mean", "value_lo", "value_hi", "share_below_08")     # keys of a summary in the JSON file


def growth_id(share: float, rate: int) -> str:
    return f"grow_{share:.1f}_{rate}"


def growth_panel(share: float, rate: int) -> str:
    return "C and D" if share == 1.0 and rate in (3, 6, 12) else "D"


def growth_label(records: int) -> str:
    return f"{N_BASE} records at {N_BASE} home locations, then records added up to {records}"


def main() -> None:
    t0 = time.time()
    core_cells = int(CORE.sum())
    print(f"residential cells {int(RESID.sum())} of {NC * NC}; residents per residential cell "
          f"{POP[RESID].min():.1f} to {POP.max():.1f} (median {np.median(POP[RESID]):.1f}); densest cells with half of "
          f"the residents: {core_cells} ({core_cells / RESID.sum():.3f} of residential land, {POP[CORE].sum():.0f} residents)")

    def show(cid, n, s):
        print(f"{cid:22s} n {n:3d}  value {s['value_mean']:.4f} [{s['value_lo']:.4f}, {s['value_hi']:.4f}]  below 0.8: {s['share_below_08']:.3f}  "
              f"r {s['r_mean']:.2f}  h {s['h']:.2f}", flush=True)

    # --- growth (panel D): each sampling rate is simulated separately; the case without added records once
    growth = {}
    base = None
    for si, share in enumerate(SHARES):
        for ri, rate in enumerate(RATES):
            nn = int(round(rate / 100 * RES))
            if nn == N_BASE:
                if base is None:
                    base = summarize(grow(nn, 0.0), rng(3, 0))
                s = base
            else:
                s = summarize(grow(nn, share), rng(3, si * 100 + ri))
            growth[(share, rate)] = s
    for share in SHARES:
        for rate in RATES:
            show(growth_id(share, rate), int(round(rate / 100 * RES)), growth[(share, rate)])

    # --- arrangements at 240 records (panel B and the SI table)
    summ = {}
    for i, (cid, _, _, f) in enumerate(ARRANGEMENTS):
        summ[cid] = growth[f] if isinstance(f, tuple) else summarize(f, rng(2, i))
        show(cid, N_B, summ[cid])

    # --- records drawn like residents, by number of records (SI table)
    small = {}
    for n in SMALL:
        small[n] = summarize(lambda g, n=n: draw(n, g), rng(7, n))
        show(f"like_residents_{n}", n, small[n])
    for rate in (3, 6, 12):
        n = int(round(rate / 100 * RES))
        small[n] = growth[(0.0, rate)]

    # --- the evenly spread case with other resident gradients (SI note)
    even_by_scale = {SCALE: summ["even_tract"]}
    for sc in ALT_SCALES:
        even_by_scale[sc] = summarize(GENERATORS["even_tract"], rng(8, int(sc)), scale=sc)
        show(f"even_tract_decay_{int(sc)}", N_B, even_by_scale[sc])

    # --- sets drawn in the figure
    ex = {}
    # panel C: one nested triple (the same 120 home locations with 120, 240 and 480 records)
    targets = [growth[(1.0, 3)]["value_mean"], growth[(1.0, 6)]["value_mean"], growth[(1.0, 12)]["value_mean"]]
    sets, vals, number = nested_triple(targets, rng(4, 0))
    print(f"panel C: nested triple number {number} of the stream; values {[round(v[0], 4) for v in vals]}")
    for name, s, v in zip(["C1", "C2", "C3"], sets, vals):
        ex[name] = dict(xy=np.round(s, 2).tolist(), value=v[0], r=v[1], h=v[2], records=len(s),
                        home_locations=int(len(np.unique(np.round(s, 2), axis=0))), draw_number=number)
    # panel B: first, third and fourth map (the second map is the middle set of panel C)
    for j, (name, cid) in enumerate([("B1", "like_residents"), ("B3", "densest_half"), ("B4", "even_tract")]):
        xy, v, r, h, k = first_match(GENERATORS[cid], rng(4, 10 + j), summ[cid]["value_mean"])
        ex[name] = dict(xy=np.round(xy, 2).tolist(), value=v, r=r, h=h, records=len(xy),
                        home_locations=int(len(np.unique(np.round(xy, 2), axis=0))), draw_number=k)
        print(f"{name}: set number {k} of the stream; value {v:.4f}, r {r:.2f}, h {h:.2f}")
    ex["B2"] = dict(ex["C2"])

    meta = dict(seed=SEED, k=K, cell_m=CELL, cells_per_side=NC, side_m=SIDE, residents=RES, scale_m=SCALE, peak_m=PEAK,
                strip_x_m=STRIP, block_from_m=BLOCK, n_ref=N_REF, n_ref_analysis=N_REF_ANALYSIS, n_sim=N_SIM, n_base=N_BASE,
                rates=RATES, shares=SHARES, small=SMALL, alt_scales=ALT_SCALES,
                residential_cells=int(RESID.sum()), densest_cells=core_cells, densest_residents=float(POP[CORE].sum()),
                cell_x=cx.tolist(), cell_y=cy.tolist(), cell_residents=POP.tolist(),
                cell_residential=RESID.astype(int).tolist(), cell_densest=CORE.astype(int).tolist(),
                h_by_records={str(n): h for (n, sc), (h, _) in sorted(_H.items()) if sc == SCALE},
                h_rel_sd_with_100_samples={str(n): sd for (n, sc), (_, sd) in sorted(_H.items()) if sc == SCALE})
    out = dict(meta=meta, examples=ex,
               growth=[dict(share=s, rate=r, records=int(round(r / 100 * RES)), **growth[(s, r)]) for s in SHARES for r in RATES],
               summary=summ, like_residents_by_records={str(n): small[n] for n in sorted(small)},
               even_tract_by_decay_length={str(int(sc)): even_by_scale[sc] for sc in sorted(even_by_scale)})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "example_sets.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    write_tables()
    print(f"done in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- the two CSV files
SUMMARY_COLUMNS = ["id", "fig1_panel", "case", "records", "sampling_rate", "share_added_at_sampled_home_locations",
                   "same_sets_as", "n_sim", "h_m", "r_m", "spatial_representativeness", "interval_low", "interval_high",
                   "share_of_sets_below_0_8"]
TABLE_COLUMNS = ["part", "case", "records", "sampling_rate", "share_added_at_sampled_home_locations", "h_m", "r_m",
                 "spatial_representativeness", "interval_low", "interval_high", "share_of_sets_below_0_8", "fig1_panel"]
PARTS = ("arrangements of 240 records", "records drawn like residents, by number of records",
         "records added to 120 records at 120 home locations")


def _values(s: dict, records: int, residents: int, share="") -> dict:
    """The columns that the two CSV files share, from one summary of the JSON file. The sampling rate is in
    records per 100 residents; the two shares are fractions between 0 and 1."""
    return dict(records=records, sampling_rate=100 * records / residents, share_added_at_sampled_home_locations=share,
                h_m=s["h"], r_m=s["r_mean"], spatial_representativeness=s["value_mean"], interval_low=s["value_lo"],
                interval_high=s["value_hi"], share_of_sets_below_0_8=s["share_below_08"])


def summary_rows(data: dict) -> list:
    """Rows of simulation_summary.csv from the content of example_sets.json: one row per simulated case, in the
    order of the simulation (the 27 cases of Fig. 1D, the ten arrangements, records drawn like residents for five
    small numbers of records, and the evenly spread case for two other resident gradients)."""
    meta = data["meta"]
    residents, n_base = meta["residents"], meta["n_base"]
    first_share = meta["shares"][0]
    rows = []

    def add(cid, panel, case, records, s, share="", same=""):
        rows.append(dict(id=cid, fig1_panel=panel, case=case, same_sets_as=same, n_sim=meta["n_sim"],
                         **_values(s, records, residents, share)))

    for s in data["growth"]:
        same = growth_id(first_share, s["rate"]) if s["records"] == n_base and s["share"] != first_share else ""
        add(growth_id(s["share"], s["rate"]), growth_panel(s["share"], s["rate"]), growth_label(s["records"]),
            s["records"], s, share=s["share"], same=same)
    for cid, panel, label, f in ARRANGEMENTS:
        add(cid, panel, label, N_B, data["summary"][cid], same=growth_id(*f) if isinstance(f, tuple) else "")
    for n in meta["small"]:
        add(f"like_residents_{n}", "", f"{n} records drawn like residents", n, data["like_residents_by_records"][str(n)])
    for sc in meta["alt_scales"]:
        add(f"even_tract_decay_{int(sc)}", "", f"Records spread evenly over the tract, residents with a decay length of {int(sc)} m",
            N_B, data["even_tract_by_decay_length"][str(int(sc))])
    return rows


def table_s17_rows(data: dict) -> list:
    """Rows of table_S17_simulated_sets.csv from the content of example_sets.json: one row per printed entry of
    SI Appendix, Table S17. Upper part: the ten arrangements of 240 records, labeled as in the table. Middle
    part: records drawn like residents for eight numbers of records. Lower part: the 27 combinations of sampling
    rate and share of added records at home locations already sampled. The table prints r for the upper part
    only."""
    residents = data["meta"]["residents"]
    rows = []
    for cid, panel, label, _ in ARRANGEMENTS:
        rows.append(dict(part=PARTS[0], case=label, fig1_panel=panel, **_values(data["summary"][cid], N_B, residents)))
    for n, s in sorted(data["like_residents_by_records"].items(), key=lambda kv: int(kv[0])):
        rows.append(dict(part=PARTS[1], case=f"{n} records drawn like residents", fig1_panel="", **_values(s, int(n), residents)))
    for s in data["growth"]:
        rows.append(dict(part=PARTS[2], case=growth_label(s["records"]), fig1_panel=growth_panel(s["share"], s["rate"]),
                         **_values(s, s["records"], residents, share=s["share"])))
    return rows


def write_csv(path: Path, columns: list, rows: list) -> None:
    """Write rows as a CSV file with line feeds. Whole numbers are written as integers and all other numbers with
    the shortest text that gives the same number back (full precision)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({c: (repr(row[c]) if isinstance(row[c], float) else row[c]) for c in columns})


def write_tables(summary_path: Path | None = None, table_path: Path | None = None) -> None:
    """Write simulation_summary.csv and table_S17_simulated_sets.csv from the stored example_sets.json."""
    data = json.loads((OUT / "example_sets.json").read_text(encoding="utf-8"))
    rows = summary_rows(data)
    write_csv(summary_path or OUT / "simulation_summary.csv", SUMMARY_COLUMNS, rows)
    table = table_s17_rows(data)
    write_csv(table_path or TABLE_S17, TABLE_COLUMNS, table)
    print(f"simulation summary: {len(rows)} rows; table S17: {len(table)} rows")


if __name__ == "__main__":
    if "--table" in sys.argv[1:]:
        write_tables()
    else:
        main()
