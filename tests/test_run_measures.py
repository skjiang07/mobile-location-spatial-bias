"""Software tests of measure/run_measures.py on areas generated in memory.

These are tests of the code only. The areas are small cases whose result can be checked by hand, or random numbers
generated in memory. They are not a dataset and they say nothing about any dataset of the paper. The tests on random
areas compare every column of every output table with the same quantity computed a second time, by a direct call of
the functions of measure/ inside the test.

Three tests write a small random table to a temporary folder, run measure/run_measures.py on it (from the command
line, and through its function main) and remove the folder. Nothing else is written to disk.

Run as a script (python -B test_run_measures.py) or with pytest (python -B -m pytest test_run_measures.py). The
test that passes the output of --areas to the code of models/ needs statsmodels and patsy. Without them this test
is skipped: the script prints "skipped" for it and counts it separately from the tests that passed.
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

from measure import bootstrap as bs  # noqa: E402
from measure import joint_outcomes as jo  # noqa: E402
from measure import ranks  # noqa: E402
from measure import run_measures as rm  # noqa: E402
from measure import sampling_rate as rates  # noqa: E402

SCRIPT = PACKAGE / "measure" / "run_measures.py"
VALUE, DENSITY = "spatial_representativeness", "population_density"
BOTH = "near_proportional_and_representative_residents_pct"
JOINT = ["residents_in_areas_with_value_pct", "representative_residents_pct", BOTH,
         "near_proportional_only_residents_pct", "representative_only_residents_pct", "neither_residents_pct",
         "exactly_one_residents_pct"]
RATE = ["total_variation_distance", "sampling_rate", "near_proportional_residents_pct",
        "under_sampled_residents_pct", "over_sampled_residents_pct", "records_in_over_sampled_areas_pct"]


def interval_columns(names):
    return [c for name in names for c in (name, name + "_ci_low", name + "_ci_high")]


# Columns of the output files, as README.md of measure/ lists them.
OUTPUT_COLUMNS = {
    "table1_sampling_rate": ["dataset", "state", "scale", "n_areas", "near_proportional_residents_pct",
                             "total_variation_distance"],
    "table1_spatial_representativeness": ["dataset", "state", "scale", "n_areas", "residents_in_areas_with_value_pct",
                                          "mean_spatial_representativeness", "representative_residents_pct", BOTH,
                                          "correlation_with_sampling_rate", "correlation_ci_low",
                                          "correlation_ci_high"],
    "fig2_panel_a": ["dataset", "state", "decile", "relative_sampling_rate", "mean_spatial_representativeness",
                     "ci_low", "ci_high", "median_sampling_rate", "n_areas"],
    "fig2_panel_b": ["dataset", "state", "outcome", "residents_pct"],
    "table_S02_sampling_rate_metrics": (["dataset", "state", "scale"] + interval_columns(RATE)
                                        + ["n_areas", "n_counties", "records", "residents"]),
    "table_S03a_joint_outcomes": ["dataset", "state", "scale"] + interval_columns(JOINT),
    "table_S03b_mean_and_correlation": ["dataset", "state", "scale"] + interval_columns(
        ["mean_spatial_representativeness", "correlation_with_sampling_rate"]),
    "table_S03_note_adjusted_correlation": ["dataset", "state", "scale"] + interval_columns(
        ["adjusted_correlation_with_sampling_rate"]) + ["n_areas"],
    "table_S04_thresholds": ["dataset", "state", "scale", "threshold", BOTH],
    "figS1_panel_b": ["dataset", "state", "scale"] + interval_columns(["near_proportional_residents_pct"]),
    "figS1_panel_c": ["dataset", "state", "scale"] + interval_columns(["total_variation_distance"]),
    "figS3_panel_a": ["dataset", "state", "scale", "p10", "p25", "median", "p75", "p90", "mean"],
    "figS3_panel_b": ["dataset", "state", "outcome"] + interval_columns(["residents_pct"]),
}
RATE_FILES = ["table1_sampling_rate", "table_S02_sampling_rate_metrics", "figS1_panel_b", "figS1_panel_c"]
AREA_COLUMNS = ["sampling_rate", "relative_sampling_rate", "sampling_rate_class", "joint_outcome",
                "rank_sampling_rate", "rank_spatial_representativeness", "discrepancy", "decile"]
SCALES = ["county", "census_tract", "block_group"]


# --------------------------------------------------------------------------------------------- helpers
class Skipped(Exception):
    """A test that cannot run in this environment."""


def raises(text, function, *args, **kwargs):
    """The message of the error if function(*args, **kwargs) raises a ValueError with `text` in the message."""
    try:
        function(*args, **kwargs)
    except ValueError as error:
        assert text in str(error), f"{text!r} is not in the message: {error}"
        return str(error)
    raise AssertionError(f"ValueError with {text!r} was not raised")


def close(a, b, tol=1e-12):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tol, equal_nan=True))


def run(table, **options):
    """run_measures.run without its progress lines; any warning is an error."""
    options.setdefault("n_resamples", 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return rm.run(table, log=lambda *a: None, **options)


def is_interval_end(column):
    return column.endswith("ci_low") or column.endswith("ci_high")


def frame(**columns):
    return pd.DataFrame(columns)


def random_areas(name="random test areas", state="FL", seed=1, n_counties=12, tracts=12, groups=2, values=True):
    """Random areas (test data, not a dataset) at the three scales, with the columns of the input table.

    Block groups are drawn first; census tracts and counties hold the sums of their block groups. Spatial
    representativeness is drawn separately at each scale and tends to be lower where the sampling rate is higher.
    It is empty where an area has fewer than six records and in every seventh area, and 0 in one census tract (a
    value that counts as not defined). One county has census tracts without any value. With values=False the
    column is empty in every row.
    """
    rng = np.random.default_rng(seed)
    n = n_counties * tracts * groups
    county = np.repeat(np.arange(n_counties), tracts * groups)
    tract = np.repeat(np.arange(n_counties * tracts), groups)
    residents = rng.integers(300, 3000, n).astype(float)
    rate = np.exp(rng.normal(-2.6, 0.3, n_counties)[county] + rng.normal(0, 0.6, n))
    records = rng.poisson(residents * rate).astype(float)
    records[rng.random(n) < 0.04] = 0.0
    blocks = frame(county=[f"{c:03d}" for c in county], tract=[f"{c:03d}{t % tracts:03d}" for c, t in zip(county, tract)],
                   residents=residents, records=records)
    blocks["area"] = blocks["tract"] + [str(i % groups) for i in range(n)]
    parts = []
    for scale, by in (("county", "county"), ("census_tract", "tract"), ("block_group", "area")):
        sums = blocks.groupby(by, sort=False)[["residents", "records"]].sum()
        t = frame(area=sums.index.to_numpy(), county=[label[:3] for label in sums.index],
                  residents=sums["residents"].to_numpy(), records=sums["records"].to_numpy())
        k = len(t)
        relative = (t["records"] / t["residents"]) / (t["records"].sum() / t["residents"].sum())
        value = np.clip(0.95 - 0.12 * relative.to_numpy() + rng.normal(0, 0.12, k), 0.05, 1.0)
        value[(t["records"] < 6).to_numpy() | (np.arange(k) % 7 == 3)] = np.nan
        if scale == "census_tract":
            value[5] = 0.0
            value[(t["county"] == "002").to_numpy()] = np.nan
        t[VALUE] = value if values else np.nan
        t[DENSITY] = rng.normal(7, 1.5, k)
        t.loc[t.index[::11], DENSITY] = np.nan
        t.insert(0, "scale", scale)
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    t.insert(0, "state", state)
    t.insert(0, "dataset", name)
    return t[["dataset", "state", "scale", "area", "county", "residents", "records", VALUE, DENSITY]]


def two_datasets():
    """Two random datasets; the second has no value of spatial representativeness. Block groups come first in the
    rows of the first dataset, so the order of the output cannot be the order of the scales in the input."""
    first = random_areas("random test areas B", "CA", seed=11)
    first = pd.concat([first[first["scale"] == s] for s in ("block_group", "county", "census_tract")])
    second = random_areas("random test areas A", "FL", seed=12, values=False)
    return pd.concat([first, second], ignore_index=True)


def rows_of(table, **where):
    for column, label in where.items():
        table = table[table[column] == label]
    return table.reset_index(drop=True)


# --------------------------------------------------------------------------------------------- cases checked by hand
def test_sampling_rate_by_hand():
    # Four counties with 100 residents each and 0, 6, 10 and 24 records: 40 records, 400 residents, 10 records per 100
    # residents. Sampling rates relative to the statewide rate: 0, 0.6, 1.0, 2.4, so the areas are without records,
    # under-sampled, near-proportional and over-sampled. Shares of records 0, 0.15, 0.25, 0.6; shares of residents 0.25.
    t = frame(dataset="hand", scale="county", county=list("abcd"), residents=100.0, records=[0.0, 6.0, 10.0, 24.0])
    out = run(t)
    assert sorted(out) == sorted(RATE_FILES)                                   # no column of spatial representativeness
    row = out["table_S02_sampling_rate_metrics"].iloc[0]
    assert close(row["total_variation_distance"], 0.5 * (0.25 + 0.10 + 0.0 + 0.35))
    assert close(row["sampling_rate"], 10.0) and close(row["near_proportional_residents_pct"], 25.0)
    assert close(row["under_sampled_residents_pct"], 50.0)                     # the area without records included
    assert close(row["over_sampled_residents_pct"], 25.0) and close(row["records_in_over_sampled_areas_pct"], 60.0)
    assert row["n_areas"] == 4 and row["n_counties"] == 4 and row["records"] == 40 and row["residents"] == 400
    first = out["table1_sampling_rate"].iloc[0]
    assert first["n_areas"] == 4 and close(first["near_proportional_residents_pct"], 25.0)
    assert close(first["total_variation_distance"], 0.35)
    assert close(out["figS1_panel_b"]["near_proportional_residents_pct"], [25.0])
    assert close(out["figS1_panel_c"]["total_variation_distance"], [0.35])
    # the table has no column state, so no output file has one
    assert all("state" not in table.columns for table in out.values())
    # Both limits of the band belong to it: relative sampling rates of 0.8, 1.0, 1.25 and 0.95 are all near-proportional.
    limits = run(t.assign(records=[8.0, 10.0, 12.5, 9.5]))["table_S02_sampling_rate_metrics"].iloc[0]
    assert close(limits["near_proportional_residents_pct"], 100.0) and close(limits["under_sampled_residents_pct"], 0.0)
    assert close(limits["total_variation_distance"], 0.5 * (0.05 + 0.0 + 0.0625 + 0.0125))
    # records need not be whole numbers, and the residents of the areas weight the shares
    weighted = run(t.assign(residents=[100.0, 300.0, 100.0, 100.0], records=[0.0, 30.5, 10.0, 19.5]))
    row = weighted["table_S02_sampling_rate_metrics"].iloc[0]         # relative rates 0, 1.0167, 1.0, 1.95
    assert close(row["sampling_rate"], 10.0) and close(row["near_proportional_residents_pct"], 100 * 400 / 600)
    assert close(row["over_sampled_residents_pct"], 100 / 6) and close(row["records_in_over_sampled_areas_pct"], 32.5)


def hand_tracts():
    """Six census tracts in three counties. 100 records and 1,000 residents: 10 records per 100 residents.
    Relative sampling rates 1.0, 0, 1.0, 0.9, 2.5, 0.1: tracts 0, 2 and 3 are near-proportional. Tract 1 has no
    records and no value. Representative (0.8 or more): tracts 0, 3 and 4."""
    return frame(dataset="hand", state="FL", scale="census_tract", area=list("pqrstu"), county=list("aabbcc"),
                 residents=[100.0, 100.0, 200.0, 200.0, 200.0, 200.0], records=[10.0, 0.0, 20.0, 18.0, 50.0, 2.0],
                 spatial_representativeness=[0.9, np.nan, 0.7, 0.8, 0.85, 0.5])


def test_joint_outcomes_by_hand():
    out = run(hand_tracts())
    # residents of the tracts with a value: 900 of 1,000; representative 500; both (tracts 0, 3) 300; near-proportional
    # only (tract 2) 200; representative only (tract 4) 200; neither (tract 5) 200
    row = out["table_S03a_joint_outcomes"].iloc[0]
    expected = [90.0, 100 * 500 / 900, 100 * 300 / 900, 100 * 200 / 900, 100 * 200 / 900, 100 * 200 / 900, 100 * 400 / 900]
    assert close(row[JOINT].to_numpy(float), expected)
    first = out["table1_spatial_representativeness"].iloc[0]
    assert first["n_areas"] == 5 and close(first["residents_in_areas_with_value_pct"], 90.0)
    assert close(first["mean_spatial_representativeness"], (90 + 140 + 160 + 170 + 100) / 900)
    assert close(first["representative_residents_pct"], 100 * 500 / 900) and close(first[BOTH], 100 * 300 / 900)
    assert out["table1_sampling_rate"].iloc[0]["n_areas"] == 6                # all analyzed areas
    # Fig. 2B and Fig. S3B: the four outcomes, each file in the order of its figure
    b = out["fig2_panel_b"]
    assert list(b["outcome"]) == ["near_proportional_only", "both", "representative_only", "neither"]
    assert close(b["residents_pct"], [100 * 200 / 900, 100 * 300 / 900, 100 * 200 / 900, 100 * 200 / 900])
    s3 = out["figS3_panel_b"]
    assert list(s3["outcome"]) == ["both", "near_proportional_only", "representative_only", "neither"]
    assert close(s3["residents_pct"], [100 * 300 / 900, 100 * 200 / 900, 100 * 200 / 900, 100 * 200 / 900])
    # Table S4. c = 0.70: band 0.7 to 1.43, value 0.7 or more: tracts 0, 2, 3. c = 0.75 and 0.80: tracts 0, 3.
    # c = 0.85 and 0.90: tract 0 only (tract 3 has the value 0.8).
    s4 = out["table_S04_thresholds"]
    assert close(s4["threshold"], [0.70, 0.75, 0.80, 0.85, 0.90])
    assert close(s4[BOTH], [100 * 500 / 900, 100 * 300 / 900, 100 * 300 / 900, 100 * 100 / 900, 100 * 100 / 900])
    # Fig. S3A. Values in rising order 0.5, 0.7, 0.8, 0.85, 0.9 with 200, 200, 200, 200, 100 residents; each value
    # stands at the upper end of its share of the residents: 2/9, 4/9, 6/9, 8/9, 1.
    p = out["figS3_panel_a"].iloc[0]
    assert close(p["p10"], 0.5)                                               # below the first position
    assert close(p["p25"], 0.5 + 0.2 * (0.25 - 2 / 9) / (2 / 9))               # 0.525
    assert close(p["median"], 0.7 + 0.1 * (0.5 - 4 / 9) / (2 / 9))             # 0.725
    assert close(p["p75"], 0.8 + 0.05 * (0.75 - 6 / 9) / (2 / 9))              # 0.81875
    assert close(p["p90"], 0.85 + 0.05 * (0.9 - 8 / 9) / (1 / 9))              # 0.855
    assert close(p["mean"], 660 / 900)
    # a value of 0 counts as not defined: the tract leaves every share, the mean and the correlation
    t = hand_tracts()
    zero = run(t.assign(spatial_representativeness=[0.9, np.nan, 0.7, 0.8, 0.85, 0.0]))
    without = run(t.assign(spatial_representativeness=[0.9, np.nan, 0.7, 0.8, 0.85, np.nan]))
    for name in OUTPUT_COLUMNS:
        assert (name in zero) == (name in without)
        if name in zero:
            pd.testing.assert_frame_equal(zero[name], without[name])
    assert zero["table1_spatial_representativeness"].iloc[0]["n_areas"] == 4
    assert close(zero["table1_spatial_representativeness"].iloc[0]["residents_in_areas_with_value_pct"], 70.0)


def test_deciles_and_correlation_by_hand():
    # Ten census tracts with a value, 100 residents each, 2, 4, ..., 20 records and values 0.95, 0.90, ..., 0.50,
    # and one tract of 200 residents with 10 records and no value. 120 records and 1,200 residents: 10 per 100.
    # The deciles are formed across the ten tracts with a value, so each decile holds one tract.
    records = [2.0 * k for k in range(1, 11)] + [10.0]
    values = [round(0.95 - 0.05 * k, 2) for k in range(10)] + [np.nan]
    t = frame(dataset="hand", state="FL", scale="census_tract", area=[f"t{k}" for k in range(11)],
              county=list("aaabbbccddd"), residents=[100.0] * 10 + [200.0], records=records,
              spatial_representativeness=values)
    out = run(t)
    a = out["fig2_panel_a"]
    assert list(a["decile"]) == list(range(1, 11)) and list(a["n_areas"]) == [1] * 10
    assert close(a["median_sampling_rate"], [2.0 * k for k in range(1, 11)])
    assert close(a["relative_sampling_rate"], [0.2 * k for k in range(1, 11)])       # divided by 10 per 100 residents
    assert close(a["mean_spatial_representativeness"], values[:10])
    first = out["table1_spatial_representativeness"].iloc[0]
    assert first["n_areas"] == 10 and close(first["residents_in_areas_with_value_pct"], 100 * 1000 / 1200)
    assert close(first["correlation_with_sampling_rate"], -1.0)                       # the value falls as the rate rises
    assert close(out["table_S03b_mean_and_correlation"].iloc[0]["correlation_with_sampling_rate"], -1.0)
    rising = run(t.assign(spatial_representativeness=values[9::-1] + [np.nan]))
    assert close(rising["table1_spatial_representativeness"].iloc[0]["correlation_with_sampling_rate"], 1.0)
    # two tracts in each decile: the mean of a decile weights its tracts by residents
    pairs = pd.concat([t.iloc[:10].assign(area=[f"u{k}" for k in range(10)], residents=300.0,
                                          records=[6.0 * k for k in range(1, 11)], spatial_representativeness=0.4), t],
                      ignore_index=True)
    a = run(pairs)["fig2_panel_a"]
    assert list(a["n_areas"]) == [2] * 10
    assert close(a["mean_spatial_representativeness"], [(300 * 0.4 + 100 * v) / 400 for v in values[:10]])
    # the areas table: ranks among the ten tracts with a value. Q = (k + 0.5) / 10 in rising order of the rate,
    # S = 1 - Q, and D = max(0, Q - S) / (1 - S) = (2 Q - 1) / Q above the middle, 0 below.
    areas = run(t, areas=True)["areas"]
    q = (np.arange(10) + 0.5) / 10
    assert close(areas["rank_sampling_rate"][:10], q) and close(areas["rank_spatial_representativeness"][:10], 1 - q)
    assert close(areas["discrepancy"][:10], np.where(q > 0.5, (2 * q - 1) / q, 0.0))
    assert list(areas["decile"][:10]) == list(range(1, 11)) and pd.isna(areas["decile"][10])
    assert areas.loc[10, ["rank_sampling_rate", "rank_spatial_representativeness", "discrepancy"]].isna().all()
    assert close(areas["sampling_rate"], [2.0 * k for k in range(1, 11)] + [5.0])
    assert close(areas["relative_sampling_rate"], [0.2 * k for k in range(1, 11)] + [0.5])
    assert list(areas["sampling_rate_class"]) == (["under_sampled"] * 3 + ["near_proportional"] * 3
                                                  + ["over_sampled"] * 4 + ["under_sampled"])
    assert list(areas["joint_outcome"]) == (["representative_only"] * 3 + ["both", "near_proportional_only",
                                            "near_proportional_only"] + ["neither"] * 4 + ["no_value"])


def test_intervals_of_identical_counties():
    # Five counties that each hold the six tracts of hand_tracts(): whatever counties a resample draws, every share,
    # mean, correlation and decile mean is the same, so both ends of every interval equal the estimate.
    t = pd.concat([hand_tracts().assign(county=f"county {k}", area=[f"{k}{a}" for a in "pqrstu"]) for k in range(5)],
                  ignore_index=True)
    out, one = run(t, n_resamples=30, seed=4), run(hand_tracts())
    for name in ("table_S02_sampling_rate_metrics", "table_S03a_joint_outcomes", "table_S03b_mean_and_correlation",
                 "figS1_panel_b", "figS1_panel_c", "figS3_panel_b", "fig2_panel_a", "table1_spatial_representativeness"):
        table = out[name]
        ends = [c for c in table.columns if is_interval_end(c)]
        # the tracts with a value have four different sampling rates (tracts 0 and 2 share one), so they fill four of
        # the ten deciles; the other deciles are empty
        assert ends and (table[ends].notna().all().all() if name != "fig2_panel_a" else table[ends].notna().sum().min() == 4)
        for c in ends:
            estimate = {"ci_low": "mean_spatial_representativeness", "ci_high": "mean_spatial_representativeness",
                        "correlation_ci_low": "correlation_with_sampling_rate",
                        "correlation_ci_high": "correlation_with_sampling_rate"}.get(c, c.rsplit("_ci_", 1)[0])
            assert close(table[c], table[estimate], 1e-9), (name, c)
    # and the estimates are those of one county
    assert close(out["table_S03a_joint_outcomes"][JOINT], one["table_S03a_joint_outcomes"][JOINT], 1e-9)
    assert close(out["table_S02_sampling_rate_metrics"][RATE], one["table_S02_sampling_rate_metrics"][RATE], 1e-9)


def test_weighted_quantile_at_the_upper_end():
    # four values of equal weight stand at 0.25, 0.5, 0.75 and 1 of the cumulative weight
    v, w = [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]
    assert close(ranks.weighted_quantile(v, w, 0.5, midpoint=False), 2.0)
    assert close(ranks.weighted_quantile(v, w, 0.625, midpoint=False), 2.5)
    assert close(ranks.weighted_quantile(v, w, 0.1, midpoint=False), 1.0)
    assert close(ranks.weighted_quantile(v, w, 1.0, midpoint=False), 4.0)
    assert close(ranks.weighted_quantile(v[::-1], [1.0, 1.0, 1.0, 3.0], 0.5, midpoint=False), 1.0)   # weight 3 on 1
    assert close(ranks.weighted_quantile([3.0, 1.0, np.nan, 7.0], [1.0, 1.0, 5.0, 0.0], 0.75, midpoint=False), 2.0)
    assert np.isnan(ranks.weighted_quantile([], [], 0.5, midpoint=False))
    # the default rule (midpoints at 0.125, 0.375, 0.625, 0.875) is the one of the decile medians
    assert close(ranks.weighted_quantile(v, w, 0.5), 2.5) and close(ranks.weighted_quantile(v, w, 0.5, midpoint=True), 2.5)


# --------------------------------------------------------------------------------------------- against the functions
def expected_values(rows, scale, generator, n_resamples):
    """Every value of the output for the areas of one dataset at one scale, from direct calls of the functions of
    measure/. generator() returns a new random generator with the seed that the script uses for these areas; each
    statistic gets its own bootstrap with the same resamples. Returns {(file, column): value or list of values}."""
    n, w = rows["records"].to_numpy(float), rows["residents"].to_numpy(float)
    county = rows["county"].to_numpy()
    v = rows[VALUE].to_numpy(float)
    has = np.isfinite(v) & (v > 0)
    rate = 100.0 * n / w
    out = {}

    def interval(statistic):
        b = bs.county_cluster_bootstrap(statistic, county, n_resamples, generator())
        return [b["estimate"], b["low"], b["high"]]

    def put(files, column, triple, ends=("_ci_low", "_ci_high")):
        for name in files:
            out[name, column], out[name, column + ends[0]], out[name, column + ends[1]] = (float(x[0]) for x in triple)

    def class_share(of, classes):
        def statistic(m):
            member = np.isin(rates.classify(n, w, m), classes)
            with np.errstate(invalid="ignore", divide="ignore"):
                return 100 * (m * of)[member].sum() / (m * of).sum()
        return statistic

    tvd = interval(lambda m: rates.total_variation_distance(n, w, m))
    near = interval(lambda m: 100 * rates.near_proportional_share(n, w, m))
    put(["table_S02_sampling_rate_metrics", "figS1_panel_c"], "total_variation_distance", tvd)
    put(["table_S02_sampling_rate_metrics", "figS1_panel_b"], "near_proportional_residents_pct", near)
    s2 = ["table_S02_sampling_rate_metrics"]
    put(s2, "sampling_rate", interval(lambda m: rates.statewide_sampling_rate(n, w, m)))
    put(s2, "under_sampled_residents_pct", interval(class_share(w, ["no_records", "under_sampled"])))
    put(s2, "over_sampled_residents_pct", interval(class_share(w, ["over_sampled"])))
    put(s2, "records_in_over_sampled_areas_pct", interval(class_share(n, ["over_sampled"])))
    out.update({(s2[0], "n_areas"): len(rows), (s2[0], "n_counties"): len(set(county)), (s2[0], "records"): n.sum(),
                (s2[0], "residents"): w.sum(), ("table1_sampling_rate", "n_areas"): len(rows),
                ("table1_sampling_rate", "near_proportional_residents_pct"): float(near[0][0]),
                ("table1_sampling_rate", "total_variation_distance"): float(tvd[0][0])})
    if not has.any():
        return out
    # joint outcomes: from the labels of the areas, as shares of the residents of the areas with a value
    def outcome_share(outcomes):
        def statistic(m):
            label = jo.joint_outcome(n, w, v, m)
            with np.errstate(invalid="ignore"):
                return 100 * (m * w)[np.isin(label, outcomes)].sum() / (m * w)[has].sum()
        return statistic

    def representative(m):
        with np.errstate(invalid="ignore"):
            return 100 * (m * w)[has & (v >= 0.8)].sum() / (m * w)[has].sum()

    shares = {"residents_in_areas_with_value_pct": interval(lambda m: 100 * (m * w)[has].sum() / (m * w).sum()),
              "representative_residents_pct": interval(representative),
              BOTH: interval(outcome_share(["both"])),
              "near_proportional_only_residents_pct": interval(outcome_share(["near_proportional_only"])),
              "representative_only_residents_pct": interval(outcome_share(["representative_only"])),
              "neither_residents_pct": interval(outcome_share(["neither"])),
              "exactly_one_residents_pct": interval(outcome_share(["near_proportional_only", "representative_only"]))}
    for column, triple in shares.items():
        put(["table_S03a_joint_outcomes"], column, triple)
    mean = interval(lambda m: jo.mean_spatial_representativeness(v, w, m))
    rho = interval(lambda m: ranks.weighted_spearman(rate[has], v[has], (w * m)[has]))
    assert close(mean[0], np.average(v[has], weights=w[has]))
    put(["table_S03b_mean_and_correlation"], "mean_spatial_representativeness", mean)
    put(["table_S03b_mean_and_correlation"], "correlation_with_sampling_rate", rho)
    t1 = "table1_spatial_representativeness"
    out[t1, "correlation_with_sampling_rate"], out[t1, "correlation_ci_low"], out[t1, "correlation_ci_high"] = (
        float(x[0]) for x in rho)
    out.update({(t1, "n_areas"): int(has.sum()), (t1, "mean_spatial_representativeness"): float(mean[0][0])})
    for column in ("residents_in_areas_with_value_pct", "representative_residents_pct", BOTH):
        out[t1, column] = float(shares[column][0][0])
    out["table_S04_thresholds", "threshold"] = [0.70, 0.75, 0.80, 0.85, 0.90]
    out["table_S04_thresholds", BOTH] = [
        100 * w[np.asarray(jo.joint_outcome(n, w, v, c=c)) == "both"].sum() / w[has].sum() for c in (0.70, 0.75, 0.80, 0.85, 0.90)]
    for column, q in (("p10", 0.10), ("p25", 0.25), ("median", 0.50), ("p75", 0.75), ("p90", 0.90)):
        order = np.argsort(v[has])
        position = np.cumsum(w[has][order]) / w[has].sum()                     # upper end of each area's share
        out["figS3_panel_a", column] = float(np.interp(q, position, v[has][order]))
    out["figS3_panel_a", "mean"] = float(mean[0][0])
    if scale != "census_tract":
        return out
    out["fig2_panel_b", "outcome"] = ["near_proportional_only", "both", "representative_only", "neither"]
    out["fig2_panel_b", "residents_pct"] = [float(shares[f"{o}_residents_pct" if o != "both" else BOTH][0][0])
                                            for o in out["fig2_panel_b", "outcome"]]
    out["figS3_panel_b", "outcome"] = ["both", "near_proportional_only", "representative_only", "neither"]
    for j, part in enumerate(("residents_pct", "residents_pct_ci_low", "residents_pct_ci_high")):
        out["figS3_panel_b", part] = [float(shares[f"{o}_residents_pct" if o != "both" else BOTH][j][0])
                                      for o in out["figS3_panel_b", "outcome"]]
    # deciles: formed across the census tracts with a value, kept in every resample
    decile = np.full(len(rows), -1)
    decile[has] = ranks.sampling_rate_deciles(rate[has], w[has])

    def decile_means(m):
        weight = (w * m)[has]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (np.bincount(decile[has], weights=weight * v[has], minlength=10)
                    / np.bincount(decile[has], weights=weight, minlength=10))

    means = interval(decile_means)
    median = [ranks.weighted_quantile(rate[decile == j], w[decile == j]) for j in range(10)]
    out.update({("fig2_panel_a", "decile"): list(range(1, 11)),
                ("fig2_panel_a", "mean_spatial_representativeness"): list(means[0]),
                ("fig2_panel_a", "ci_low"): list(means[1]), ("fig2_panel_a", "ci_high"): list(means[2]),
                ("fig2_panel_a", "median_sampling_rate"): median,
                ("fig2_panel_a", "relative_sampling_rate"): [x / (100 * n.sum() / w.sum()) for x in median],
                ("fig2_panel_a", "n_areas"): list(np.bincount(decile[has], minlength=10))})
    if DENSITY in rows.columns:
        density = rows[DENSITY].to_numpy(float)
        k = has & np.isfinite(density)
        put(["table_S03_note_adjusted_correlation"], "adjusted_correlation_with_sampling_rate",
            interval(lambda m: ranks.adjusted_spearman(rate[k], v[k], density[k], county[k], (w * m)[k])))
        out["table_S03_note_adjusted_correlation", "n_areas"] = int(k.sum())
    return out


def test_every_column_against_the_measure_functions():
    table = two_datasets()
    n_resamples, seed = 40, 7
    out = run(table, n_resamples=n_resamples, seed=seed)
    assert sorted(out) == sorted(OUTPUT_COLUMNS)
    for name, columns in OUTPUT_COLUMNS.items():
        assert list(out[name].columns) == columns, name
    checked = set()
    for position, (dataset, state) in enumerate([("random test areas B", "CA"), ("random test areas A", "FL")]):
        for j, scale in enumerate(SCALES):
            rows = rows_of(table, dataset=dataset, scale=scale)
            expected = expected_values(rows, scale, lambda: np.random.default_rng([seed, position, j]), n_resamples)
            for (name, column), value in expected.items():
                got = rows_of(out[name], dataset=dataset, state=state)
                if "scale" in got.columns:
                    got = rows_of(got, scale=scale)
                assert len(got) == (len(value) if isinstance(value, list) else 1), (name, dataset, scale)
                if column == "outcome":
                    assert list(got[column]) == value
                else:
                    assert close(got[column], value), (name, column, dataset, scale)
                checked.add((name, column))
            if dataset.endswith("A"):                                    # no value: sampling-rate files only
                assert {name for name, _ in expected} == set(RATE_FILES)
    # every column of every file was compared (the labels dataset, state and scale select the rows)
    for name, columns in OUTPUT_COLUMNS.items():
        assert {c for c in columns if c not in ("dataset", "state", "scale")} == {c for f, c in checked if f == name}, name
    # the estimates do not depend on the resamples, and the intervals are in order
    for name, table_out in out.items():
        for c in table_out.columns:
            if c.endswith("ci_low"):
                high = c[:-len("low")] + "high"
                assert (table_out[c] <= table_out[high]).all(), (name, c)
    # intervals are not degenerate in random areas
    s2 = out["table_S02_sampling_rate_metrics"]
    assert (s2["total_variation_distance_ci_high"] - s2["total_variation_distance_ci_low"] > 1e-4).all()
    # the adjusted correlation uses the census tracts with a value and a population density only
    note = out["table_S03_note_adjusted_correlation"]
    tracts = rows_of(table, dataset="random test areas B", scale="census_tract")
    with_value = tracts[VALUE].notna() & (tracts[VALUE] > 0)
    assert note["n_areas"].iloc[0] == int((with_value & tracts[DENSITY].notna()).sum()) < int(with_value.sum())
    assert list(note["scale"]) == ["census_tract"]


def test_statistics_with_multiplicities_are_those_of_repeated_areas():
    # an area with multiplicity 2 counts like two rows of the table; with multiplicity 0 it is left out
    rows = rows_of(two_datasets(), dataset="random test areas B", scale="block_group")
    areas = rm.Areas(rows, "block_group")
    multiplicity = np.random.default_rng(5).integers(0, 4, areas.n_counties)[areas.county].astype(float)
    repeated = rows.iloc[bs.repeat_index(multiplicity)].reset_index(drop=True)
    assert len(repeated) > len(rows) / 2 and (multiplicity == 0).any()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        weighted, direct = areas.statistics(multiplicity), rm.Areas(repeated, "block_group").statistics()
        plain = areas.statistics()
    assert list(weighted) == list(direct) == RATE + JOINT + ["mean_spatial_representativeness",
                                                              "correlation_with_sampling_rate"]
    for name in weighted:
        assert close(weighted[name], direct[name], 1e-10), name
        assert not close(weighted[name], plain[name], 1e-6), name          # the multiplicities matter
    assert close(list(areas.statistics(np.ones(len(rows))).values()), list(plain.values()), 0.0)
    # census tracts: the decile means keep the decile of every tract, the correlation is computed with new ranks
    rows = rows_of(two_datasets(), dataset="random test areas B", scale="census_tract")
    areas = rm.Areas(rows, "census_tract")
    multiplicity = np.random.default_rng(6).integers(0, 4, areas.n_counties)[areas.county].astype(float)
    weighted = areas.statistics(multiplicity)
    v, w, rate = rows[VALUE].to_numpy(float), rows["residents"].to_numpy(float), areas.rate
    has = np.isfinite(v) & (v > 0)
    kept = ranks.summarize_deciles(rate, np.where(has, v, np.nan), w * multiplicity,
                                   decile=ranks.sampling_rate_deciles(rate, w, spatial_representativeness=v))
    again = ranks.summarize_deciles(rate, np.where(has, v, np.nan), w * multiplicity)
    got = [weighted[f"decile_{k}"] for k in range(1, 11)]
    assert close(got, kept["mean_spatial_representativeness"])
    assert not close(got, again["mean_spatial_representativeness"], 1e-6)
    assert "adjusted_correlation_with_sampling_rate" in weighted


# --------------------------------------------------------------------------------------------- behavior
def test_datasets_without_spatial_representativeness():
    table = two_datasets()
    out = run(table, n_resamples=20)
    both, first = ["random test areas B", "random test areas A"], ["random test areas B"]
    for name, t in out.items():
        expected = both if name in RATE_FILES else first
        assert list(dict.fromkeys(t["dataset"])) == expected, name
    # without the column, and with a column that is empty in every row, only the sampling-rate files are written
    plain = run(table.drop(columns=[VALUE, DENSITY]), n_resamples=20)
    empty = run(table.assign(**{VALUE: np.nan}), n_resamples=20)
    assert sorted(plain) == sorted(empty) == sorted(RATE_FILES)
    for name in RATE_FILES:
        pd.testing.assert_frame_equal(plain[name], out[name])
        pd.testing.assert_frame_equal(empty[name], out[name])
    # a dataset and scale in which no area has a value: no row at that scale, rows at the other scales
    partly = table.copy()
    partly.loc[(partly["dataset"] == "random test areas B") & (partly["scale"] == "census_tract"), VALUE] = np.nan
    out = run(partly, n_resamples=20)
    assert "fig2_panel_a" not in out and "fig2_panel_b" not in out and "figS3_panel_b" not in out
    assert "table_S03_note_adjusted_correlation" not in out
    for name in ("table1_spatial_representativeness", "table_S03a_joint_outcomes", "table_S03b_mean_and_correlation",
                 "figS3_panel_a"):
        assert list(out[name]["scale"]) == ["county", "block_group"], name
    assert list(out["table_S04_thresholds"]["scale"]) == ["county"] * 5 + ["block_group"] * 5
    # without a population density there is no adjusted correlation, and nothing else changes
    no_density = run(table.drop(columns=DENSITY), n_resamples=20)
    full = run(table, n_resamples=20)
    assert sorted(set(full) - set(no_density)) == ["table_S03_note_adjusted_correlation"]
    for name in no_density:
        pd.testing.assert_frame_equal(no_density[name], full[name])


def test_order_of_rows_and_of_the_input():
    table = two_datasets()
    out = run(table, n_resamples=20, seed=3)
    datasets = ["random test areas B", "random test areas A"]                 # the order of the input, not sorted
    s2 = out["table_S02_sampling_rate_metrics"]
    assert list(zip(s2["dataset"], s2["scale"])) == [(d, s) for d in datasets for s in SCALES]
    assert list(s2["state"]) == ["CA"] * 3 + ["FL"] * 3
    assert list(out["table1_spatial_representativeness"]["scale"]) == SCALES
    assert list(out["table_S04_thresholds"]["scale"]) == [s for s in SCALES for _ in range(5)]
    assert close(out["table_S04_thresholds"]["threshold"], [0.70, 0.75, 0.80, 0.85, 0.90] * 3)
    assert list(out["fig2_panel_a"]["decile"]) == list(range(1, 11))
    # the input is not changed
    before = table.copy()
    run(table, n_resamples=5, areas=True)
    pd.testing.assert_frame_equal(table, before)
    # the rows of a dataset in another order, with other row labels: same tables (sums differ in the last digits)
    shuffled = table.sample(frac=1.0, random_state=1)
    shuffled = pd.concat([shuffled[shuffled["dataset"] == d] for d in datasets]).set_index(np.arange(len(table)) + 50)
    other = run(shuffled, n_resamples=20, seed=3)
    for name, t in out.items():
        numbers = [c for c in t.columns if t[c].dtype != object]
        assert list(other[name].columns) == list(t.columns) and close(other[name][numbers], t[numbers], 1e-9), name
    # the datasets in the other order: the rows of the output follow
    swapped = run(pd.concat([table[table["dataset"] == d] for d in datasets[::-1]]), n_resamples=0)
    assert list(dict.fromkeys(swapped["table1_sampling_rate"]["dataset"])) == datasets[::-1]
    # a dataset in two states is two datasets
    two_states = pd.concat([table[table["dataset"] == datasets[0]], table[table["dataset"] == datasets[0]].assign(
        state="FL", records=lambda d: d["records"] * 2)], ignore_index=True)
    t1 = run(two_states)["table1_sampling_rate"]
    assert list(zip(t1["dataset"], t1["state"], t1["scale"])) == [(datasets[0], s, c) for s in ("CA", "FL") for c in SCALES]
    assert close(t1["total_variation_distance"][:3], t1["total_variation_distance"][3:])
    # one progress line for each dataset and scale, none for an area
    lines = []
    rm.run(table, n_resamples=0, log=lines.append)
    assert len(lines) == 6 and lines[0].startswith("random test areas B, CA, county: 12 areas, 12 counties, ")
    assert "areas with a value of spatial representativeness" in lines[0]


def test_seed_and_resamples():
    table = two_datasets()
    first, again, other = (run(table, n_resamples=30, seed=s) for s in (5, 5, 6))
    none = run(table)                                                         # no resamples
    changed = []
    for name, t in first.items():
        pd.testing.assert_frame_equal(t, again[name])                         # same seed, same numbers
        ends = [c for c in t.columns if is_interval_end(c)]
        points = [c for c in t.columns if c not in ends]
        pd.testing.assert_frame_equal(t[points], other[name][points])         # the estimates do not depend on the seed
        pd.testing.assert_frame_equal(t[points], none[name][points])
        assert list(none[name].columns) == list(t.columns)
        if ends:
            changed.append(name)
            assert not np.allclose(t[ends].to_numpy(float), other[name][ends].to_numpy(float), equal_nan=True), name
            assert none[name][ends].isna().all().all() and t[ends].notna().all().all(), name
    assert sorted(changed) == sorted(set(OUTPUT_COLUMNS) - {"table1_sampling_rate", "fig2_panel_b",
                                                            "table_S04_thresholds", "figS3_panel_a"})
    # the default seed is fixed, so two runs without a seed agree as well
    pd.testing.assert_frame_equal(run(table, n_resamples=10)["figS1_panel_c"],
                                  run(table, n_resamples=10, seed=rm.SEED)["figS1_panel_c"])
    assert rm.SEED == 1 and bs.N_RESAMPLES == 1000
    # the resamples of a dataset and scale do not depend on its other scales: census tracts alone, same intervals
    tracts = run(table[table["scale"] == "census_tract"], n_resamples=30, seed=5)
    full = rows_of(first["table_S02_sampling_rate_metrics"], scale="census_tract")
    pd.testing.assert_frame_equal(tracts["table_S02_sampling_rate_metrics"], full)
    pd.testing.assert_frame_equal(tracts["fig2_panel_a"], first["fig2_panel_a"])
    # every dataset and scale has its own resamples: two copies of a dataset get different intervals
    copy = table[table["dataset"] == "random test areas B"]
    twice = run(pd.concat([copy, copy.assign(dataset="copy")], ignore_index=True), n_resamples=30, seed=5)
    c = twice["figS1_panel_c"]
    assert close(c["total_variation_distance"][:3], c["total_variation_distance"][3:], 0.0)
    assert not close(c["total_variation_distance_ci_low"][:3], c["total_variation_distance_ci_low"][3:], 1e-9)
    # the same resamples serve every statistic of a dataset and scale: Fig. S1 repeats the intervals of Table S2
    s2 = first["table_S02_sampling_rate_metrics"]
    for name, column in (("figS1_panel_b", "near_proportional_residents_pct"), ("figS1_panel_c", "total_variation_distance")):
        for end in ("", "_ci_low", "_ci_high"):
            assert close(first[name][column + end], s2[column + end], 0.0)
    s3b, t1 = first["table_S03b_mean_and_correlation"], first["table1_spatial_representativeness"]
    assert close(s3b["correlation_with_sampling_rate_ci_low"], t1["correlation_ci_low"], 0.0)
    assert close(s3b["correlation_with_sampling_rate_ci_high"], t1["correlation_ci_high"], 0.0)


def test_areas_table():
    table = two_datasets()
    out = run(table, areas=True)
    areas = out["areas"]
    assert list(areas.columns) == list(table.columns) + AREA_COLUMNS and len(areas) == len(table)
    pd.testing.assert_frame_equal(areas[list(table.columns)], table)          # the rows of the input, in their order
    without = run(table)
    assert "areas" not in without and sorted(without) == sorted(set(out) - {"areas"})
    for dataset in ("random test areas B", "random test areas A"):
        for scale in SCALES:
            g = areas[(areas["dataset"] == dataset) & (areas["scale"] == scale)]
            n, w, v = (g[c].to_numpy(float) for c in ("records", "residents", VALUE))
            has = np.isfinite(v) & (v > 0)
            assert close(g["sampling_rate"], 100 * n / w)
            assert close(g["relative_sampling_rate"], (n / n.sum()) / (w / w.sum()))
            assert list(g["sampling_rate_class"]) == list(rates.classify(n, w))
            assert list(g["joint_outcome"]) == list(jo.joint_outcome(n, w, v))
            for c in AREA_COLUMNS[4:]:
                assert list(g[c].notna()) == list(has), (c, dataset, scale)   # defined on the areas with a value
            if not has.any():
                assert (g["joint_outcome"] == "no_value").all()
                continue
            q, s = ranks.weighted_rank(100 * n[has] / w[has], w[has]), ranks.weighted_rank(v[has], w[has])
            assert close(g["rank_sampling_rate"][has], q) and close(g["rank_spatial_representativeness"][has], s)
            assert close(g["discrepancy"][has], ranks.discrepancy(q, s))
            # what the model code checks: ranks with a resident-weighted mean of 0.5 on these rows
            assert abs(np.average(q, weights=w[has]) - 0.5) < 1e-12 and abs(np.average(s, weights=w[has]) - 0.5) < 1e-12
            decile = g["decile"][has].to_numpy(int)
            assert list(decile) == list(ranks.sampling_rate_deciles(100 * n[has] / w[has], w[has]) + 1)
            assert decile.min() == 1 and decile.max() == 10
    assert (areas.loc[areas["dataset"] == "random test areas A", "joint_outcome"] == "no_value").all()
    # the census tract with the value 0 has no rank and no decile
    zero = areas[(areas[VALUE] == 0)]
    assert len(zero) == 1 and zero[AREA_COLUMNS[4:]].isna().all().all() and zero["joint_outcome"].iloc[0] == "no_value"
    # without the column of spatial representativeness: sampling rate, relative sampling rate and class only
    plain = run(table.drop(columns=[VALUE, DENSITY]), areas=True)["areas"]
    assert list(plain.columns) == list(table.columns.drop([VALUE, DENSITY])) + AREA_COLUMNS[:3]
    pd.testing.assert_frame_equal(plain[AREA_COLUMNS[:3]], areas[AREA_COLUMNS[:3]])
    # other columns of the input are copied, and a column that the script would write is refused
    extra = run(table.assign(note="text", x=1.5), areas=True)["areas"]
    assert (extra["note"] == "text").all() and (extra["x"] == 1.5).all()
    message = raises("--areas writes the columns ['sampling_rate', 'decile']", run,
                     table.assign(sampling_rate=1.0, decile=1), areas=True)
    assert "rename or remove them" in message
    assert "table1_sampling_rate" in run(table.assign(sampling_rate=1.0))     # allowed without --areas


def test_areas_table_keeps_the_columns_as_passed():
    # whole-number counts stay whole numbers, text stays text, and the row index of the input is replaced
    table = two_datasets().drop(columns=DENSITY)
    integers = table.assign(residents=table["residents"].astype("int64"), records=table["records"].astype("int64"),
                            code=[f"0{i:05d}" for i in range(len(table))]).set_index(np.arange(len(table)) + 7)
    areas = run(integers, areas=True)["areas"]
    assert isinstance(areas.index, pd.RangeIndex) and areas.index[0] == 0
    assert list(areas.columns) == list(integers.columns) + AREA_COLUMNS
    assert areas["residents"].dtype == "int64" and areas["records"].dtype == "int64"
    pd.testing.assert_frame_equal(areas[list(integers.columns)], integers.reset_index(drop=True))
    assert areas["code"].iloc[0] == "000000"
    # the values of the areas do not depend on how the counts were passed
    floats = run(table, areas=True)["areas"]
    pd.testing.assert_frame_equal(areas[AREA_COLUMNS], floats[AREA_COLUMNS])


def test_statistics_without_some_resamples_are_logged():
    # Census tracts in two counties; only county "a" has records. A resample that draws county "b" twice has no
    # records: the statewide sampling rate is 0, under-sampled residents are 100 percent, near-proportional,
    # over-sampled and residents in areas with a value 0 percent, and every other statistic is not defined.
    rng = np.random.default_rng(4)
    county = np.repeat(["a", "b"], 15)
    records = np.where(county == "a", rng.integers(10, 60, 30), 0).astype(float)
    t = frame(dataset="random test areas", scale="census_tract", county=county,
              residents=rng.integers(300, 900, 30).astype(float), records=records,
              spatial_representativeness=np.where(records > 0, rng.uniform(0.3, 1.0, 30), np.nan),
              population_density=rng.normal(7, 1, 30))
    areas = rm.Areas(t, "census_tract")
    with np.errstate(all="ignore"):
        empty = areas.statistics(np.where(county == "b", 2.0, 0.0))
    defined = {"sampling_rate": 0.0, "near_proportional_residents_pct": 0.0, "under_sampled_residents_pct": 100.0,
               "over_sampled_residents_pct": 0.0, "residents_in_areas_with_value_pct": 0.0}
    assert {name: value for name, value in empty.items() if not np.isnan(value)} == defined
    # the log names every statistic with an estimate that is missing in some resamples, with its number of resamples
    n_resamples, seed = 40, 3
    lines = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = rm.run(t, n_resamples=n_resamples, seed=seed, log=lines.append)
    drawn = [m[county == "a"].sum() > 0 for m in bs.county_multiplicities(
        county, n_resamples, np.random.default_rng([seed, 0, 1]))]
    assert 0 < sum(drawn) < n_resamples
    estimate = areas.statistics()
    expected = [f"{name} {sum(drawn)}" for name in estimate if name not in defined and np.isfinite(estimate[name])]
    assert len(expected) > 10 and "decile_1 " + str(sum(drawn)) in expected
    assert len(lines) == 2 and lines[1].startswith("random test areas, census_tract: 30 areas, 2 counties, ")
    assert lines[0] == ("random test areas, census_tract: statistics defined in fewer than 40 resamples (number of "
                        "resamples in which each is defined): " + ", ".join(expected))
    # a single resample without county "a": the line says "1 resample"
    one = next(s for s in range(100) if not any(m[county == "a"].sum() > 0 for m in bs.county_multiplicities(
        county, 1, np.random.default_rng([s, 0, 1]))))
    single = []
    rm.run(t, n_resamples=1, seed=one, log=single.append)
    assert single[0].startswith("random test areas, census_tract: statistics defined in fewer than 1 resample (number "
                                "of resamples in which each is defined): total_variation_distance 0, ")
    # the intervals rest on these resamples; the output files have their usual columns
    s2 = out["table_S02_sampling_rate_metrics"]
    assert list(s2.columns) == [c for c in OUTPUT_COLUMNS["table_S02_sampling_rate_metrics"] if c != "state"]
    assert s2[[c for c in s2.columns if is_interval_end(c)]].notna().all().all()
    # in random areas of twelve counties every statistic is defined in every resample: progress lines only
    lines = []
    rm.run(two_datasets(), n_resamples=n_resamples, seed=seed, log=lines.append)
    assert len(lines) == 6 and not any("statistics defined in fewer" in line for line in lines)
    # a statistic without an estimate (here the empty deciles of five identical counties) is not named
    same = pd.concat([hand_tracts().assign(county=f"county {k}", area=[f"{k}{a}" for a in "pqrstu"]) for k in range(5)],
                     ignore_index=True)
    lines = []
    out = rm.run(same, n_resamples=n_resamples, seed=seed, log=lines.append)
    assert out["fig2_panel_a"]["mean_spatial_representativeness"].isna().sum() == 6
    assert len(lines) == 1 and "statistics defined in fewer" not in lines[0]


def test_areas_table_goes_into_the_models():
    """The census-tract rows of areas.csv with a discrepancy, joined with the ten factors, pass the input checks
    of models/; after rows are dropped, the ranks have to be computed again (README.md of measure/)."""
    try:
        sys.path.insert(0, str(PACKAGE / "models"))
        import discrepancy_model as dm
    except ImportError:
        message = "statsmodels and patsy are needed for the code of models/"
        if "pytest" in sys.modules:
            import pytest
            pytest.skip(message)
        raise Skipped(message)
    table = random_areas(seed=21)
    areas = run(table, areas=True)["areas"]
    rows = areas[(areas["scale"] == "census_tract") & areas["discrepancy"].notna()].reset_index(drop=True)
    rng = np.random.default_rng(2)
    for factor in dm.FACTORS:
        if factor != DENSITY:
            rows[factor] = rng.normal(0, 1, len(rows))
    rows[DENSITY] = rows[DENSITY].fillna(7.0)
    d = dm.prepare(rows)                                                      # accepted as it is
    assert len(d) == len(rows) and close(d["discrepancy"], rows["discrepancy"])
    fewer = rows.iloc[5:].reset_index(drop=True)                             # some areas lack a factor
    raises("not 0.5", dm.prepare, fewer)
    w = fewer["residents"].to_numpy(float)
    q = ranks.weighted_rank(fewer["sampling_rate"], w)
    s = ranks.weighted_rank(fewer[VALUE], w)
    again = fewer.assign(rank_sampling_rate=q, rank_spatial_representativeness=s, discrepancy=ranks.discrepancy(q, s))
    assert len(dm.prepare(again)) == len(fewer)


def test_input_checks():
    table = two_datasets()
    tracts = (table["dataset"] == "random test areas B") & (table["scale"] == "census_tract")
    row = table.index[tracts][4]                                              # a census tract with a value
    assert table.loc[row, VALUE] > 0
    label = "random test areas B, CA, census_tract: "

    def with_cell(column, value):
        changed = table.copy()
        changed[column] = changed[column].astype(object) if isinstance(value, str) else changed[column]
        changed.loc[row, column] = value
        return changed

    for column in ("dataset", "scale", "county", "residents", "records"):
        message = raises("column missing from the area-level table", run, table.drop(columns=column))
        assert message.endswith(": " + column)
    run(table.drop(columns=["state", "area"]))                               # optional columns
    raises("the area-level table has no rows", run, table.iloc[:0])
    message = raises("unknown scale labels ['tract']", run, with_cell("scale", "tract"))
    assert "expected ['county', 'census_tract', 'block_group']" in message
    for column in ("dataset", "state", "scale", "county", "area"):
        raises(f"missing value in column {column}", run, with_cell(column, np.nan))
    # counts
    message = raises("records must be 0 or more in every area: 1 of 144 areas has a negative or a missing number",
                     run, with_cell("records", -1.0))
    assert message.startswith(label)
    raises(label + "records must be 0 or more", run, with_cell("records", np.nan))
    raises(label + "records must be 0 or more in every area: 1 of 144 areas", run, with_cell("records", np.inf))
    message = raises("residents must be above 0 in every area", run, with_cell("residents", 0.0))
    assert message.startswith(label) and "are not analyzed" in message
    assert message.endswith(": 1 of 144 areas has no residents, a negative or a missing number")
    # counts of more than one area take the plural verb
    two = with_cell("residents", 0.0)
    two.loc[table.index[tracts][6], "residents"] = -1.0
    assert raises(label + "residents must be above 0", run, two).endswith(": 2 of 144 areas have no residents, a "
                                                                          "negative or a missing number")
    two = with_cell("records", -1.0)
    two.loc[table.index[tracts][6], "records"] = np.nan
    assert raises(label + "records must be 0 or more", run, two).endswith(": 2 of 144 areas have a negative or a "
                                                                         "missing number")
    raises(label + "residents must be above 0", run, with_cell("residents", -5.0))
    raises(label + "residents must be above 0", run, with_cell("residents", np.nan))
    raises("column records must hold numbers", run, with_cell("records", "many"))
    raises("column residents must hold numbers", run, with_cell("residents", "many"))
    # a dataset without residents, and one without records
    empty = table.copy()
    empty.loc[empty["dataset"] == "random test areas A", "residents"] = 0.0
    message = raises("random test areas A, FL, county: residents must be above 0", run, empty)
    assert message.endswith(": 12 of 12 areas have no residents, a negative or a missing number")
    empty = table.copy()
    empty.loc[empty["dataset"] == "random test areas A", "records"] = 0.0
    raises("random test areas A, FL, county: the areas have no records", run, empty)
    # areas
    twice = table.copy()
    twice.loc[row, "area"] = twice.loc[table.index[tracts][6], "area"]
    assert raises("1 row repeats the area label of another row", run, twice).startswith(label)
    run(twice.drop(columns="area"))                                          # nothing to compare without the column
    same_label = table.assign(area="one label")                              # the same label at another scale is fine
    raises("county: 11 rows repeat the area label of another row", run, same_label)
    counties = table.copy()
    county_rows = counties.index[(counties["dataset"] == "random test areas B") & (counties["scale"] == "county")]
    counties.loc[county_rows[0], "county"] = counties.loc[county_rows[1], "county"]
    message = raises("at the county scale every row is one county", run, counties.drop(columns="area"))
    assert message.endswith("the 12 rows have 11 different county labels")
    counties.loc[county_rows, "county"] = "one county"
    message = raises("at the county scale every row is one county", run, counties.drop(columns="area"))
    assert message.endswith("the 12 rows have 1 different county label")
    # spatial representativeness and population density
    for value in (1.2, -0.1, np.inf):
        message = raises(label + "spatial_representativeness must lie between 0 and 1", run, with_cell(VALUE, value))
        assert message.endswith(": 1 area has another value")
    raises("column spatial_representativeness must hold numbers", run, with_cell(VALUE, "high"))
    no_records = table.copy()
    no_records.loc[row, "records"] = 0.0
    assert raises(label + "1 area has a value of spatial representativeness and no records", run,
                  no_records).endswith("no records")
    no_records.loc[table.index[tracts][6], "records"] = 0.0
    raises(label + "2 areas have a value of spatial representativeness and no records", run, no_records)
    message = raises(label + "population_density must be a finite number, or empty", run, with_cell(DENSITY, -np.inf))
    assert message.endswith(": 1 area has an infinite value")
    # these two messages name the dataset and scale of the first affected row and count the areas of that dataset
    # and scale, then the areas of the whole table if other datasets or scales have such areas too; without the
    # column state they name dataset and scale only
    blocks = table.index[(table["dataset"] == "random test areas A") & (table["scale"] == "block_group")]
    several = with_cell(VALUE, 1.5)
    several.loc[blocks[[3, 8]], VALUE] = 2.0
    several.loc[table.index[tracts][7], VALUE] = -1.0
    message = raises(label + "spatial_representativeness must lie between 0 and 1, or be empty where the measure is "
                     "not defined: 2 areas have another value", run, several)
    assert message.endswith(": 2 areas have another value (4 in the whole table)")
    message = raises("random test areas A, block_group: spatial_representativeness must lie between 0 and 1",
                     run, several.drop(columns="state").iloc[blocks[0]:])
    assert message.endswith(": 2 areas have another value")
    several = table.copy()
    several.loc[blocks[[2, 5, 6]], DENSITY] = np.inf
    message = raises("random test areas A, FL, block_group: population_density must be a finite number, or empty: "
                     "3 areas have an infinite value", run, several)
    assert message.endswith(": 3 areas have an infinite value")
    several.loc[table.index[tracts][2], DENSITY] = -np.inf
    message = raises(label + "population_density must be a finite number, or empty", run, several)
    assert message.endswith(": 1 area has an infinite value (4 in the whole table)")
    # two scales of one dataset and state: only the areas of the scale of the first affected row are counted for its
    # label (2 census tracts), then all of them (2 census tracts and 3 block groups)
    own_blocks = table.index[(table["dataset"] == "random test areas B") & (table["scale"] == "block_group")]
    assert own_blocks.min() < table.index[tracts].min()                       # block groups come first in the rows
    for column, value, problem in ((VALUE, 1.5, "another value"), (DENSITY, np.inf, "an infinite value")):
        two_scales = table.copy()
        two_scales.loc[table.index[tracts][[3, 5]], column] = value
        two_scales.loc[own_blocks[[1, 4, 7]], column] = value
        message = raises("random test areas B, CA, block_group: " + column, run, two_scales)
        assert message.endswith(f": 3 areas have {problem} (5 in the whole table)"), message
        two_scales.loc[own_blocks[[1, 4, 7]], column] = table.loc[own_blocks[[1, 4, 7]], column]
        message = raises(label + column, run, two_scales)
        assert message.endswith(f": 2 areas have {problem}"), message
    # two datasets of the same state and scale: only the areas of the first one are counted for its label
    copy = table[table["dataset"] == "random test areas B"].assign(dataset="random test areas C")
    same_state = pd.concat([table, copy], ignore_index=True)
    first = same_state.index[(same_state["dataset"] == "random test areas B") & (same_state["scale"] == "census_tract")]
    second = same_state.index[(same_state["dataset"] == "random test areas C") & (same_state["scale"] == "census_tract")]
    same_state.loc[first[[1, 2, 4]], VALUE] = 1.1
    same_state.loc[second[[0, 3, 5, 6, 8]], VALUE] = -0.5
    message = raises(label + "spatial_representativeness must lie between 0 and 1", run, same_state)
    assert message.endswith(": 3 areas have another value (8 in the whole table)")
    message = raises("random test areas B, census_tract: spatial_representativeness", run,
                     same_state.drop(columns="state"))
    assert message.endswith(": 3 areas have another value (8 in the whole table)")
    # resamples and seed
    one_county = table[table["county"] == "003"]
    message = raises("fewer than two counties", run, one_county, n_resamples=10)
    assert message.startswith("random test areas B, CA, county: ") and "--resamples 0" in message
    assert len(run(one_county)["table1_sampling_rate"]) == 6                # without resamples one county is enough
    for value, counts in ((0.5, "1 area, 1 county, 1 area with"), (np.nan, "1 area, 1 county, 0 areas with")):
        lines = []                                                           # one area: the progress line
        rm.run(one_county.iloc[:1].assign(records=10.0, **{VALUE: value}), n_resamples=0, log=lines.append)
        assert lines[0].startswith(f"random test areas B, CA, block_group: {counts} a value of spatial "
                                   f"representativeness ("), lines
    raises("the number of resamples must be a whole number of 0 or more", run, table, n_resamples=-1)
    raises("the number of resamples must be a whole number of 0 or more", run, table, n_resamples=2.5)
    raises("the seed must be a whole number of 0 or more", run, table, seed=-1)
    # every check runs before the first resample is drawn: an error in the last dataset stops the run at once
    last = table.copy()
    last.loc[last.index[-1], "records"] = -3.0
    lines = []
    try:
        rm.run(last, n_resamples=50, log=lines.append)
    except ValueError as error:
        assert str(error).startswith("random test areas A, FL, block_group: records must be 0 or more")
    else:
        raise AssertionError("ValueError was not raised")
    assert lines == []


# --------------------------------------------------------------------------------------------- command line
def test_command_line_end_to_end():
    """Writes a small random table to a temporary folder and runs python run_measures.py on it."""
    table = two_datasets()
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        rm.write_table(table, folder / "areas of the test.csv")
        command = [sys.executable, "-B", str(SCRIPT), "--input", str(folder / "areas of the test.csv"), "--resamples", "30"]

        def call(out, *options):
            done = subprocess.run(command + ["--out", str(folder / out), *options], capture_output=True, text=True,
                                  env=environment)
            files = {p.name: p.read_bytes() for p in sorted((folder / out).iterdir())} if (folder / out).exists() else {}
            return done, files

        done, first = call("first", "--seed", "8")
        assert done.returncode == 0 and done.stderr == "", done.stderr[-2000:]
        _, again = call("a new folder/again", "--seed", "8")                   # the folders are created
        _, other = call("other", "--seed", "9")
        default, with_areas = call("default", "--areas")
        assert default.returncode == 0, default.stderr[-2000:]
        _, default_again = call("default again", "--areas")
        # without --resamples and --seed: 1,000 resamples and seed 1 (the counties of one dataset, a quick run)
        counties = table[(table["dataset"] == "random test areas A") & (table["scale"] == "county")]
        rm.write_table(counties, folder / "counties.csv")
        plain = subprocess.run(command[:4] + [str(folder / "counties.csv"), "--out", str(folder / "plain")],
                               capture_output=True, text=True, env=environment)
        assert plain.returncode == 0 and plain.stderr == "", plain.stderr[-2000:]
        plain_files = {p.name: p.read_bytes() for p in sorted((folder / "plain").iterdir())}
        # an invalid table: no output folder, and a last line that names the dataset, the scale and the problem
        bad = table.copy()
        bad.loc[bad.index[-1], "records"] = -3.0
        rm.write_table(bad, folder / "bad.csv")
        failed = subprocess.run(command[:4] + [str(folder / "bad.csv"), "--out", str(folder / "none")],
                                capture_output=True, text=True, env=environment)
        assert failed.returncode != 0 and not (folder / "none").exists()
        assert failed.stderr.strip().splitlines()[-1].startswith(
            "ValueError: random test areas A, FL, block_group: records must be 0 or more in every area")
        tables = {name[:-4]: rm.read_table(folder / "first" / name) for name in first}
        areas = rm.read_table(folder / "default" / "areas.csv")
        read_back = rm.read_table(folder / "areas of the test.csv")
    # file names; a second run with the same seed writes the same bytes
    assert sorted(first) == sorted(f"{name}.csv" for name in OUTPUT_COLUMNS)
    assert first == again and with_areas == default_again
    assert sorted(with_areas) == sorted(list(first) + ["areas.csv"])
    # another seed: other bytes in the files with intervals, and only in the interval columns
    with_intervals = {f"{name}.csv" for name, columns in OUTPUT_COLUMNS.items() if any(map(is_interval_end, columns))}
    assert len(with_intervals) == 9
    for name in first:
        assert (first[name] != other[name]) == (name in with_intervals), name
    in_memory = run(read_back, n_resamples=30, seed=8)
    other_in_memory = run(read_back, n_resamples=30, seed=9)
    for name, columns in OUTPUT_COLUMNS.items():
        t = tables[name]
        assert list(t.columns) == columns, name                               # names and order of the columns
        # full precision: the file holds the numbers of run() digit for digit
        pd.testing.assert_frame_equal(t, in_memory[name], check_exact=True, check_dtype=False)
        points = [c for c in columns if not is_interval_end(c)]
        pd.testing.assert_frame_equal(t[points], other_in_memory[name][points], check_exact=True, check_dtype=False)
    # the default is seed 1 and 1,000 resamples; --resamples 30 was given, so only the seed differs from the first run
    assert with_areas["figS1_panel_c.csv"] != first["figS1_panel_c.csv"]
    assert with_areas["figS1_panel_c.csv"] == rm_bytes(run(read_back, n_resamples=30, seed=1)["figS1_panel_c"])
    # LF line ends, a header line, and one line per row
    for name, content in with_areas.items():
        assert b"\r" not in content and content.endswith(b"\n") and not content.endswith(b"\n\n"), name
    assert first["table_S04_thresholds.csv"].count(b"\n") == 1 + 15
    # order of the rows: datasets as in the input, scales county, census tract, block group
    datasets = ["random test areas B", "random test areas A"]
    s2 = tables["table_S02_sampling_rate_metrics"]
    assert list(zip(s2["dataset"], s2["state"], s2["scale"])) == [(d, s, c) for d, s in zip(datasets, ("CA", "FL"))
                                                                   for c in SCALES]
    assert list(tables["table1_spatial_representativeness"]["scale"]) == SCALES
    assert list(tables["fig2_panel_a"]["decile"]) == list(range(1, 11))
    assert list(tables["fig2_panel_b"]["outcome"]) == ["near_proportional_only", "both", "representative_only", "neither"]
    assert list(tables["figS3_panel_b"]["outcome"]) == ["both", "near_proportional_only", "representative_only", "neither"]
    assert list(tables["table_S04_thresholds"]["threshold"]) == [0.7, 0.75, 0.8, 0.85, 0.9] * 3
    # the dataset without a value is in the sampling-rate files only
    for name, t in tables.items():
        assert ("random test areas A" in set(t["dataset"])) == (name in RATE_FILES), name
    # what the run prints: one line per dataset and scale and one per file, nothing per area
    lines = done.stdout.strip().splitlines()
    rows = {name: len(tables[name]) for name in tables_order()}
    assert len(lines) == 6 + 13 and lines[-13:] == [f"wrote {name}.csv ({n} row{'' if n == 1 else 's'})"
                                                    for name, n in rows.items()]
    assert "wrote table_S03_note_adjusted_correlation.csv (1 row)" in lines and rows["table1_sampling_rate"] == 6
    assert default.stdout.strip().splitlines()[-1] == f"wrote areas.csv ({len(table)} rows)"
    assert len(default.stdout.strip().splitlines()) == 6 + 13 + 1
    # the run without options: the four sampling-rate files, with the intervals of 1,000 resamples and seed 1
    assert sorted(plain_files) == sorted(f"{name}.csv" for name in RATE_FILES)
    by_default = run(counties.reset_index(drop=True), n_resamples=1000, seed=1)
    assert plain_files["table_S02_sampling_rate_metrics.csv"] == rm_bytes(by_default["table_S02_sampling_rate_metrics"])
    assert plain_files["table_S02_sampling_rate_metrics.csv"] != rm_bytes(
        run(counties.reset_index(drop=True), n_resamples=100, seed=1)["table_S02_sampling_rate_metrics"])
    # areas.csv: the rows of the input with the new columns; labels are read as text and keep their leading zeros
    assert list(areas.columns) == list(table.columns) + AREA_COLUMNS and len(areas) == len(table)
    assert list(areas["county"].unique()[:3]) == ["000", "001", "002"] and list(areas["area"][:2]) == ["0000000", "0000001"]
    as_text = pd.read_csv(io.BytesIO(with_areas["areas.csv"]), dtype=str)
    assert set(as_text["decile"].dropna()) == {str(d) for d in range(1, 11)}  # whole numbers, or an empty cell
    assert as_text["decile"].isna().any() and as_text["decile"].notna().any()
    expected = run(read_back, areas=True)["areas"]
    expected["decile"] = expected["decile"].astype(float)                    # whole numbers and empty cells in the file
    pd.testing.assert_frame_equal(areas, expected, check_exact=True, check_dtype=False)


def test_areas_file_repeats_the_input_text():
    """Writes a small random table with extra columns to a temporary folder and calls run_measures.main on it:
    every column of the input appears in areas.csv with the text of the input file."""
    table = random_areas(seed=31, n_counties=4, tracts=5).drop(columns=DENSITY)
    table = table.assign(residents=table["residents"].astype("int64"), records=table["records"].astype("int64"))
    lines = table.to_csv(index=False, lineterminator="\n").splitlines()
    notes = ["1e5", "007", "NA", " x", " ", "x "]                            # cells with spaces keep them
    lines = [lines[0] + ",code,note,empty"] + [
        f"{line},0{i:04d},{notes[i % len(notes)]},{'' if i % 2 else 'x'}" for i, line in enumerate(lines[1:])]
    # a value of spatial representativeness written with 16 digits; the file holds whole-number counts
    first = lines[1].split(",")
    assert first[5].isdigit() and first[6].isdigit()
    first[7] = "0.7000000000000000"
    lines[1] = ",".join(first)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "input.csv").write_text("\n".join(lines) + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            rm.main(["--input", str(folder / "input.csv"), "--out", str(folder / "out"), "--resamples", "20",
                     "--areas"])
        written = (folder / "out" / "areas.csv").read_text().splitlines()
        summary = {p.name: p.read_bytes() for p in (folder / "out").iterdir() if p.name != "areas.csv"}
        expected = run(rm.read_table(folder / "input.csv"), n_resamples=20, areas=True)
    assert len(written) == len(lines)
    for given, line in zip(lines, written):
        assert line.startswith(given + ","), (given, line)                  # the text of every input cell
    assert written[0] == lines[0] + "," + ",".join(AREA_COLUMNS)
    added = pd.read_csv(io.StringIO("\n".join(written)), dtype=str, na_filter=False)
    assert added.loc[0, "code"] == "00000" and list(added["note"][:6]) == notes and added.loc[1, "empty"] == ""
    assert added.loc[0, VALUE] == "0.7000000000000000" and "." not in added.loc[0, "residents"]
    # the values of the areas and the other files are those of the table as read for the computation
    computed = rm.read_table(io.StringIO("\n".join(written)))[AREA_COLUMNS]
    reference = expected.pop("areas")[AREA_COLUMNS]
    reference["decile"] = reference["decile"].astype(float)
    pd.testing.assert_frame_equal(computed, reference, check_exact=True, check_dtype=False)
    assert summary == {f"{name}.csv": rm_bytes(t) for name, t in expected.items()} and len(summary) == 12


def test_areas_file_with_row_names():
    """A CSV file whose data rows begin with a row name that has no field in the header (as R writes a table by
    default) gives the same files as the file without row names: the row names are not copied to areas.csv, and
    each row of areas.csv holds the input text and the values of the same area. A file that changes while the script
    runs stops it before anything is written."""
    lines = random_areas(seed=32, n_counties=4, tracts=5).to_csv(index=False, lineterminator="\n").splitlines()
    named = [lines[0]] + [f'"{i + 1}",{line}' for i, line in enumerate(lines[1:])]
    options = ["--resamples", "20", "--areas"]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "plain.csv").write_text("\n".join(lines) + "\n")
        (folder / "named.csv").write_text("\n".join(named) + "\n")
        files = {}
        for name in ("plain", "named"):
            with contextlib.redirect_stdout(io.StringIO()):
                rm.main(["--input", str(folder / f"{name}.csv"), "--out", str(folder / name), *options])
            files[name] = {p.name: p.read_bytes() for p in sorted((folder / name).iterdir())}
        # the input file is rewritten after the computation: one more row, or a renamed column
        original = rm.run
        try:
            for changed in (lines + [lines[1]], [lines[0].replace("area", "label")] + lines[1:]):
                def run_then_change(*args, changed=changed, **kwargs):
                    out = original(*args, **kwargs)
                    (folder / "plain.csv").write_text("\n".join(changed) + "\n")
                    return out

                rm.run = run_then_change
                (folder / "plain.csv").write_text("\n".join(lines) + "\n")
                with contextlib.redirect_stdout(io.StringIO()):
                    raises("the input file read as text has other rows or columns than the area-level table",
                           rm.main, ["--input", str(folder / "plain.csv"), "--out", str(folder / "changed"), *options])
        finally:
            rm.run = original
        assert not (folder / "changed").exists()
    assert len(files["plain"]) == 14 and files["named"] == files["plain"]
    written = files["named"]["areas.csv"].decode().splitlines()
    assert len(written) == len(lines) and written[0] == lines[0] + "," + ",".join(AREA_COLUMNS)
    assert all(line.startswith(given + ",") for given, line in zip(lines, written))


def rm_bytes(table):
    """The bytes that run_measures.write_table writes for a table."""
    with tempfile.TemporaryDirectory() as folder:
        rm.write_table(table, Path(folder) / "table.csv")
        return (Path(folder) / "table.csv").read_bytes()


def tables_order():
    """Order in which the script writes its files."""
    return ["table1_sampling_rate", "table1_spatial_representativeness", "fig2_panel_a", "fig2_panel_b",
            "table_S02_sampling_rate_metrics", "table_S03a_joint_outcomes", "table_S03b_mean_and_correlation",
            "table_S03_note_adjusted_correlation", "table_S04_thresholds", "figS1_panel_b", "figS1_panel_c",
            "figS3_panel_a", "figS3_panel_b"]


TESTS = [function for name, function in list(globals().items()) if name.startswith("test_") and callable(function)]

if __name__ == "__main__":
    print("Software tests of measure/run_measures.py on areas generated in memory (tests of the code, not a dataset).")
    passed = skipped = 0
    for test in TESTS:
        try:
            test()
        except Skipped as reason:
            skipped += 1
            print(f"skipped  {test.__name__}: {reason}")
            continue
        passed += 1
        print(f"ok  {test.__name__}")
    print(f"{passed} tests passed" + (f", {skipped} skipped" if skipped else ""))
