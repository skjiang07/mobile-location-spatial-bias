"""Apply the measures to an area-level table and write one CSV file per table or figure panel of the paper.

    python -B run_measures.py --input <area-level table> --out <folder> [--resamples 1000] [--seed 1] [--areas]

--input      CSV file with one row per area of a dataset at the county, census-tract or block-group scale
             (columns in README.md): dataset, scale, county, residents and records; optional state, area,
             spatial_representativeness and population_density.
--out        folder for the output files (created if it does not exist).
--resamples  number of resamples of the county-cluster bootstrap (default 1000, as in the paper); 0 writes the
             estimates without intervals.
--seed       seed of the resamples (default 1). A second run with the same seed writes the same files.
--areas      also write areas.csv: the rows and columns of the input with the text of the input file, then the
             sampling rate, the class, the joint outcome, the two ranks, the discrepancy and the sampling-rate decile
             of every area.

Files written to the output folder (each has a file of the same name in results/, with the columns of that file
first and in the same order; a file without rows is not written)
  table1_sampling_rate.csv                 Table 1, upper part: near-proportional residents, total variation distance
  table_S02_sampling_rate_metrics.csv      Table S2: sampling-rate metrics with intervals
  figS1_panel_b.csv                        Fig. S1B: residents in near-proportional areas
  figS1_panel_c.csv                        Fig. S1C: total variation distance
and, for the datasets and scales that have values of spatial representativeness,
  table1_spatial_representativeness.csv    Table 1, lower part
  table_S03a_joint_outcomes.csv            Table S3, upper part: residents by joint outcome
  table_S03b_mean_and_correlation.csv      Table S3, lower part: mean and correlation with the sampling rate
  table_S03_note_adjusted_correlation.csv  Table S3, note: adjusted census-tract correlation (needs population_density)
  table_S04_thresholds.csv                 Table S4: near-proportional and representative for other thresholds
  fig2_panel_a.csv                         Fig. 2A: mean spatial representativeness by sampling-rate decile
  fig2_panel_b.csv                         Fig. 2B: residents by joint outcome, census tracts
  figS3_panel_a.csv                        Fig. S3A: resident-weighted distribution of spatial representativeness
  figS3_panel_b.csv                        Fig. S3B: residents by joint outcome with intervals, census tracts

Every number comes from the functions of this folder (sampling_rate.py, joint_outcomes.py, ranks.py, bootstrap.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # the package folder, which holds "measure"

from measure import bootstrap as bs  # noqa: E402
from measure import joint_outcomes as jo  # noqa: E402
from measure import ranks  # noqa: E402
from measure import sampling_rate as rates  # noqa: E402

SCALES = ["county", "census_tract", "block_group"]
TEXT_COLUMNS = {"dataset": str, "state": str, "scale": str, "county": str, "area": str}
REQUIRED = ["dataset", "scale", "county", "residents", "records"]
VALUE = "spatial_representativeness"
DENSITY = "population_density"
SEED = 1
N_DECILES = 10
PERCENTILES = (("p10", 0.10), ("p25", 0.25), ("median", 0.50), ("p75", 0.75), ("p90", 0.90))

# Statistics with an interval, under the names of their columns in the output files.
RATE_STATISTICS = ["total_variation_distance", "sampling_rate", "near_proportional_residents_pct",
                   "under_sampled_residents_pct", "over_sampled_residents_pct", "records_in_over_sampled_areas_pct"]
# key of joint_outcomes.joint_outcome_shares -> column
JOINT_COLUMNS = {"in_areas_with_value": "residents_in_areas_with_value_pct",
                 "representative": "representative_residents_pct",
                 "both": "near_proportional_and_representative_residents_pct",
                 "near_proportional_only": "near_proportional_only_residents_pct",
                 "representative_only": "representative_only_residents_pct",
                 "neither": "neither_residents_pct",
                 "exactly_one": "exactly_one_residents_pct"}
MEAN, CORRELATION = "mean_spatial_representativeness", "correlation_with_sampling_rate"
ADJUSTED = "adjusted_correlation_with_sampling_rate"
FIG2B_ORDER = ["near_proportional_only", "both", "representative_only", "neither"]      # order of the bars of Fig. 2B
AREA_COLUMNS = ["sampling_rate", "relative_sampling_rate", "sampling_rate_class", "joint_outcome",
                "rank_sampling_rate", "rank_spatial_representativeness", "discrepancy", "decile"]


def read_table(path, as_text=False):
    """The area-level table of a CSV file. Labels are read as text, so county codes keep their leading zeros.

    as_text   read every cell as the text of the file, empty cells as empty text (for the input columns of
              areas.csv). Both readings parse the file in the same way, so they have the same rows and columns.
    """
    return pd.read_csv(path, dtype=str if as_text else TEXT_COLUMNS, na_filter=not as_text, low_memory=False,
                       float_precision="round_trip")


def write_table(table, path):
    """Write a table as CSV with full precision and LF line ends on every system."""
    Path(path).write_bytes(table.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def counted(n, singular, plural=None) -> str:
    """A count with its noun, for messages: "1 area", "3 areas" ("1 county", "2 counties" with the plural given)."""
    return f"{n} {singular}" if n == 1 else f"{n} {plural or singular + 's'}"


def have(n) -> str:
    """The verb that follows a count of n areas or rows: "has" for 1, "have" otherwise."""
    return "has" if n == 1 else "have"


class named:
    """Context manager that puts the dataset and scale in front of the message of a ValueError."""

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if kind is ValueError:
            raise ValueError(f"{self.label}: {error}") from error
        return False


class Areas:
    """The analyzed areas of one dataset at one scale, and the statistics that follow from them.

    rows    rows of the area-level table: county, residents, records and, if the table has them,
            spatial_representativeness and population_density.
    scale   "county", "census_tract" or "block_group". The sampling-rate deciles and the adjusted correlation are
            computed for census tracts.

    A ValueError is raised if the areas cannot be analyzed: residents that are not above 0, negative or missing
    records, no records at all, repeated county labels at the county scale, or a value of spatial representativeness
    in an area without records.
    """

    def __init__(self, rows, scale):
        self.scale = scale
        self.records = n = rows["records"].to_numpy(float)
        self.residents = w = rows["residents"].to_numpy(float)
        total = len(w)
        bad = int((~np.isfinite(w) | (w <= 0)).sum())
        if bad:
            raise ValueError(f"residents must be above 0 in every area (areas without residents are not analyzed): "
                             f"{bad} of {counted(total, 'area')} {have(bad)} no residents, a negative or a missing "
                             f"number")
        bad = int((~np.isfinite(n) | (n < 0)).sum())
        if bad:
            raise ValueError(f"records must be 0 or more in every area: {bad} of {counted(total, 'area')} {have(bad)} "
                             f"a negative or a missing number")
        if n.sum() <= 0:
            raise ValueError("the areas have no records, so the sampling rate relative to the statewide rate is "
                             "not defined")
        # counties as numbers in the sorted order of their labels (the order in which the bootstrap numbers them)
        self.county = np.unique(rows["county"].astype(str).to_numpy(), return_inverse=True)[1]
        self.n_counties = int(self.county.max()) + 1
        if scale == "county" and self.n_counties < total:
            raise ValueError(f"at the county scale every row is one county, but the {total} rows have "
                             f"{counted(self.n_counties, 'different county label')}")
        self.rate = rates.sampling_rate(n, w)
        value = rows[VALUE].to_numpy(float) if VALUE in rows.columns else np.full(total, np.nan)
        self.has_value = ranks.has_value(value)
        self.value = np.where(self.has_value, value, np.nan)           # NaN wherever the measure is not defined
        self.with_values = bool(self.has_value.any())
        bad = int((self.has_value & (n <= 0)).sum())
        if bad:
            raise ValueError(f"{counted(bad, 'area')} {have(bad)} a value of spatial representativeness and no "
                             f"records")
        tracts = scale == "census_tract" and self.with_values
        # Fig. 2A: the deciles are formed once, across the census tracts with a defined value
        self.decile = (ranks.sampling_rate_deciles(self.rate, w, N_DECILES, spatial_representativeness=self.value)
                       if tracts else None)
        # adjusted correlation: census tracts with a defined value and a population density
        self.adjusted = None
        if tracts and DENSITY in rows.columns:
            density = rows[DENSITY].to_numpy(float)
            keep = self.has_value & np.isfinite(density)
            if keep.any():
                self.adjusted = keep
                self.density = density

    def check_counties(self, n_resamples):
        """Stop with a ValueError if intervals are asked for and the areas lie in one county."""
        if n_resamples > 0 and self.n_counties < 2:
            raise ValueError("the areas lie in fewer than two counties; the county-cluster bootstrap needs at least "
                             "two (--resamples 0 writes the estimates without intervals)")

    def statistics(self, multiplicity=None) -> dict:
        """Every statistic that has an interval, by the name of its column.

        multiplicity   number of times each area enters (one value per area): 1 for the estimate, the number of
                       times its county was drawn for a bootstrap resample (bootstrap.county_multiplicities).

        Statewide totals, classes, joint outcomes, means and ranks are recomputed from the areas as they enter. The
        decile means "decile_1" to "decile_10" are the exception: every census tract keeps the decile that it has
        with all multiplicities equal to 1. A statistic that is not defined in a resample is NaN there. In a
        resample in which no drawn area has records, the statewide sampling rate is 0, the residents in under-sampled
        areas are 100 percent, those in near-proportional and in over-sampled areas 0 percent, and the residents in
        areas with a value 0 percent; every other statistic is NaN.
        """
        n, w, v = self.records, self.residents, self.value
        m = np.ones(len(w)) if multiplicity is None else np.asarray(multiplicity, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            shares = rates.resident_shares_by_class(n, w, m)
            over_sampled = rates.classify(n, w, m) == "over_sampled"
            out = {"total_variation_distance": rates.total_variation_distance(n, w, m),
                   "sampling_rate": rates.statewide_sampling_rate(n, w, m),
                   "near_proportional_residents_pct": 100 * shares["near_proportional"],
                   "under_sampled_residents_pct": 100 * (shares["no_records"] + shares["under_sampled"]),
                   "over_sampled_residents_pct": 100 * shares["over_sampled"],
                   "records_in_over_sampled_areas_pct": 100 * float((m * n)[over_sampled].sum() / (m * n).sum())}
            if not self.with_values:
                return out
            joint = jo.joint_outcome_shares(n, w, v, m)
            out.update({column: 100 * joint[key] for key, column in JOINT_COLUMNS.items()})
            out[MEAN] = jo.mean_spatial_representativeness(v, w, m)
            out[CORRELATION] = ranks.weighted_spearman(self.rate, v, w * m)
            if self.decile is not None:
                means = ranks.summarize_deciles(self.rate, v, w * m, N_DECILES, decile=self.decile)[MEAN]
                out.update({f"decile_{j + 1}": float(means[j]) for j in range(N_DECILES)})
            if self.adjusted is not None:
                k = self.adjusted
                out[ADJUSTED] = ranks.adjusted_spearman(self.rate[k], v[k], self.density[k], self.county[k],
                                                        (w * m)[k])
        return out

    def thresholds(self) -> dict:
        """Table S4: percent of residents in areas that are both near-proportional and representative, by threshold."""
        shares = jo.both_share_by_threshold(self.records, self.residents, self.value)
        return {c: 100 * share for c, share in shares.items()}

    def percentiles(self) -> dict:
        """Fig. S3A: resident-weighted percentiles of spatial representativeness over the areas with a value."""
        v, w = self.value[self.has_value], self.residents[self.has_value]
        return {name: ranks.weighted_quantile(v, w, q, midpoint=False) for name, q in PERCENTILES}

    def deciles(self) -> dict:
        """Fig. 2A without the means: median sampling rate and number of census tracts of each decile."""
        summary = ranks.summarize_deciles(self.rate, self.value, self.residents, N_DECILES, decile=self.decile)
        return dict(median_sampling_rate=summary["median_sampling_rate"],
                    n_areas=np.bincount(self.decile[self.decile >= 0], minlength=N_DECILES))

    def area_values(self) -> dict:
        """One value per area: sampling rate, class, joint outcome, the two ranks, the discrepancy and the decile.

        The ranks, the discrepancy and the deciles are those among the areas with a defined value of spatial
        representativeness; they are empty for the other areas. Deciles are numbered from 1 (lowest sampling rates).
        """
        n, w, v, has = self.records, self.residents, self.value, self.has_value
        q, s = np.full(len(w), np.nan), np.full(len(w), np.nan)
        q[has] = ranks.weighted_rank(self.rate[has], w[has])
        s[has] = ranks.weighted_rank(v[has], w[has])
        decile = ranks.sampling_rate_deciles(self.rate, w, N_DECILES, spatial_representativeness=v)
        return dict(sampling_rate=self.rate, relative_sampling_rate=rates.relative_sampling_rate(n, w),
                    sampling_rate_class=rates.classify(n, w), joint_outcome=jo.joint_outcome(n, w, v),
                    rank_sampling_rate=q, rank_spatial_representativeness=s, discrepancy=ranks.discrepancy(q, s),
                    decile=np.where(decile >= 0, decile + 1.0, np.nan))


def first_affected(table, bad):
    """For messages: dataset, state (if the table has it) and scale of the first row marked in `bad`; the number of
    marked rows of that dataset and scale; and " (<n> in the whole table)" if other rows are marked too, else ""."""
    i = int(np.flatnonzero(bad)[0])
    by = [c for c in ("dataset", "state", "scale") if c in table.columns]
    same = np.logical_and.reduce([table[c].to_numpy() == table[c].iloc[i] for c in by])
    count, total = int((bad & same).sum()), int(bad.sum())
    return (", ".join(str(table[c].iloc[i]) for c in by), count,
            f" ({total} in the whole table)" if total > count else "")


def check_table(table, with_areas=False):
    """Checks of the whole table. Returns a copy with a new row index and the count columns as numbers."""
    for c in REQUIRED:
        if c not in table.columns:
            raise ValueError(f"column missing from the area-level table: {c}")
    if len(table) == 0:
        raise ValueError("the area-level table has no rows")
    for c in ["dataset", "state", "scale", "county", "area"]:
        if c in table.columns and table[c].isna().any():
            raise ValueError(f"missing value in column {c}")
    unknown = sorted(set(table["scale"]) - set(SCALES), key=str)
    if unknown:
        raise ValueError(f"unknown scale labels {unknown}; expected {SCALES}")
    t = table.reset_index(drop=True).copy()
    for c in ["residents", "records", VALUE, DENSITY]:
        if c in t.columns:
            try:
                t[c] = pd.to_numeric(t[c]).astype(float)
            except (ValueError, TypeError):
                raise ValueError(f"column {c} must hold numbers") from None
    if VALUE in t.columns:
        v = t[VALUE].to_numpy(float)
        bad = ~np.isnan(v) & ~((v >= 0) & (v <= 1))
        if bad.any():
            label, count, whole = first_affected(t, bad)
            raise ValueError(f"{label}: spatial_representativeness must lie between 0 and 1, or be empty where the "
                             f"measure is not defined: {counted(count, 'area')} {have(count)} another value{whole}")
    if DENSITY in t.columns and np.isinf(t[DENSITY].to_numpy(float)).any():
        label, count, whole = first_affected(t, np.isinf(t[DENSITY].to_numpy(float)))
        raise ValueError(f"{label}: population_density must be a finite number, or empty: {counted(count, 'area')} "
                         f"{have(count)} an infinite value{whole}")
    if with_areas:
        taken = [c for c in AREA_COLUMNS if c in t.columns]
        if taken:
            raise ValueError(f"--areas writes the columns {taken}, which the area-level table already has; "
                             f"rename or remove them")
    return t


def groups_of(table):
    """The datasets of the table in the order in which they first appear: (key, rows by scale).

    A dataset is a value of the column dataset or, if the table has the column state, a pair of dataset and state.
    key holds these labels; rows by scale maps each scale that the dataset has to the row numbers of its areas.
    """
    by = ["dataset", "state"] if "state" in table.columns else ["dataset"]
    codes, keys = pd.factorize(pd.MultiIndex.from_frame(table[by]))        # numbered in the order of the rows
    scale = table["scale"].to_numpy()
    out = []
    for i, key in enumerate(keys):
        rows = np.flatnonzero(codes == i)
        out.append((dict(zip(by, key)), {s: rows[scale[rows] == s] for s in SCALES if (scale[rows] == s).any()}))
    return out


def label_of(key, scale) -> str:
    """Dataset, state (if the table has it) and scale, for messages."""
    return ", ".join(str(v) for v in [*key.values(), scale])


def with_interval(names, estimate, low, high) -> dict:
    """Columns name, name_ci_low and name_ci_high for each statistic."""
    out = {}
    for name in names:
        out[name], out[f"{name}_ci_low"], out[f"{name}_ci_high"] = estimate[name], low[name], high[name]
    return out


def run(table, n_resamples=bs.N_RESAMPLES, seed=SEED, areas=False, log=print):
    """All tables that follow from an area-level table. Returns a dictionary of tables keyed by file name
    (without the extension); a table without rows is left out.

    table         data frame with one row per area of a dataset and scale (columns in README.md).
    n_resamples   number of resamples of the county-cluster bootstrap (1,000 in the paper); 0 gives the estimates
                  with empty intervals.
    seed          integer seed. The resamples of a dataset and scale are drawn from
                  numpy.random.default_rng([seed, i, j]), where i is the position of the dataset in the table
                  (from 0) and j is 0, 1 or 2 for county, census_tract or block_group. All statistics of a dataset
                  and scale use the same resamples.
    areas         also return the table "areas": the rows and columns of the input as they were passed (with a new
                  row index), followed by the values of every area.
    log           function that receives the progress lines, and a line for a dataset and scale in which a
                  statistic with an estimate is not defined in every resample.

    An error of an input check names the dataset and the scale.
    """
    t0 = time.time()
    if int(n_resamples) != n_resamples or n_resamples < 0:
        raise ValueError("the number of resamples must be a whole number of 0 or more")
    if int(seed) != seed or seed < 0:
        raise ValueError("the seed must be a whole number of 0 or more")
    given = table.reset_index(drop=True)
    table = check_table(table, with_areas=areas)
    groups = groups_of(table)
    prepared = {}
    for position, (key, by_scale) in enumerate(groups):            # all checks before any resample is drawn
        for scale in by_scale:
            rows = table.iloc[by_scale[scale]]
            with named(label_of(key, scale)):
                repeated = int(rows["area"].duplicated().sum()) if "area" in rows.columns else 0
                if repeated:
                    raise ValueError(f"{counted(repeated, 'row')} {'repeats' if repeated == 1 else 'repeat'} the area "
                                     f"label of another row")
                prepared[position, scale] = Areas(rows, scale)
                prepared[position, scale].check_counties(n_resamples)

    files = {name: [] for name in [
        "table1_sampling_rate", "table1_spatial_representativeness", "fig2_panel_a", "fig2_panel_b",
        "table_S02_sampling_rate_metrics", "table_S03a_joint_outcomes", "table_S03b_mean_and_correlation",
        "table_S03_note_adjusted_correlation", "table_S04_thresholds", "figS1_panel_b", "figS1_panel_c",
        "figS3_panel_a", "figS3_panel_b"]}
    area_values = {c: np.full(len(table), np.nan, dtype=object if c in AREA_COLUMNS[2:4] else float)
                   for c in AREA_COLUMNS} if areas else None
    for position, (key, by_scale) in enumerate(groups):
        for j, scale in enumerate(SCALES):
            if scale not in by_scale:
                continue
            a = prepared[position, scale]
            est = a.statistics()
            low = high = dict.fromkeys(est, np.nan)
            if n_resamples:
                boot = bs.county_cluster_bootstrap(lambda m: list(a.statistics(m).values()), a.county,
                                                   int(n_resamples), np.random.default_rng([int(seed), position, j]))
                low, high = (dict(zip(est, boot[end])) for end in ("low", "high"))
                fewer = [f"{name} {int(valid)}" for name, valid in zip(est, boot["valid"])
                         if np.isfinite(est[name]) and valid < n_resamples]
                if fewer:
                    log(f"{label_of(key, scale)}: statistics defined in fewer than "
                        f"{counted(int(n_resamples), 'resample')} "
                        f"(number of resamples in which each is defined): {', '.join(fewer)}")
            k = dict(key, scale=scale)
            files["table1_sampling_rate"].append(dict(
                k, n_areas=len(a.records), near_proportional_residents_pct=est["near_proportional_residents_pct"],
                total_variation_distance=est["total_variation_distance"]))
            files["table_S02_sampling_rate_metrics"].append(dict(
                k, **with_interval(RATE_STATISTICS, est, low, high), n_areas=len(a.records),
                n_counties=a.n_counties, records=float(a.records.sum()), residents=float(a.residents.sum())))
            files["figS1_panel_b"].append(dict(k, **with_interval(RATE_STATISTICS[2:3], est, low, high)))
            files["figS1_panel_c"].append(dict(k, **with_interval(RATE_STATISTICS[0:1], est, low, high)))
            if areas:
                for c, values in a.area_values().items():
                    area_values[c][by_scale[scale]] = values
            if a.with_values:
                both = JOINT_COLUMNS["both"]
                files["table1_spatial_representativeness"].append(dict(
                    k, n_areas=int(a.has_value.sum()),
                    residents_in_areas_with_value_pct=est[JOINT_COLUMNS["in_areas_with_value"]],
                    mean_spatial_representativeness=est[MEAN],
                    representative_residents_pct=est[JOINT_COLUMNS["representative"]], **{both: est[both]},
                    correlation_with_sampling_rate=est[CORRELATION], correlation_ci_low=low[CORRELATION],
                    correlation_ci_high=high[CORRELATION]))
                files["table_S03a_joint_outcomes"].append(dict(
                    k, **with_interval(JOINT_COLUMNS.values(), est, low, high)))
                files["table_S03b_mean_and_correlation"].append(dict(
                    k, **with_interval([MEAN, CORRELATION], est, low, high)))
                files["table_S04_thresholds"] += [dict(k, threshold=c, **{both: share})
                                                  for c, share in a.thresholds().items()]
                files["figS3_panel_a"].append(dict(k, **a.percentiles(), mean=est[MEAN]))
            if a.decile is not None:                           # census tracts with values
                deciles = a.deciles()
                for d in range(N_DECILES):
                    name = f"decile_{d + 1}"
                    files["fig2_panel_a"].append(dict(
                        key, decile=d + 1,
                        relative_sampling_rate=deciles["median_sampling_rate"][d] / est["sampling_rate"],
                        mean_spatial_representativeness=est[name], ci_low=low[name], ci_high=high[name],
                        median_sampling_rate=deciles["median_sampling_rate"][d], n_areas=int(deciles["n_areas"][d])))
                files["fig2_panel_b"] += [dict(key, outcome=o, residents_pct=est[JOINT_COLUMNS[o]])
                                          for o in FIG2B_ORDER]
                for o in jo.OUTCOMES:
                    c = JOINT_COLUMNS[o]
                    files["figS3_panel_b"].append(dict(key, outcome=o, residents_pct=est[c],
                                                       residents_pct_ci_low=low[c], residents_pct_ci_high=high[c]))
            if a.adjusted is not None:
                files["table_S03_note_adjusted_correlation"].append(dict(
                    k, **with_interval([ADJUSTED], est, low, high), n_areas=int(a.adjusted.sum())))
            log(f"{label_of(key, scale)}: {counted(len(a.records), 'area')}, "
                f"{counted(a.n_counties, 'county', 'counties')}, {counted(int(a.has_value.sum()), 'area')} "
                f"with a value of spatial representativeness ({time.time() - t0:.0f} s)")
    out = {name: pd.DataFrame(rows) for name, rows in files.items() if rows}
    if areas:
        if VALUE not in table.columns:                         # nothing to report on spatial representativeness
            area_values = {c: area_values[c] for c in AREA_COLUMNS[:3]}
        out["areas"] = given.assign(**{c: pd.array(v, dtype="Int64") if c == "decile" else v
                                       for c, v in area_values.items()})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sampling rate and spatial representativeness: the tables and figure "
                                             "panels that follow from an area-level table.")
    ap.add_argument("--input", required=True, help="area-level table (CSV)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--resamples", type=int, default=bs.N_RESAMPLES,
                    help="resamples of the county-cluster bootstrap (default 1000; 0: no intervals)")
    ap.add_argument("--seed", type=int, default=SEED, help="seed of the resamples (default 1)")
    ap.add_argument("--areas", action="store_true",
                    help="also write areas.csv with the values of every area of the input")
    a = ap.parse_args(argv)
    table = read_table(a.input)
    tables = run(table, n_resamples=a.resamples, seed=a.seed, areas=a.areas)
    if a.areas:
        # areas.csv repeats every column of the input with exactly the text of the input file. Row names (a first
        # field in every data row that has no field of its own in the header) are dropped, as run() drops the row
        # index. The guard stops the script if the file changed between the two readings.
        text = read_table(a.input, as_text=True).reset_index(drop=True)
        if len(text) != len(table) or list(text.columns) != list(table.columns):
            raise ValueError("the input file read as text has other rows or columns than the area-level table")
        tables["areas"] = pd.concat([text, tables["areas"].drop(columns=text.columns)], axis=1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        write_table(t, out / f"{name}.csv")
        print(f"wrote {name}.csv ({counted(len(t), 'row')})")


if __name__ == "__main__":
    main()
