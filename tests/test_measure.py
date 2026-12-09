"""Tests of the functions in ../measure. No dataset is needed: every input is a small case whose answer can be
checked by hand, or random numbers generated in memory to compare two ways of computing the same quantity
(tests of the code only, never data).

    python -B tests/test_measure.py        (from the package folder; also runs under pytest)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure import bootstrap as bs  # noqa: E402
from measure import joint_outcomes as jo  # noqa: E402
from measure import ranks  # noqa: E402
from measure import sampling_rate as rates  # noqa: E402
from measure import spatial_representativeness as m  # noqa: E402


def close(a, b, tol=1e-12):
    return bool(np.allclose(a, b, rtol=0, atol=tol, equal_nan=True))


def without_warnings(fn, *args, **kwargs):
    """Call fn and fail if it raises any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------- spatial representativeness
def test_points_on_a_line():
    # six points at 0, 1, ..., 5 m: the five nearest other points of each point are all the others.
    # Sums of distances: 15, 11, 9, 9, 11, 15; means: 3, 2.2, 1.8, 1.8, 2.2, 3; mean of the means: 7 / 3.
    xy = np.column_stack([np.arange(6.0), np.zeros(6)])
    assert close(m.mean_neighbor_distance(xy), 7 / 3)
    # one nearest neighbor, points at 0, 1, 3, 7 m: nearest distances 1, 1, 2, 4; mean 2.
    xy = np.column_stack([[0.0, 1.0, 3.0, 7.0], np.zeros(4)])
    assert close(m.mean_neighbor_distance(xy, k=1), 2.0)


def test_fewer_than_six_records():
    xy = np.column_stack([np.arange(5.0), np.zeros(5)])
    assert np.isnan(m.mean_neighbor_distance(xy))
    res = m.spatial_representativeness(xy, m.ReferenceCells.squares([0.0], [0.0], 10.0, [1.0]), rng=1)
    assert res.status == "fewer_than_six_points" and not res.defined and np.isnan(res.value) and res.n_points == 5
    # with two neighbors per point, three points are needed
    cells = m.ReferenceCells.squares([0.0], [0.0], 10.0, [1.0])
    assert m.spatial_representativeness(xy[:2], cells, rng=1, k=2).status == "too_few_points"
    assert m.spatial_representativeness(xy[:3], cells, rng=1, k=2).status == "ok"


def test_records_at_one_home_location():
    # six records at the same home location are at distance 0 from one another: r = 0, the value is 0,
    # and the area does not meet the condition r > 0.
    xy = np.tile([[3.0, 4.0]], (6, 1))
    assert m.mean_neighbor_distance(xy) == 0.0
    res = m.spatial_representativeness(xy, m.ReferenceCells.squares([0.0], [0.0], 10.0, [1.0]), rng=1)
    assert res.r == 0.0 and res.value == 0.0 and not res.defined and res.status == "r_is_zero"


def test_records_that_share_home_locations():
    # three records at x = 0 and three at x = 10 m: each record has two others at 0 m and three at 10 m,
    # so its mean distance is 30 / 5 = 6 m.
    xy = np.array([[0.0, 0.0]] * 3 + [[10.0, 0.0]] * 3)
    assert close(m.mean_neighbor_distance(xy), 6.0)


def test_r_equal_to_h_gives_one():
    assert m.representativeness(5.0, 5.0) == 1.0
    assert m.representativeness(123.456, 123.456) == 1.0


def test_symmetry_of_the_ratio():
    assert m.representativeness(2.0, 4.0) == 0.5 and m.representativeness(4.0, 2.0) == 0.5
    for r, h in [(1.0, 3.0), (72.6, 91.5), (0.3, 250.0)]:
        assert m.representativeness(r, h) == m.representativeness(h, r)
        assert 0 < m.representativeness(r, h) <= 1
    # 0.8 or more corresponds to r between 0.8 and 1.25 times h
    assert close(m.representativeness(0.8, 1.0), 0.8) and close(m.representativeness(1.25, 1.0), 0.8)
    assert m.representativeness(0.0, 5.0) == 0.0
    assert np.isnan(m.representativeness(float("nan"), 5.0)) and np.isnan(m.representativeness(5.0, float("nan")))


def test_alternative_versions_select_points():
    xy = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 5.0], [2.0, 5.0], [2.0, 5.0], [9.0, 9.0]])
    on_land = np.array([True, True, True, False, False, False, True])
    assert len(m.select_points(xy)) == 7                                             # every record
    assert len(m.select_points(xy, each_location_once=True)) == 4                    # distinct home locations
    assert len(m.select_points(xy, on_residential_land=on_land)) == 4                # records on residential land
    assert len(m.select_points(xy, on_residential_land=on_land, each_location_once=True)) == 3


def test_reference_residents():
    # two square cells of 10 m with 1 and 3 residents and one cell without residents
    cells = m.ReferenceCells.squares([0.0, 100.0, 200.0], [0.0, 0.0, 0.0], 10.0, [1.0, 3.0, 0.0])
    assert close(cells.probability, [0.25, 0.75, 0.0])
    pts = cells.sample(20000, np.random.default_rng(11))
    assert pts.shape == (20000, 2)
    in_first = (pts[:, 0] >= 0) & (pts[:, 0] < 10)
    in_second = (pts[:, 0] >= 100) & (pts[:, 0] < 110)
    assert (in_first | in_second).all() and ((pts[:, 1] >= 0) & (pts[:, 1] < 10)).all()
    assert abs(in_second.mean() - 0.75) < 0.02                 # cells are selected in proportion to residents
    assert abs(pts[in_first, 0].mean() - 5.0) < 0.3            # points are uniform inside a cell
    assert cells.contains([[5.0, 5.0], [50.0, 5.0], [205.0, 5.0]]).tolist() == [True, False, True]
    # a cell with negative or missing residents is never selected
    assert m.ReferenceCells([0, 10, 20], [0, 0, 0], [10, 20, 30], [10, 10, 10], [-3.0, 5.0, np.nan]).probability.tolist() == [0.0, 1.0, 0.0]


def test_reference_residents_on_part_of_a_cell():
    # only the lower-right triangle (y < x - x_min) of each cell is residential land
    x0 = np.array([0.0, 100.0])
    inside = lambda c, x, y: y < x - x0[c]                                        # noqa: E731
    cells = m.ReferenceCells(x0, [0.0, 0.0], x0 + 10.0, [10.0, 10.0], [1.0, 3.0], inside=inside)
    pts = cells.sample(20000, np.random.default_rng(12))
    second = pts[:, 0] >= 100
    assert (pts[:, 1] < pts[:, 0] - np.where(second, 100.0, 0.0)).all()          # every point is on the triangle
    assert abs(second.mean() - 0.75) < 0.02                                       # the cell shares are unchanged
    assert cells.contains([[8.0, 2.0], [2.0, 8.0]]).tolist() == [True, False]


def test_redrawing_points_off_residential_land():
    # the first draw of every point is refused and the first redraw accepted: one round of redrawing is enough
    calls = []

    def inside(c, x, y):
        calls.append(len(c))
        return np.full(len(c), len(calls) > 1)

    cells = m.ReferenceCells([0.0], [0.0], [10.0], [10.0], [1.0], inside=inside)
    rounds = m.MAX_REJECTION_ROUNDS
    m.MAX_REJECTION_ROUNDS = 1
    try:
        assert cells.sample(5, np.random.default_rng(1)).shape == (5, 2) and calls == [5, 5]
        never = m.ReferenceCells([0.0], [0.0], [10.0], [10.0], [1.0], inside=lambda c, x, y: np.zeros(len(c), bool))
        try:
            never.sample(5, np.random.default_rng(1))
        except RuntimeError:
            pass
        else:
            raise AssertionError("points that cannot be placed must raise an error")
    finally:
        m.MAX_REJECTION_ROUNDS = rounds


def test_residents_on_residential_land():
    # a cell with 40 residents and 100 square meters of which 25 are residential land counts 10 residents
    assert close(m.residents_on_residential_land([40.0, 8.0], [100.0, 100.0], [25.0, 100.0]), [10.0, 8.0])
    # a cell with an area of 0 counts no residents, without a warning
    assert without_warnings(m.residents_on_residential_land, [40.0, 8.0], [100.0, 0.0], [25.0, 0.0]).tolist() == [10.0, 0.0]
    assert m.residents_on_residential_land(40.0, 100.0, 25.0) == 10.0


def test_no_residents_on_residential_land():
    try:
        m.ReferenceCells.squares([0.0], [0.0], 10.0, [0.0])
    except ValueError:
        pass
    else:
        raise AssertionError("cells without residents must be refused")
    xy = np.column_stack([np.arange(6.0), np.zeros(6)])
    res = m.spatial_representativeness(xy, None)
    assert res.status == "no_reference" and not res.defined and close(res.r, 7 / 3)
    # without cells no record can be placed on residential land: the reason is the missing reference
    res = m.spatial_representativeness(xy, None, on_residential_land=True)
    assert res.status == "no_reference" and res.n_points == 0 and not res.defined


def test_spatial_representativeness_of_one_area():
    cells = m.ReferenceCells.squares([0.0, 100.0, 0.0, 100.0], [0.0, 0.0, 100.0, 100.0], 100.0, [4.0, 3.0, 2.0, 1.0])
    like_residents = cells.sample(400, np.random.default_rng(21))
    a = m.spatial_representativeness(like_residents, cells, rng=5)
    b = m.spatial_representativeness(like_residents, cells, rng=5)
    assert a == b                                              # the same seed gives the same result
    assert a.defined and a.status == "ok" and a.n_points == 400
    assert close(a.value, min(a.r / a.h, a.h / a.r)) and a.value > 0.9
    d = m.reference_distances(cells, 400, 100, 5)             # the 100 reference samples behind h (same seed)
    assert close(a.h, d.mean())
    # standard error of h: standard deviation of the samples (divisor n - 1) over the square root of their number
    assert close(a.h_standard_error, np.sqrt(((d - d.mean()) ** 2).sum() / 99) / np.sqrt(100), 1e-13)
    few = m.reference_distances(cells, 40, 4, 9)
    b4 = m.spatial_representativeness(like_residents[:40], cells, n_reference=4, rng=9)
    assert close(b4.h_standard_error, np.sqrt(((few - few.mean()) ** 2).sum() / 3) / 2.0, 1e-13)
    # the same home locations with every record repeated once: r falls, and so does the value
    twice = np.vstack([like_residents, like_residents])
    c = m.spatial_representativeness(twice, cells, rng=5)
    assert c.n_points == 800 and c.r < a.r and c.value < 0.8
    # counted once, the repeated records are the 400 home locations again
    d = m.spatial_representativeness(twice, cells, rng=5, each_location_once=True)
    assert d.n_points == 400 and close(d.r, a.r) and close(d.value, a.value)
    # records off the cells are left out of the version on residential land
    extra = np.vstack([like_residents, np.column_stack([np.linspace(300, 400, 30), np.full(30, 50.0)])])
    e = m.spatial_representativeness(extra, cells, rng=5, on_residential_land=True)
    assert e.n_points == 400 and close(e.r, a.r) and close(e.value, a.value)
    assert m.spatial_representativeness(extra, cells, rng=5).n_points == 430


# ---------------------------------------------------------------- sampling rate
def test_sampling_rate_and_classes():
    residents = np.array([100.0, 100.0, 100.0, 100.0])
    records = np.array([5.0, 3.0, 4.0, 4.0])                   # 16 records, 4 per 100 residents statewide
    assert close(rates.sampling_rate(records, residents), [5.0, 3.0, 4.0, 4.0])
    assert close(rates.statewide_sampling_rate(records, residents), 4.0)
    # the statewide rate is all records over all residents, not the mean of the area rates:
    # 10 records per 400 residents; with the first area counted twice, 11 per 500
    assert close(rates.statewide_sampling_rate([1.0, 9.0], [100.0, 300.0]), 2.5)
    assert close(rates.statewide_sampling_rate([1.0, 9.0], [100.0, 300.0], [2.0, 1.0]), 2.2)
    # areas with the same ratio of records to residents have exactly the same sampling rate (0.7 / 70 = 4.9 / 490)
    tied = rates.sampling_rate([0.7, 4.9, 2.0], [70.0, 490.0, 100.0])
    assert tied[0] == tied[1] == 1.0 and ranks.weighted_rank(tied, [1.0, 1.0, 2.0]).tolist() == [0.25, 0.25, 0.75]
    assert close(rates.relative_sampling_rate(records, residents), [1.25, 0.75, 1.0, 1.0])
    # 1.25 belongs to the near-proportional band (limits included); 0.75 is under-sampled
    assert rates.classify(records, residents).tolist() == ["near_proportional", "under_sampled", "near_proportional",
                                                        "near_proportional"]
    assert rates.classify(records, residents, low=0.75, high=1.0).tolist() == ["over_sampled", "near_proportional",
                                                                            "near_proportional", "near_proportional"]
    assert close(rates.near_proportional_share(records, residents), 0.75)
    shares = rates.resident_shares_by_class([0.0, 10.0, 10.0, 60.0], [100.0, 100.0, 100.0, 100.0])
    # relative sampling rates 0, 0.5, 0.5, 3
    assert shares == dict(no_records=0.25, under_sampled=0.5, near_proportional=0.0, over_sampled=0.25)


def test_total_variation_distance():
    assert rates.total_variation_distance([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == 0.0      # identical shares
    assert rates.total_variation_distance([5.0, 0.0], [0.0, 7.0]) == 1.0                   # disjoint shares
    # shares (0.5, 0.5) against (0.25, 0.75): half of 0.25 + 0.25
    assert close(rates.total_variation_distance([1.0, 1.0], [1.0, 3.0]), 0.25)


# ---------------------------------------------------------------- ranks and the discrepancy
def test_ranks_with_ties():
    # equal weights, values 1, 2, 2, 3: residents below plus half of the tied residents, over all residents
    assert close(ranks.weighted_rank([1.0, 2.0, 2.0, 3.0], [1.0, 1.0, 1.0, 1.0]), [0.125, 0.5, 0.5, 0.875])
    # weights 10, 20, 30, 40 and values 5, 1, 5, 9: value 1 -> 10 / 100; value 5 -> (20 + 20) / 100;
    # value 9 -> (60 + 20) / 100
    assert close(ranks.weighted_rank([5.0, 1.0, 5.0, 9.0], [10.0, 20.0, 30.0, 40.0]), [0.4, 0.1, 0.4, 0.8])
    # a missing value has no rank and does not change the other ranks
    r = ranks.weighted_rank([5.0, np.nan, 1.0], [1.0, 5.0, 1.0])
    assert np.isnan(r[1]) and close(r[[0, 2]], [0.75, 0.25])


def test_discrepancy():
    assert close(ranks.discrepancy(0.9, 0.5), 0.8)             # (0.9 - 0.5) / (1 - 0.5)
    assert ranks.discrepancy(0.3, 0.7) == 0.0                  # the sampling-rate rank is not higher
    assert ranks.discrepancy(0.5, 0.5) == 0.0
    q = np.linspace(0.05, 0.95, 19)
    for s in (0.1, 0.5, 0.9):
        d = ranks.discrepancy(q, s)
        assert (d >= 0).all() and (d <= q + 1e-15).all()        # between 0 and Q
    # a missing rank gives a missing discrepancy; S = 1 gives 0; no warning in either case
    d = without_warnings(ranks.discrepancy, [0.5, np.nan, 0.2, 1.0, 0.4], [0.2, 0.3, np.nan, 1.0, 1.0])
    assert close(d, [0.375, np.nan, np.nan, 0.0, 0.0])


def test_area_with_weight_zero():
    # an area with weight 0 (its county was not drawn in a resample) that has the largest value:
    # the other ranks are those of the two remaining areas, and its own rank is 1
    value, sampling = [0.2, 0.5, 0.9], [3.0, 1.0, 2.0]
    w = np.array([10.0, 20.0, 30.0]) * np.array([1.0, 1.0, 0.0])
    s = ranks.weighted_rank(value, w)
    q = ranks.weighted_rank(sampling, w)
    assert close(s, [1 / 6, 2 / 3, 1.0]) and close(q, [5 / 6, 1 / 3, 2 / 3])
    d = without_warnings(ranks.discrepancy, q, s)
    assert close(d, [0.8, 0.0, 0.0])                            # (5/6 - 1/6) / (1 - 1/6) = 0.8
    assert close(np.average(d, weights=w), 0.8 / 3)             # the weighted mean is defined
    assert close(ranks.weighted_rank([5.0, 1.0], [0.0, 4.0]), [1.0, 0.5]) and close(ranks.weighted_rank([0.5, 1.0], [0.0, 4.0]), [0.0, 0.5])


def test_weighted_spearman():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    w = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    assert close(ranks.weighted_spearman(x, x ** 3, w), 1.0)
    assert close(ranks.weighted_spearman(x, -x, w), -1.0)
    assert np.isnan(ranks.weighted_spearman(x[:2], x[:2], w[:2]))
    # with equal weights it is the ordinary Spearman correlation, ties included (random numbers, a test of the code)
    from scipy.stats import spearmanr
    g = np.random.default_rng(3)
    a, b = np.round(g.random(200), 1), g.random(200)
    assert close(ranks.weighted_spearman(a, b, np.ones(200)), spearmanr(a, b)[0], 1e-10)


def test_adjusted_spearman_against_least_squares():
    # random numbers, a test of the code: the residuals of an explicit weighted least-squares fit give the same value
    g = np.random.default_rng(4)
    n, counties = 300, 9
    x, y, control = g.random(n), g.random(n), g.random(n)
    w = g.integers(100, 5000, n).astype(float)
    county = g.integers(0, counties, n)
    r = np.column_stack([ranks.weighted_rank(v, w) for v in (x, y, control)])
    design = np.column_stack([np.eye(counties)[county], r[:, 2]])
    root = np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(design * root, r[:, :2] * root, rcond=None)[0]
    res = r[:, :2] - design @ coef
    assert close(ranks.adjusted_spearman(x, y, control, county, w), ranks.weighted_pearson(res[:, 0], res[:, 1], w), 1e-10)


def test_adjusted_spearman_needs_more_areas_than_counties():
    # every area is its own county (the county scale): no residual is left, the result is NaN without a warning
    x, y, control, w = [1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0], [1.0, 3.0, 2.0, 4.0], [5.0, 1.0, 2.0, 7.0]
    assert np.isnan(without_warnings(ranks.adjusted_spearman, x, y, control, ["a", "b", "c", "d"], w))
    assert np.isnan(without_warnings(ranks.adjusted_spearman, x, y, control, ["a", "a", "c", "d"], w))     # one area more
    # two areas more than counties: one residual degree of freedom, the correlation is +1 or -1
    assert close(abs(without_warnings(ranks.adjusted_spearman, x, y, control, ["a", "a", "a", "d"], w)), 1.0, 1e-9)
    # a control without variation inside the counties gives NaN, again without a warning
    assert np.isnan(without_warnings(ranks.adjusted_spearman, x, y, [1.0, 1.0, 1.0, 1.0], ["a", "a", "a", "a"], w))


def test_sampling_rate_deciles():
    rate = np.arange(1.0, 21.0)                                # twenty areas with increasing sampling rates
    decile = ranks.sampling_rate_deciles(rate, np.ones(20))
    assert decile.tolist() == [i // 2 for i in range(20)]      # two areas in each decile
    # an area with half of all residents is one decile by itself; areas are never split
    decile = ranks.sampling_rate_deciles([1.0, 2.0, 3.0], [1.0, 1.0, 2.0])
    assert decile.tolist() == [1, 3, 7]                        # ranks 0.125, 0.375, 0.75
    # areas without a positive sampling rate or without residents are left out and do not count
    assert ranks.sampling_rate_deciles([0.0, 1.0, 2.0], [1.0, 1.0, 1.0]).tolist() == [-1, 2, 7]       # ranks 0.25, 0.75
    assert ranks.sampling_rate_deciles([1.0, 2.0, 3.0], [1.0, 0.0, 1.0]).tolist() == [2, -1, 7]
    s = ranks.summarize_deciles(rate, np.linspace(1.0, 0.05, 20), np.ones(20))
    assert close(s["residents"], np.full(10, 2.0)) and close(s["median_sampling_rate"], np.arange(1.5, 20, 2.0))
    assert close(s["mean_spatial_representativeness"], (np.linspace(1.0, 0.05, 20)[0::2] + np.linspace(1.0, 0.05, 20)[1::2]) / 2)


def test_deciles_are_formed_on_areas_with_a_value():
    # five areas, two groups instead of ten (n=2); the last area has most residents and no value.
    # Among the four areas with a value (residents 1, 3, 1, 3) the ranks are 0.0625, 0.3125, 0.5625, 0.8125:
    # two areas in each half. With the last area counted, the ranks of the first four would all be below 0.5.
    rate = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    value = np.array([0.2, 0.8, 0.5, 0.9, np.nan])
    w = np.array([1.0, 3.0, 1.0, 3.0, 10.0])
    assert ranks.has_value([0.2, 1.0, 0.0, np.nan, np.inf]).tolist() == [True, True, False, False, False]
    assert ranks.sampling_rate_deciles(rate, w, 2, spatial_representativeness=value).tolist() == [0, 0, 1, 1, -1]
    assert ranks.sampling_rate_deciles(rate, w, 2).tolist() == [0, 0, 0, 0, 1]             # all five areas
    s = ranks.summarize_deciles(rate, value, w, n=2)
    assert close(s["residents"], [4.0, 4.0])                   # one half of the residents with a value in each group
    # resident-weighted means: (0.2 + 3 x 0.8) / 4 and (0.5 + 3 x 0.9) / 4
    assert close(s["mean_spatial_representativeness"], [0.65, 0.8])
    # resident-weighted medians: the two areas of a group sit at 0.125 and 0.625 of its residents, so the median
    # is 1 + (0.5 - 0.125) / 0.5 = 1.75 in the first group and 3.75 in the second
    assert close(s["median_sampling_rate"], [1.75, 3.75])
    # the same result when only the areas with a value are passed; a value of 0 (r = 0) counts as no value
    for key, v in ranks.summarize_deciles(rate[:4], value[:4], w[:4], n=2).items():
        assert close(v, s[key]), key
    zero = np.array([0.2, 0.8, 0.5, 0.9, 0.0])
    assert ranks.sampling_rate_deciles(rate, w, 2, spatial_representativeness=zero).tolist() == [0, 0, 1, 1, -1]
    # in a bootstrap resample the areas keep their group: with multiplicities 2, 1, 0, 1, 1 the means are
    # (2 x 0.2 + 3 x 0.8) / 5 and 0.9, and the residents 5 and 3
    decile = ranks.sampling_rate_deciles(rate, w, 2, spatial_representativeness=value)
    b = ranks.summarize_deciles(rate, value, w * np.array([2.0, 1.0, 0.0, 1.0, 1.0]), n=2, decile=decile)
    assert close(b["mean_spatial_representativeness"], [0.56, 0.9]) and close(b["residents"], [5.0, 3.0])
    assert close(b["median_sampling_rate"], [1.0 + (0.5 - 0.2) / 0.5, 4.0])     # midpoints 0.2 and 0.7; one area left


def test_weighted_median():
    assert close(ranks.weighted_quantile([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), 2.0)
    # values 1, 2, 3, 4 with weights 1, 1, 1, 3: midpoints of the cumulative weights 1/12, 3/12, 5/12, 9/12;
    # 0.5 lies one quarter of the way from 5/12 to 9/12, so the median is 3.25
    assert close(ranks.weighted_quantile([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 3.0]), 3.25)
    # it is not the median of the values repeated by their weights (1, 2, 3, 4, 4, 4), which is 3.5
    assert close(ranks.weighted_quantile([1.0, 2.0, 3.0, 4.0, 4.0, 4.0], np.ones(6)), 3.5)
    assert close(ranks.weighted_quantile([3.0, 1.0, np.nan, 7.0], [1.0, 1.0, 5.0, 0.0]), 2.0)      # missing value, weight 0
    assert close(ranks.weighted_quantile([1.0, 2.0], [1.0, 1.0], 0.1), 1.0) and np.isnan(ranks.weighted_quantile([], []))


# ---------------------------------------------------------------- representative areas and joint outcomes
def joint_case():
    """Seven areas with 1,600 residents and 160 records (10 per 100 residents statewide).
    Relative sampling rates: 0.8, 1.0, 0.5, 1.0, 1.25, 0.5, 1.35. The fourth area has no value and the last area
    has a value of 0 (r = 0), which counts as no value."""
    records = np.array([8.0, 20.0, 5.0, 40.0, 50.0, 10.0, 27.0])
    residents = np.array([100.0, 200.0, 100.0, 400.0, 400.0, 200.0, 200.0])
    value = np.array([0.9, 0.5, 0.85, np.nan, 0.8, 0.3, 0.0])
    return records, residents, value


def test_joint_outcomes():
    records, residents, value = joint_case()
    assert jo.REPRESENTATIVE == 0.8 and jo.THRESHOLDS == (0.70, 0.75, 0.80, 0.85, 0.90)
    # both limits of the band (0.8 and 1.25) and the value 0.8 count
    assert jo.joint_outcome(records, residents, value).tolist() == [
        "both", "near_proportional_only", "representative_only", "no_value", "both", "neither", "no_value"]
    s = jo.joint_outcome_shares(records, residents, value)
    # areas with a value hold 100 + 200 + 100 + 400 + 200 = 1,000 of the 1,600 residents
    expected = dict(in_areas_with_value=0.625, representative=0.6, both=0.5, near_proportional_only=0.2,
                    representative_only=0.1, neither=0.2, exactly_one=0.3)
    assert list(s) == list(expected) and all(close(s[k], v) for k, v in expected.items())
    assert close(sum(s[k] for k in jo.OUTCOMES), 1.0)
    assert close(jo.representative_share(records, residents, value), 0.6)
    assert close(jo.mean_spatial_representativeness(value, residents), (90 + 100 + 85 + 320 + 60) / 1000)
    # the statewide rate is that of all analyzed areas: without the areas that have no value it would be
    # 93 records per 1,000 residents, and the first area (8 per 100) would be near-proportional at 0.86, the
    # fifth (12.5 per 100) over-sampled at 1.34
    keep = ranks.has_value(value)
    assert jo.joint_outcome(records[keep], residents[keep], value[keep]).tolist() == [
        "both", "near_proportional_only", "representative_only", "representative_only", "neither"]


def test_joint_outcomes_by_threshold():
    records, residents, value = joint_case()
    # c = 0.5: band 0.5 to 2, every area counts as near-proportional; values of 0.5 or more in areas 1, 2, 3, 5
    # c = 0.9: band 0.9 to 1.11 (areas 2 and 4); only area 1 has a value of 0.9 or more
    by_c = jo.both_share_by_threshold(records, residents, value, thresholds=(0.5, 0.8, 0.9))
    assert list(by_c) == [0.5, 0.8, 0.9] and close(list(by_c.values()), [0.8, 0.5, 0.0])
    assert list(jo.both_share_by_threshold(records, residents, value)) == list(jo.THRESHOLDS)
    assert close(jo.joint_outcome_shares(records, residents, value, c=0.5)["representative"], 0.8)
    assert jo.joint_outcome(records, residents, value, c=0.9).tolist() == [
        "representative_only", "near_proportional_only", "neither", "no_value", "neither", "neither", "no_value"]


def test_joint_outcomes_in_a_resample():
    records, residents, value = joint_case()
    mult = np.array([2.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    # 118 records per 1,300 residents: relative rates 0.88, 1.10, 0.55, 1.10, (1.38), 0.55, 1.49;
    # residents with a value 200 + 200 + 100 + 200 = 700
    s = jo.joint_outcome_shares(records, residents, value, mult)
    for key, expected in dict(in_areas_with_value=7 / 13, representative=3 / 7, both=2 / 7, near_proportional_only=2 / 7,
                              representative_only=1 / 7, neither=2 / 7, exactly_one=3 / 7).items():
        assert close(s[key], expected), key
    assert close(jo.mean_spatial_representativeness(value, residents, mult), (180 + 100 + 85 + 60) / 700)
    # multiplicities and repeated rows agree
    idx = bs.repeat_index(mult)
    r = jo.joint_outcome_shares(records[idx], residents[idx], value[idx])
    assert all(close(s[k], r[k]) for k in s)
    assert close(jo.both_share_by_threshold(records, residents, value, mult)[0.8], 2 / 7)
    # a resample that moves the statewide rate: with the fifth area three times there are 260 records per 2,400
    # residents, and the relative rates are 0.74, 0.92, 0.46, 0.92, 1.15, 0.46, 1.25. The first area is no longer
    # near-proportional; residents with a value 100 + 200 + 100 + 1,200 + 200 = 1,800
    mult = np.array([1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0])
    assert jo.joint_outcome(records, residents, value, mult).tolist() == [
        "representative_only", "near_proportional_only", "representative_only", "no_value", "both", "neither", "no_value"]
    s = jo.joint_outcome_shares(records, residents, value, mult)
    for key, expected in dict(in_areas_with_value=0.75, representative=7 / 9, both=2 / 3, near_proportional_only=1 / 9,
                              representative_only=1 / 9, neither=1 / 9, exactly_one=2 / 9).items():
        assert close(s[key], expected), key
    # no area with a value: the shares by outcome are missing
    none = jo.joint_outcome_shares(records, residents, np.full(7, np.nan))
    assert none["in_areas_with_value"] == 0.0 and np.isnan(none["both"]) and np.isnan(none["exactly_one"])


# ---------------------------------------------------------------- bootstrap
def test_county_cluster_bootstrap():
    county = np.array(["b", "a", "b", "c", "a", "c", "c"])
    mults = list(bs.county_multiplicities(county, 50, seed=8))
    assert len(mults) == 50
    for mult in mults:
        per_county = {c: set(mult[county == c]) for c in "abc"}
        assert all(len(v) == 1 for v in per_county.values())            # areas of a county enter together
        assert sum(v.pop() for v in per_county.values()) == 3           # three counties are drawn each time
    again = list(bs.county_multiplicities(county, 50, seed=8))
    assert all((a == b).all() for a, b in zip(mults, again))            # the same seed gives the same resamples
    # counties are drawn with replacement: over 40 resamples of 12 counties some county is drawn at least twice
    # and some county is not drawn (twelve different counties in every resample would be a permutation)
    many = list(bs.county_multiplicities(np.repeat(np.arange(12), 3), 40, seed=2))
    assert max(x.max() for x in many) >= 2 and min(x.min() for x in many) == 0
    assert all(x.sum() == 36 and (x.reshape(12, 3) == x.reshape(12, 3)[:, :1]).all() for x in many)
    assert bs.repeat_index([2.0, 0.0, 1.0]).tolist() == [0, 0, 2]

    records = np.array([4.0, 9.0, 1.0, 7.0, 3.0, 8.0, 2.0])
    residents = np.array([50.0, 80.0, 30.0, 60.0, 40.0, 90.0, 20.0])
    for mult in mults[:10]:                                             # weights and repeated rows agree
        idx = bs.repeat_index(mult)
        if len(np.unique(idx)) < 3:                                     # a rank correlation needs three areas
            continue
        assert close(rates.total_variation_distance(records, residents, mult),
                     rates.total_variation_distance(records[idx], residents[idx]))
        assert close(rates.near_proportional_share(records, residents, mult),
                     rates.near_proportional_share(records[idx], residents[idx]))
        assert close(ranks.weighted_spearman(records, residents, residents * mult),
                     ranks.weighted_spearman(records[idx], residents[idx], residents[idx]), 1e-10)
        # decile means with the membership of the full sample kept (two groups, n=2)
        value = np.array([0.9, 0.4, 0.7, 0.6, 0.8, 0.5, 0.3])
        rate = rates.sampling_rate(records, residents)
        group = ranks.sampling_rate_deciles(rate, residents, 2, spatial_representativeness=value)
        by_weight = ranks.summarize_deciles(rate, value, residents * mult, n=2, decile=group)
        by_rows = ranks.summarize_deciles(rate[idx], value[idx], residents[idx], n=2, decile=group[idx])
        assert close(by_weight["mean_spatial_representativeness"], by_rows["mean_spatial_representativeness"])
        assert close(by_weight["residents"], by_rows["residents"])
    out = bs.county_cluster_bootstrap(lambda mult: rates.total_variation_distance(records, residents, mult), county, 200, seed=8)
    assert close(out["estimate"], rates.total_variation_distance(records, residents))
    assert out["replicates"].shape == (200, 1) and out["low"][0] <= out["high"][0]
    constant = bs.county_cluster_bootstrap(lambda mult: 0.5, county, 20, seed=1)
    assert constant["low"][0] == 0.5 and constant["high"][0] == 0.5 and constant["valid"][0] == 20


def test_percentile_interval():
    reps = np.arange(1.0, 101.0)                               # 1, 2, ..., 100
    low, high, valid = bs.percentile_interval(reps)
    assert close(low, 3.475) and close(high, 97.525) and valid[0] == 100       # linear interpolation
    reps = np.array([1.0, np.nan, 3.0])
    low, high, valid = bs.percentile_interval(reps)
    assert valid[0] == 2 and close(low, 1.05) and close(high, 2.95)


def run_all() -> int:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
