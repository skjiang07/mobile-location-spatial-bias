"""Resident-weighted ranks, the discrepancy, rank correlations and sampling-rate deciles
(Materials and Methods, "Sampling rate and spatial representativeness" and "Discrepancy and regression models";
SI Appendix, "Correlations, deciles, and intervals").

Inputs are arrays with one value per area of one dataset and scale; residents are the weights. Ranks are computed
within one dataset and scale, on the areas that enter the analysis.

Bootstrap resamples. In a resample every area enters as many times as its county was drawn (its multiplicity, see
bootstrap.py). For ranks, weighted means, shares and correlations, multiplying the residents of each area by its
multiplicity gives the same result as repeating the area. This does not hold for the weighted median
(weighted_quantile), which interpolates between areas: to repeat the areas instead, select them with
bootstrap.repeat_index.

Weighted median. Areas are sorted by value, and each area is placed at the midpoint of its share of the cumulative
weight, (weight of the areas before it + half of its own weight) / total weight. The median is the value at 0.5,
with linear interpolation between the two areas whose midpoints enclose 0.5.

Only numpy is needed.
"""
from __future__ import annotations

import numpy as np


def weighted_rank(values, residents) -> np.ndarray:
    """Resident-weighted percentile rank of each area, between 0 and 1.

    The rank of an area is the residents of the areas with lower values plus half the residents of the areas
    with the same value (the area itself included), divided by all residents. Areas with exactly equal values
    therefore receive the same rank.

    values      one value per area (for example the sampling rate or spatial representativeness).
    residents   residents of each area (weights, not negative).

    Areas with a missing value, or with missing or negative residents, receive NaN and do not count toward the
    other ranks.

    An area with weight 0 (an area of a county that was not drawn in a bootstrap resample) adds nothing to the
    ranks of the other areas. It still receives a rank: the share of residents in areas with lower values plus
    half the share in areas with the same value. Such a rank can be exactly 0 (no area with residents has a lower
    or equal value) or exactly 1 (every area with residents has a lower value); areas with residents always have
    ranks strictly between 0 and 1. Statistics weighted by residents ignore areas with weight 0.
    """
    x = np.asarray(values, float)
    w = np.asarray(residents, float)
    ok = np.isfinite(x) & np.isfinite(w) & (w >= 0)
    out = np.full(len(x), np.nan)
    if ok.any():
        codes = np.unique(x[ok], return_inverse=True)[1]       # equal values share a code
        mass = np.bincount(codes, weights=w[ok])
        out[ok] = ((mass.cumsum() - 0.5 * mass) / mass.sum())[codes]
    return out


def discrepancy(rank_sampling_rate, rank_spatial_representativeness) -> np.ndarray:
    """Discrepancy D = max(0, Q - S) / (1 - S) of each area.

    Q   resident-weighted rank of the sampling rate (weighted_rank).
    S   resident-weighted rank of spatial representativeness, on the same areas.

    D is 0 wherever the sampling-rate rank does not exceed the spatial-representativeness rank (Q <= S), and it
    cannot exceed Q. For an area with residents S is below 1, so the ratio is defined. An area with weight 0 can
    have S = 1 (see weighted_rank); then Q <= S and D is 0. D is NaN where Q or S is missing.
    """
    q = np.asarray(rank_sampling_rate, float)
    s = np.asarray(rank_spatial_representativeness, float)
    gap = q - s
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(gap > 0, gap / (1.0 - s), 0.0)             # the ratio is used only where Q > S, so S < 1
    return np.where(np.isnan(gap), np.nan, d)[()]


def weighted_pearson(x, y, weights) -> float:
    """Weighted Pearson correlation of x and y."""
    x, y, w = (np.asarray(a, float) for a in (x, y, weights))
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return float(cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def weighted_spearman(x, y, residents) -> float:
    """Resident-weighted Spearman correlation: the weighted Pearson correlation of the resident-weighted ranks.

    Areas with a missing value or without positive weight are left out, and the ranks are computed on the
    remaining areas. NaN with fewer than three areas.
    """
    x, y, w = (np.asarray(a, float) for a in (x, y, residents))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if ok.sum() < 3:
        return float("nan")
    return weighted_pearson(weighted_rank(x[ok], w[ok]), weighted_rank(y[ok], w[ok]), w[ok])


def adjusted_spearman(x, y, control, county, residents) -> float:
    """Rank correlation of x and y after adjustment for a control variable and for counties.

    The resident-weighted ranks of x and y are regressed, with resident weights, on the rank of the control
    (population density in the paper) and on county indicators; the result is the resident-weighted correlation
    of the two sets of residuals.

    x, y, control   one value per area, all defined.
    county          county code of each area.
    residents       weights (not negative; 0 for areas that are not in a bootstrap resample).

    The residuals need more areas than counties: with A areas and G counties that have residents, A - G - 1 must
    be at least 1. Otherwise (for example at the county scale, where every area is its own county), or if the
    residuals of x or of y have no variation, the result is NaN. The paper reports this correlation for census
    tracts.
    """
    w = np.asarray(residents, float)
    r = np.column_stack([weighted_rank(v, w) for v in (x, y, control)])
    cc = np.unique(np.asarray(county), return_inverse=True)[1]
    g = cc.max() + 1
    county_mass = np.bincount(cc, weights=w, minlength=g)
    if int((w > 0).sum()) - int((county_mass > 0).sum()) - 1 < 1:
        return float("nan")                                 # no residual degree of freedom
    means = np.column_stack([np.divide(np.bincount(cc, weights=w * r[:, j], minlength=g), county_mass,
                                       out=np.zeros(g), where=county_mass > 0) for j in range(3)])
    within = r - means[cc]                                  # ranks minus their county means
    s = within.T @ (within * w[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = s[0, 1] - s[0, 2] * s[1, 2] / s[2, 2]          # the control is partialled out of both ranks
        xx = s[0, 0] - s[0, 2] ** 2 / s[2, 2]
        yy = s[1, 1] - s[1, 2] ** 2 / s[2, 2]
        rho = xy / np.sqrt(xx * yy)
    return float(rho) if np.isfinite(rho) else float("nan")


def has_value(spatial_representativeness) -> np.ndarray:
    """True for each area with a defined value of spatial representativeness: a finite value above 0.

    The measure is defined for an area with at least six records, residential land with gridded population and
    r > 0 (Result.defined in spatial_representativeness.py). Pass NaN for the other areas. A value of 0, which
    the measure gives when r = 0, also counts as not defined.
    """
    v = np.asarray(spatial_representativeness, float)
    return np.isfinite(v) & (v > 0)


def sampling_rate_deciles(sampling_rate, residents, n: int = 10, spatial_representativeness=None) -> np.ndarray:
    """Sampling-rate decile of each area: 0 (lowest sampling rates) to n - 1, and -1 for areas that are left out.

    The deciles are formed across the areas with positive residents and a positive sampling rate; if
    spatial_representativeness is given, across those of these areas that also have a defined value (has_value).
    This is the rule of the paper: each decile contains one tenth of the residents of the census tracts with a
    defined value. All other areas receive -1 and do not count toward the deciles.

    Each area is assigned as a whole by the resident-weighted rank of the base-10 logarithm of its sampling rate
    among the areas that enter (weighted_rank): decile = floor(n * rank), at most n - 1. Each decile therefore
    holds about one tenth of the residents, not exactly one tenth, because areas are not split.
    """
    rate = np.asarray(sampling_rate, float)
    w = np.asarray(residents, float)
    enter = np.isfinite(rate) & (rate > 0) & np.isfinite(w) & (w > 0)
    if spatial_representativeness is not None:
        enter &= has_value(spatial_representativeness)
    out = np.full(len(rate), -1)
    if enter.any():
        rank = weighted_rank(np.log10(rate[enter]), w[enter])
        out[enter] = np.minimum((rank * n).astype(int), n - 1)
    return out


def weighted_quantile(values, weights, q: float = 0.5, midpoint: bool = True) -> float:
    """Weighted quantile (the weighted median for q = 0.5).

    The values are sorted, each value is placed at the midpoint of its share of the cumulative weight,
    (weight before it + half of its own weight) / total weight, and the quantile is read at q with linear
    interpolation between neighboring values. Below the first midpoint the result is the smallest value, above
    the last midpoint the largest. Values that are missing or have no positive weight are left out.

    With weights equal to residents * multiplicity the result is not the quantile of the repeated areas (see the
    module docstring). Used for the median sampling rate of each decile.

    midpoint=False places each value at the upper end of its share of the cumulative weight instead,
    (weight before it + its own weight) / total weight; the largest value is then at 1. This is the rule of the
    resident-weighted percentiles of spatial representativeness in SI Appendix, Fig. S3A. The two rules read the
    quantile between the same or neighboring values, so their results come closer as the number of areas grows.
    """
    x, w = np.asarray(values, float), np.asarray(weights, float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float("nan")
    o = np.argsort(x[ok], kind="mergesort")
    xs, ws = x[ok][o], w[ok][o]
    position = np.cumsum(ws) - 0.5 * ws if midpoint else np.cumsum(ws)
    return float(np.interp(q, position / ws.sum(), xs))


def summarize_deciles(sampling_rate, spatial_representativeness, residents, n: int = 10, decile=None) -> dict:
    """Resident-weighted mean spatial representativeness and resident-weighted median sampling rate in each
    sampling-rate decile (Fig. 2A).

    decile   membership of each area (0 to n - 1, or -1 for areas that are left out). If it is left out, it is
             computed here with sampling_rate_deciles on the areas with a defined value of spatial
             representativeness; the other areas receive -1 and enter neither the deciles nor the summaries.
             A membership that is passed must have been formed on the areas with a defined value.

    The intervals of the paper (bands of Fig. 2A). In every bootstrap resample each census tract keeps the decile
    that it has in the full sample; the deciles are not formed again. The decile means are recomputed from the
    resampled census tracts. To reproduce them, compute the membership once with sampling_rate_deciles and pass
    it here together with residents * multiplicity. The rank correlation between sampling rate and spatial
    representativeness, in contrast, is recomputed with new ranks in every resample (weighted_spearman with
    residents * multiplicity).

    The median sampling rate of a decile is the weighted median defined in the module docstring. The paper plots
    the full-sample median and reports no interval for it. With residents * multiplicity as weights it is not the
    median over repeated census tracts (use bootstrap.repeat_index to repeat them).

    Returns a dict of three arrays of length n: "residents" (residents of the areas of each decile),
    "median_sampling_rate" and "mean_spatial_representativeness". A decile without areas has NaN.
    """
    rate = np.asarray(sampling_rate, float)
    v = np.asarray(spatial_representativeness, float)
    w = np.asarray(residents, float)
    t = sampling_rate_deciles(rate, w, n, spatial_representativeness=v) if decile is None else np.asarray(decile, int)
    ok = (t >= 0) & np.isfinite(v)
    num = np.bincount(t[ok], weights=(w * v)[ok], minlength=n)
    den = np.bincount(t[ok], weights=w[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = num / den
    median = np.array([weighted_quantile(rate[t == j], w[t == j], 0.5) for j in range(n)])
    return dict(residents=np.bincount(t[t >= 0], weights=w[t >= 0], minlength=n), median_sampling_rate=median,
                mean_spatial_representativeness=mean)
