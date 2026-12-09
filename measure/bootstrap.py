"""County-cluster bootstrap percentile intervals (Materials and Methods, "Sampling rate and spatial
representativeness"; SI Appendix, "Correlations, deciles, and intervals").

In each resample, as many counties as the state has are drawn with replacement. Every area of a drawn county
enters as many times as its county was drawn (its multiplicity; 0 if the county was not drawn). Statewide totals,
ranks, classes and every statistic are recomputed from the resample. The interval is the central 95% of the
resampled statistics (1,000 resamples in the paper).

One step is not formed again in a resample: for the decile means of Fig. 2A every census tract keeps the
sampling-rate decile that it has in the full sample, and the mean of each decile is recomputed from the resampled
census tracts (ranks.summarize_deciles). The rank correlation is recomputed with new ranks in every resample.

A statistic is written as a function of the multiplicities. The functions of sampling_rate.py and
joint_outcomes.py take them directly; for the rank-based functions of ranks.py, multiply the residents by the
multiplicities. A weighted median is the exception: it is not the median of the repeated areas (see ranks.py);
repeat_index gives the repeated areas.

Random numbers. With seed=None numpy draws a new random stream, so two calls give different resamples. Pass an
integer seed (or a numpy Generator) to get the same resamples on every run.

Only numpy is needed.
"""
from __future__ import annotations

import numpy as np

N_RESAMPLES = 1000


def county_multiplicities(county, n_resamples: int = N_RESAMPLES, seed=None):
    """Yield, for each resample, the multiplicity of every area (an array of floats, one value per area).

    county        county code of each area (at the county scale, the code of the area itself).
    n_resamples   number of resamples.
    seed          seed for numpy.random.default_rng, or a Generator. None (the default) gives resamples that differ
                  from call to call.

    Counties are numbered in sorted order of their codes; each resample draws G county numbers with replacement,
    where G is the number of counties.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    codes, index = np.unique(np.asarray(county), return_inverse=True)
    g = len(codes)
    for _ in range(n_resamples):
        pick = rng.integers(0, g, g)
        yield np.bincount(pick, minlength=g).astype(float)[index]


def percentile_interval(replicates, level: float = 0.95):
    """Percentile interval of each column of replicates (resamples in rows).

    Returns (low, high, valid): the lower and upper limits (linear interpolation between order statistics) and
    the number of resamples in which the statistic was defined. Resamples in which it is NaN are ignored.
    """
    reps = np.asarray(replicates, float)
    reps = reps.reshape(len(reps), -1)
    a = 100.0 * (1.0 - level) / 2.0
    valid = np.isfinite(reps).sum(axis=0)
    low = np.array([np.nanpercentile(reps[:, j], a) if valid[j] else np.nan for j in range(reps.shape[1])])
    high = np.array([np.nanpercentile(reps[:, j], 100.0 - a) if valid[j] else np.nan for j in range(reps.shape[1])])
    return low, high, valid


def county_cluster_bootstrap(statistic, county, n_resamples: int = N_RESAMPLES, seed=None, level: float = 0.95) -> dict:
    """Estimate and county-cluster bootstrap percentile interval of one or several statistics.

    statistic     function of the multiplicities (array, one value per area) that returns a number or a
                  one-dimensional array of numbers. Example for total variation distance:
                      lambda m: total_variation_distance(records, residents, m)
                  for a rank correlation:
                      lambda m: weighted_spearman(rate, value, residents * m)
                  and for the decile means of Fig. 2A, with decile = sampling_rate_deciles(rate, residents,
                  spatial_representativeness=value) computed once on the full sample:
                      lambda m: summarize_deciles(rate, value, residents * m, decile=decile)[
                          "mean_spatial_representativeness"]
    county        county code of each area.
    n_resamples   number of resamples (1,000 in the paper).
    seed          seed of the resampling (an integer for repeatable intervals; None draws new resamples on each call).
    level         coverage of the interval (0.95 in the paper).

    Returns a dict with "estimate" (the statistic with every multiplicity equal to 1), "low", "high", "valid"
    (number of resamples in which the statistic was defined) and "replicates" (resamples in rows).
    Numbers are returned as arrays of length 1 if the statistic returns a single number.
    """
    county = np.asarray(county)
    estimate = np.atleast_1d(np.asarray(statistic(np.ones(len(county))), float))
    reps = np.empty((n_resamples, len(estimate)))
    for b, mult in enumerate(county_multiplicities(county, n_resamples, seed)):
        reps[b] = np.atleast_1d(np.asarray(statistic(mult), float))
    low, high, valid = percentile_interval(reps, level)
    return dict(estimate=estimate, low=low, high=high, valid=valid, replicates=reps)


def repeat_index(multiplicity) -> np.ndarray:
    """Row numbers of the areas of a resample, each repeated as many times as its multiplicity. Use it for a
    statistic that needs the resampled areas as rows instead of weights."""
    m = np.asarray(multiplicity)
    return np.repeat(np.arange(len(m)), np.rint(m).astype(int))
