"""Sampling rate, relative sampling rate, near-proportional areas and total variation distance
(Materials and Methods, "Sampling rate").

Inputs are arrays with one value per area of one dataset, state and scale (county, census tract or block group):
records n_i and residents w_i. N and W are their sums over all analyzed areas. Areas with zero records are part
of the analysis; areas with zero residents are not.

Every function takes an optional multiplicity (one value per area): the number of times the area enters. It is 1
for the estimate itself and the number of times the county of the area was drawn in a bootstrap resample
(see bootstrap.py); N, W and every class are then recomputed from the weighted sums.

Representative areas and the joint outcomes of sampling rate and spatial representativeness are in
joint_outcomes.py.

Only numpy is needed.
"""
from __future__ import annotations

import numpy as np

NEAR_LOW, NEAR_HIGH = 0.8, 1.25     # near-proportional band of the relative sampling rate (1 / 0.8 = 1.25)
CLASSES = ("no_records", "under_sampled", "near_proportional", "over_sampled")


def _arrays(records, residents, multiplicity):
    n = np.asarray(records, float)
    w = np.asarray(residents, float)
    m = np.ones(len(w)) if multiplicity is None else np.asarray(multiplicity, float)
    return n, w, m


def sampling_rate(records, residents) -> np.ndarray:
    """Sampling rate of each area: records per 100 residents, 100 * n_i / w_i.

    The ratio n_i / w_i is computed first and then multiplied by 100, so two areas with the same ratio of records
    to residents receive exactly the same sampling rate and therefore the same rank (ranks.weighted_rank).
    """
    return 100.0 * (np.asarray(records, float) / np.asarray(residents, float))


def statewide_sampling_rate(records, residents, multiplicity=None) -> float:
    """Statewide sampling rate: records per 100 residents over all analyzed areas, 100 * N / W."""
    n, w, m = _arrays(records, residents, multiplicity)
    return float(100.0 * (m * n).sum() / (m * w).sum())


def relative_sampling_rate(records, residents, multiplicity=None) -> np.ndarray:
    """Relative sampling rate of each area, (n_i / N) / (w_i / W): its sampling rate divided by the statewide
    sampling rate. It is 1 where an area holds the same share of records as of residents."""
    n, w, m = _arrays(records, residents, multiplicity)
    return (n / (m * n).sum()) / (w / (m * w).sum())


def classify(records, residents, multiplicity=None, low: float = NEAR_LOW, high: float = NEAR_HIGH) -> np.ndarray:
    """Class of each area: "no_records" (n_i = 0), "under_sampled" (relative sampling rate below 0.8),
    "near_proportional" (0.8 to 1.25, both limits included) or "over_sampled" (above 1.25).

    The under-sampled areas of SI Appendix, Table S2 are "no_records" and "under_sampled" together.
    low and high set another band; SI Appendix, Table S4 uses bands from c to 1 / c for c from 0.70 to 0.90.
    """
    n, w, m = _arrays(records, residents, multiplicity)
    rr = relative_sampling_rate(n, w, m)
    return np.select([n <= 0, rr < low, rr <= high], CLASSES[:3], CLASSES[3])


def resident_shares_by_class(records, residents, multiplicity=None, low: float = NEAR_LOW,
                             high: float = NEAR_HIGH) -> dict:
    """Share of residents (0 to 1) in the areas of each class; the four shares sum to 1.

    The share of residents in near-proportional areas is the entry "near_proportional".
    """
    n, w, m = _arrays(records, residents, multiplicity)
    cls = classify(n, w, m, low, high)
    mw = m * w
    total = mw.sum()
    return {c: float(mw[cls == c].sum() / total) for c in CLASSES}


def near_proportional_share(records, residents, multiplicity=None) -> float:
    """Share of residents (0 to 1) who live in near-proportional areas."""
    return resident_shares_by_class(records, residents, multiplicity)["near_proportional"]


def total_variation_distance(records, residents, multiplicity=None) -> float:
    """Total variation distance between the shares of records and of residents, 0.5 * sum |n_i / N - w_i / W|.

    0 when the two sets of shares are identical, 1 when no area holds both records and residents.
    """
    n, w, m = _arrays(records, residents, multiplicity)
    return float(0.5 * np.sum(m * np.abs(n / (m * n).sum() - w / (m * w).sum())))
