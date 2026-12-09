"""Representative areas and the joint outcomes of the two measures (Table 1, lower part; Fig. 2B;
SI Appendix, Fig. S3B and Tables S3 and S4).

An area is near-proportional if its sampling rate lies between 0.8 and 1.25 times the statewide sampling rate
(sampling_rate.classify), and representative if its spatial representativeness is 0.8 or more. The joint outcome
of an area with a defined value of spatial representativeness is one of
    "both"                    near-proportional and representative
    "near_proportional_only"  near-proportional and not representative
    "representative_only"     representative and not near-proportional
    "neither"                 neither of the two
and "exactly one" is the second and the third together.

Inputs are arrays with one value per analyzed area of one dataset, state and scale: records, residents and
spatial representativeness (NaN where the measure is not defined). All analyzed areas must be passed, also those
without a value, because the statewide sampling rate is the rate of all analyzed areas. The shares of residents
by outcome are shares of the residents of the areas with a defined value.

Every function takes an optional multiplicity (one value per area), as in sampling_rate.py: the number of times
the area enters a bootstrap resample. The statewide sampling rate, the classes and every share are then
recomputed from the weighted sums.

Only numpy is needed.
"""
from __future__ import annotations

import numpy as np

from .ranks import has_value
from .sampling_rate import _arrays, relative_sampling_rate

REPRESENTATIVE = 0.8                          # an area is representative if its spatial representativeness is 0.8 or more
THRESHOLDS = (0.70, 0.75, 0.80, 0.85, 0.90)   # thresholds c of SI Appendix, Table S4
OUTCOMES = ("both", "near_proportional_only", "representative_only", "neither")
NO_VALUE = "no_value"                         # label of an area without a defined value


def _criteria(records, residents, spatial_representativeness, multiplicity, c):
    """Residents times multiplicity, and three boolean arrays: the area has a defined value; its sampling rate lies
    between c and 1 / c times the statewide rate; its spatial representativeness is c or more."""
    n, w, m = _arrays(records, residents, multiplicity)
    v = np.asarray(spatial_representativeness, float)
    rr = relative_sampling_rate(n, w, m)
    with np.errstate(invalid="ignore"):
        near = (n > 0) & (rr >= c) & (rr <= 1.0 / c)
        defined = has_value(v)
        representative = defined & (v >= c)
    return m * w, defined, near, representative


def joint_outcome(records, residents, spatial_representativeness, multiplicity=None,
                  c: float = REPRESENTATIVE) -> np.ndarray:
    """Joint outcome of each area: "both", "near_proportional_only", "representative_only" or "neither", and
    "no_value" for an area without a defined value of spatial representativeness.

    c   threshold of both criteria. An area counts as near-proportional when its sampling rate lies between c and
        1 / c times the statewide rate (both limits included), and as representative when its spatial
        representativeness is c or more. The paper uses c = 0.8, which gives the band from 0.8 to 1.25;
        SI Appendix, Table S4 varies c from 0.70 to 0.90.
    """
    _, defined, near, representative = _criteria(records, residents, spatial_representativeness, multiplicity, c)
    return np.select([~defined, near & representative, near, representative], [NO_VALUE, *OUTCOMES[:3]], OUTCOMES[3])


def joint_outcome_shares(records, residents, spatial_representativeness, multiplicity=None,
                         c: float = REPRESENTATIVE) -> dict:
    """Shares of residents (0 to 1) by spatial representativeness and by joint outcome.

    Returns a dict with
        "in_areas_with_value"      residents of the areas with a defined value of spatial representativeness, as a
                                   share of the residents of all analyzed areas;
    and, as shares of the residents of the areas with a defined value,
        "representative"           areas with a spatial representativeness of c or more;
        "both"                     near-proportional and representative;
        "near_proportional_only"   near-proportional and not representative;
        "representative_only"      representative and not near-proportional;
        "neither"                  neither;
        "exactly_one"              near_proportional_only plus representative_only.
    The four outcomes sum to 1. The shares by outcome are NaN if no area has a defined value.
    """
    mw, defined, near, representative = _criteria(records, residents, spatial_representativeness, multiplicity, c)
    with_value = mw[defined].sum()

    def share(mask):
        return float(mw[mask].sum() / with_value) if with_value > 0 else float("nan")

    out = dict(in_areas_with_value=float(with_value / mw.sum()), representative=share(representative),
               both=share(near & representative), near_proportional_only=share(defined & near & ~representative),
               representative_only=share(representative & ~near), neither=share(defined & ~near & ~representative))
    out["exactly_one"] = share(defined & (near ^ representative))
    return out


def representative_share(records, residents, spatial_representativeness, multiplicity=None) -> float:
    """Share (0 to 1) of the residents of the areas with a defined value who live in representative areas
    (spatial representativeness of 0.8 or more)."""
    return joint_outcome_shares(records, residents, spatial_representativeness, multiplicity)["representative"]


def both_share_by_threshold(records, residents, spatial_representativeness, multiplicity=None,
                            thresholds=THRESHOLDS) -> dict:
    """Share of residents (0 to 1) in areas that are both near-proportional and representative, for each threshold
    c (SI Appendix, Table S4): the sampling rate lies between c and 1 / c times the statewide rate and spatial
    representativeness is c or more. Shares of the residents of the areas with a defined value.

    Returns a dict from each threshold to its share.
    """
    return {float(c): joint_outcome_shares(records, residents, spatial_representativeness, multiplicity, c)["both"]
            for c in thresholds}


def mean_spatial_representativeness(spatial_representativeness, residents, multiplicity=None) -> float:
    """Resident-weighted mean of spatial representativeness over the areas with a defined value."""
    v = np.asarray(spatial_representativeness, float)
    w = np.asarray(residents, float)
    mw = w if multiplicity is None else w * np.asarray(multiplicity, float)
    defined = has_value(v)
    total = mw[defined].sum()
    return float(np.sum(mw[defined] * v[defined]) / total) if total > 0 else float("nan")
