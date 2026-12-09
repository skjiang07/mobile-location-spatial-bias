"""Spatial representativeness of the records of one area (Materials and Methods, "Spatial representativeness").

Steps
    1. r: for each record, the mean distance to its five nearest other records in the same area; r is the mean of
       these values over all records. Records at the same home location are at distance 0 from one another.
    2. Reference residents: a population grid cell on residential land is selected with probability proportional
       to its residents, and a point is placed uniformly at random inside the cell (inside its part on residential
       land).
    3. h: the statistic of step 1 for a reference sample with as many points as the area has records, averaged
       over reference samples (100 per area in the paper).
    4. Spatial representativeness = min(r / h, h / r).

All coordinates are projected coordinates in meters (the paper uses EPSG:32617 for Florida and EPSG:3310 for
California). The functions work on one area at a time: pass only the records of that area.

Random numbers. The reference samples are random. The argument rng takes an integer seed or a numpy Generator;
with a seed, a call returns the same numbers on every run. With rng=None (the default) numpy draws a new random
stream, so two calls give slightly different values of h.

Only numpy and scipy are needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

N_NEIGHBORS = 5                 # nearest other records per record; six records are needed for five neighbors
N_REFERENCE_SAMPLES = 100       # reference samples per area
MAX_REJECTION_ROUNDS = 20000    # rounds of redrawing points that fall outside the residential part of their cell


def mean_neighbor_distance(xy, k: int = N_NEIGHBORS) -> float:
    """Mean over points of the mean distance from a point to its k nearest other points (steps 1 and 3).

    xy   array of shape (n, 2), projected coordinates in meters. Every record is one row; records at the same home
         location are repeated rows and are at distance 0 from one another.
    k    number of nearest other points (5 in the paper).

    Returns the distance in meters, or NaN if there are fewer than k + 1 points.
    """
    xy = np.asarray(xy, float)
    if len(xy) < k + 1:
        return float("nan")
    dist = cKDTree(xy).query(xy, k=k + 1, workers=1)[0]
    return float(dist[:, 1:].mean())      # column 0 is the point itself (distance 0)


class ReferenceCells:
    """Population grid cells on the residential land of one area, from which reference residents are drawn (step 2).

    x_min, y_min, x_max, y_max
        Arrays with the bounding box of each cell (of its part on residential land), in meters.
    residents
        Residents of each cell that live on residential land. If cell j has P_j residents and area A_j, and a_j is
        the area of its part on the residential land of the area, this is P_j * a_j / A_j (see
        residents_on_residential_land). Residents outside residential land are not moved onto residential land.
        Cells with zero residents are kept but are never selected.
    inside
        Optional function inside(cell_index, x, y) -> boolean array. It tells, for points drawn in the bounding
        boxes of the cells cell_index, whether each point lies inside the part of its cell on residential land.
        Leave it out when every cell is a full rectangle on residential land (as in the simulated census tract).

    Raises ValueError if no cell has residents.
    """

    def __init__(self, x_min, y_min, x_max, y_max, residents, inside=None):
        self.x_min = np.asarray(x_min, float).ravel()
        self.y_min = np.asarray(y_min, float).ravel()
        self.x_max = np.asarray(x_max, float).ravel()
        self.y_max = np.asarray(y_max, float).ravel()
        w = np.asarray(residents, float).ravel()
        if not (len(self.x_min) == len(self.y_min) == len(self.x_max) == len(self.y_max) == len(w)):
            raise ValueError("cell arrays differ in length")
        positive_size = (self.x_max > self.x_min) & (self.y_max > self.y_min)
        w = np.where(np.isfinite(w) & (w > 0) & positive_size, w, 0.0)
        if not w.sum() > 0:
            raise ValueError("no residents on residential land")
        self.probability = w / w.sum()     # selection probability of each cell
        self.inside = inside

    @classmethod
    def squares(cls, x_min, y_min, size: float, residents):
        """Square cells of one size (meters) given by their lower-left corners, all of them on residential land."""
        x_min = np.asarray(x_min, float).ravel()
        y_min = np.asarray(y_min, float).ravel()
        return cls(x_min, y_min, x_min + size, y_min + size, residents)

    def __len__(self) -> int:
        return len(self.probability)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n reference residents as an (n, 2) array of coordinates in meters (step 2).

        A cell is selected with probability proportional to its residents; a point is then placed uniformly at
        random inside the cell. If the cell is only partly residential (inside is given), the point is redrawn
        in the same cell until it lies on residential land, so the selection probability of the cell is unchanged.
        """
        c = rng.choice(len(self.probability), size=n, p=self.probability)
        x = self.x_min[c] + rng.random(n) * (self.x_max[c] - self.x_min[c])
        y = self.y_min[c] + rng.random(n) * (self.y_max[c] - self.y_min[c])
        if self.inside is not None:
            left = np.flatnonzero(~np.asarray(self.inside(c, x, y), bool))
            for _ in range(MAX_REJECTION_ROUNDS):
                if not len(left):
                    break
                cc = c[left]
                x[left] = self.x_min[cc] + rng.random(len(left)) * (self.x_max[cc] - self.x_min[cc])
                y[left] = self.y_min[cc] + rng.random(len(left)) * (self.y_max[cc] - self.y_min[cc])
                left = left[~np.asarray(self.inside(cc, x[left], y[left]), bool)]
            if len(left):                  # points that are still off residential land after the last round
                raise RuntimeError(f"no place on residential land found for {len(left)} reference points")
        return np.column_stack([x, y])

    def contains(self, xy) -> np.ndarray:
        """True for each point of xy (meters) that lies in one of the cells, that is, on the land on which the
        reference residents are drawn. Cells with zero residents count. Use it to restrict sampled homes to
        residential land."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = np.zeros(len(xy), bool)
        for j in range(len(self.probability)):
            box = ((xy[:, 0] >= self.x_min[j]) & (xy[:, 0] < self.x_max[j])
                   & (xy[:, 1] >= self.y_min[j]) & (xy[:, 1] < self.y_max[j]) & ~out)
            if box.any():
                idx = np.flatnonzero(box)
                if self.inside is None:
                    out[idx] = True
                else:
                    out[idx] = np.asarray(self.inside(np.full(len(idx), j), xy[idx, 0], xy[idx, 1]), bool)
        return out


def residents_on_residential_land(cell_residents, cell_area, area_on_residential_land) -> np.ndarray:
    """Residents of each population grid cell that are counted on the residential land of an area: P_j * a_j / A_j.

    cell_residents             P_j, population count of the cell.
    cell_area                  A_j, area of the whole cell (square meters).
    area_on_residential_land   a_j, area of the part of the cell on the residential land of the area (square meters).

    Dividing the result by its sum gives the selection probabilities of the SI Appendix ("Population grid").
    A cell with an area of 0 counts no residents.
    """
    p = np.asarray(cell_residents, float)
    part = np.asarray(area_on_residential_land, float)
    whole = np.asarray(cell_area, float)
    p, part, whole = np.broadcast_arrays(p, part, whole)
    return np.divide(p * part, whole, out=np.zeros(p.shape), where=whole > 0)[()]


def reference_distances(cells: ReferenceCells, n_points: int, n_samples: int = N_REFERENCE_SAMPLES,
                        rng=None, k: int = N_NEIGHBORS) -> np.ndarray:
    """Mean neighbor distance (meters) of each of n_samples reference samples with n_points points (step 3).

    The mean of the returned array is h. rng is a numpy Generator or a seed for numpy.random.default_rng; with
    None the samples differ from call to call.
    """
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    return np.array([mean_neighbor_distance(cells.sample(n_points, rng), k) for _ in range(n_samples)])


def representativeness(r: float, h: float) -> float:
    """Spatial representativeness min(r / h, h / r) from the two distances in meters (step 4).

    It is 1 when r equals h and falls toward 0 as records are closer together (r < h) or farther apart (r > h)
    than reference residents. If r is 0 (all records share home locations with at least five others) the value
    is 0; such areas are not analyzed in the paper, which requires r > 0. NaN if r or h is missing.
    """
    if not (np.isfinite(r) and np.isfinite(h) and h > 0):
        return float("nan")
    if r <= 0:
        return 0.0
    return float(min(r / h, h / r))


def select_points(xy, on_residential_land=None, each_location_once: bool = False) -> np.ndarray:
    """The points that enter r for the reported measure and for its alternative versions (SI Appendix,
    "Alternative versions of spatial representativeness").

    xy                    (n, 2) coordinates of all records of the area, meters.
    on_residential_land   None: all records, wherever they lie (the reported measure). A boolean array of length n:
                          only the records marked True, the sampled homes on the land on which reference residents
                          are drawn.
    each_location_once    False: every record is a point. True: every distinct home location (records with exactly
                          the same coordinates) is one point, however many records it has. The restriction to
                          residential land is applied first.
    """
    xy = np.asarray(xy, float).reshape(-1, 2)
    if on_residential_land is not None:
        xy = xy[np.asarray(on_residential_land, bool)]
    if each_location_once and len(xy):
        xy = np.unique(xy, axis=0)
    return xy


@dataclass(frozen=True)
class Result:
    """Spatial representativeness of one area.

    n_points            points that entered r: records, or distinct home locations if each is counted once.
    r                   mean distance to the five nearest other points, meters (NaN with fewer than six points).
    h                   the same distance for reference residents, mean over the reference samples, meters.
    h_standard_error    standard deviation of the reference samples divided by the square root of their number.
    value               min(r / h, h / r).
    defined             True if the area meets the conditions of the paper: at least six points, residential land
                        with gridded population, and r > 0.
    status              "ok"; "fewer_than_six_points" (with a number of neighbors k other than 5:
                        "too_few_points", fewer than k + 1); "no_reference" (no residential land with gridded
                        population); or "r_is_zero".
    """
    n_points: int
    r: float
    h: float
    h_standard_error: float
    value: float
    defined: bool
    status: str


def spatial_representativeness(xy, cells, n_reference: int = N_REFERENCE_SAMPLES, rng=None,
                               on_residential_land=None, each_location_once: bool = False,
                               k: int = N_NEIGHBORS) -> Result:
    """Spatial representativeness of the records of one area (steps 1 to 4).

    xy                    (n, 2) projected coordinates in meters of the home locations of all records of the area,
                          one row per record.
    cells                 ReferenceCells of the area (population grid cells on its residential land), or None if
                          the area has no residential land with gridded population.
    n_reference           number of reference samples (100 in the paper; 50 for the versions that count each home
                          location once at the block-group scale).
    rng                   numpy Generator or seed. Use one independent generator per area. With None the reference
                          samples, and therefore h and the value, differ from call to call.
    on_residential_land   None for the reported measure. For the versions on residential land: a boolean array
                          (one value per record), or True to use cells.contains(xy).
    each_location_once    True for the versions that count each distinct home location once.
    k                     number of nearest other points (5 in the paper).

    Every reference sample has as many points as enter r (after the two options are applied).
    """
    xy = np.asarray(xy, float).reshape(-1, 2)
    nan = float("nan")
    if on_residential_land is True:
        if cells is None:                  # without cells no record can be placed on residential land
            return Result(0, nan, nan, nan, nan, False, "no_reference")
        on_residential_land = cells.contains(xy)
    pts = select_points(xy, on_residential_land, each_location_once)
    n = len(pts)
    if n < k + 1:
        return Result(n, nan, nan, nan, nan, False, "fewer_than_six_points" if k == N_NEIGHBORS else "too_few_points")
    r = mean_neighbor_distance(pts, k)
    if cells is None:
        return Result(n, r, nan, nan, nan, False, "no_reference")
    d = reference_distances(cells, n, n_reference, rng, k)
    h = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else nan
    value = representativeness(r, h)
    if r <= 0:
        return Result(n, r, h, se, value, False, "r_is_zero")
    return Result(n, r, h, se, value, True, "ok")
