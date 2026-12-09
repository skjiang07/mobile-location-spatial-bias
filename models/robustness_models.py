"""Robustness models of the discrepancy model, and Moran's I of model residuals.

Each robustness model changes one element of the reported census-tract model:
  (1) moran_eigenvectors      Moran eigenvectors of the centered eight-nearest-neighbor matrix added in blocks of 25
                              (at most 300) until the residual Moran's I is not significant at 0.05
  (2) county_indicators       county indicators in place of county means, counties with at least 10 areas
  (3) unweighted              areas weighted equally
  (4) signed_rank_difference  weighted least squares on Q - S (sampling-rate rank minus spatial-representativeness
                              rank)
  (5) two_part_probability    two-part model: probability that the discrepancy is above 0
  (6) two_part_level          two-part model: level of the discrepancy where it is above 0
  (7) block_group             the reported model fitted at the block-group scale
Models (1) to (6) are fitted here; model (7) is the reported model of the block-group table (see run_models.py).

Models (2) and (6) use a subset of the areas. On the subset the B-spline basis of the sampling-rate rank (its knots)
and, in model (6), the county means are computed again; the ranks, the discrepancy and the standardized factors keep
the values they have on all areas.

Random numbers: the permutation test of Moran's I and the start vector of the eigenvector solver. Both use the fixed
seed below. The permutation test draws from the global random generator of numpy, which is seeded for the test and
then set back to the state it had before, so a calling program keeps its own random numbers.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from discrepancy_model import (FACTORS, ConvergenceError, average_marginal_change, design, estimate_table,
                               fit_fractional_logit, fit_wls, model_arrays)

SEED = 20264326
NEIGHBORS = 8
PERMUTATIONS = 999
SIGNIFICANCE = 0.05                # Moran's I: the eigenvector filtering stops at a p value of at least this
MIN_AREAS_PER_COUNTY = 10          # model (2): counties with at least this many areas
EIGENVALUE_TOLERANCE = 1e-6        # an eigenvalue counts as positive above this share of the largest eigenvalue
ROBUSTNESS_MODELS = ['moran_eigenvectors', 'county_indicators', 'unweighted', 'signed_rank_difference',
                     'two_part_probability', 'two_part_level', 'block_group']
FEWER_EIGENVECTORS = ('request fewer eigenvectors (argument n_eigenvectors of run_models.run, option --eigenvectors '
                      'of run_models.py; a multiple of the block size, option --eigenvector-step)')


# --------------------------------------------------------------------------------------------- Moran's I
def nearest_neighbors(coords, k):
    """libpysal weights that link every area to its k nearest areas (binary, not symmetric). libpysal warns when
    the graph of nearest areas has more than one connected component. That is expected for nearest areas (a group
    of areas whose nearest areas all lie within the group), and neither Moran's I nor the eigenvectors need a
    connected graph, so this one warning is silenced; every other warning is shown."""
    from libpysal.weights import KNN
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='The weights matrix is not fully connected', category=UserWarning)
        return KNN.from_array(coords, k=k)


def moran_knn(values, coords, k, seed_value, permutations=PERMUTATIONS):
    """Moran's I with row-standardized weights from the k nearest areas, and its permutation p value: the pseudo
    p value of esda (`p_sim`), (m + 1) / (permutations + 1), where m is the number of permutations with an I at
    least as large as the observed I or the number with a smaller I, whichever is smaller. It is one-sided, in the
    direction of the observed I, and its smallest possible value is 1 / (permutations + 1).

    The permutations come from the global random generator of numpy, seeded with seed_value; the state of the
    generator is restored afterwards."""
    from esda.moran import Moran
    values = np.asarray(values, float)
    ok = np.isfinite(values) & np.isfinite(coords).all(axis=1)
    values, coords = values[ok], coords[ok]
    if len(values) < 10 or np.nanstd(values) == 0:
        return np.nan, np.nan
    w = nearest_neighbors(coords, min(k, len(values) - 1))
    state = np.random.get_state()
    np.random.seed(seed_value)
    try:
        r = Moran(values, w, transformation='r', permutations=permutations)      # 'r': row-standardized weights
    finally:
        np.random.set_state(state)
    return float(r.I), float(r.p_sim)


def residual_moran(resid, d, k=NEIGHBORS):
    """Moran's I of residuals; neighbors from the projected coordinates x, y of the areas."""
    return moran_knn(resid, d[['x', 'y']].to_numpy(float), k, SEED % 2 ** 31)


def pearson_residuals(y, mu):
    """Pearson residuals of the fractional logit, (y - m) / sqrt(m * (1 - m)); not multiplied by the weights."""
    return (y - mu) / np.sqrt(mu * (1 - mu))


def counted(n, word):
    """'1 area', '250 areas'."""
    return f'{n} {word}' if n == 1 else f'{n} {word}s'


def check_eigenvector_request(n_areas, n_eigenvectors, step):
    """Raise ValueError unless the eigenvector filtering can run: whole blocks, and more areas than eigenvectors."""
    if step < 1 or n_eigenvectors < step or n_eigenvectors % step:
        raise ValueError(f'the number of eigenvectors ({n_eigenvectors}) has to be a positive multiple of the block '
                         f'size ({step})')
    if n_areas <= n_eigenvectors:
        asked, areas = counted(n_eigenvectors, 'eigenvector'), counted(n_areas, 'area')
        raise ValueError(f'the eigenvector filtering was asked for {asked}, but the table has only {areas}; there have '
                         f'to be more areas than eigenvectors, and in practice several times more. To run the models '
                         f'on this table, {FEWER_EIGENVECTORS}')


def moran_eigenvectors(d, k=NEIGHBORS, n_eigenvectors=300):
    """Eigenvectors of the doubly centered, symmetric k-nearest-neighbor matrix, largest eigenvalues first.

    The matrix is C (A + A') / 2 C, where A is the binary matrix of the k nearest areas and C = I - 11' / n. This is
    not the row-standardized matrix of Moran's I. Only eigenvectors with a positive eigenvalue are used: if the
    n_eigenvectors leading eigenvectors include one with an eigenvalue of zero or below, a ValueError says how
    many are positive (the eigenvector with eigenvalue zero is the constant vector, which the model cannot hold
    beside its intercept)."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    n = len(d)
    if n <= max(n_eigenvectors, k):
        asked, areas = counted(n_eigenvectors, 'eigenvector'), counted(n, 'area')
        raise ValueError(f'the eigenvector filtering was asked for {asked} of the {k} nearest areas, but the table has '
                         f'only {areas}; to run the models on this table, {FEWER_EIGENVECTORS}')
    w = nearest_neighbors(d[['x', 'y']].to_numpy(float), k)
    A = w.sparse.astype(float)
    A = ((A + A.T) / 2).tocsr()

    def mv(x):
        x = np.asarray(x).ravel()
        x = x - x.mean()
        y = A @ x
        return y - y.mean()
    op = LinearOperator((n, n), matvec=mv, dtype=float)
    vals, vecs = eigsh(op, k=n_eigenvectors, which='LA', tol=1e-6,
                       v0=np.random.default_rng(SEED).standard_normal(n))
    o = np.argsort(vals)[::-1]
    vals, vecs = vals[o], vecs[:, o]
    positive = int((vals > EIGENVALUE_TOLERANCE * vals[0]).sum())
    if positive < n_eigenvectors:
        asked, verb = counted(n_eigenvectors, 'eigenvector'), 'has' if positive == 1 else 'have'
        raise ValueError(f'the eigenvector filtering was asked for {asked}, but only {positive} of the leading '
                         f'eigenvectors of the table with {n} areas {verb} a positive eigenvalue; to run the models on '
                         f'this table, {FEWER_EIGENVECTORS}')
    return pd.DataFrame(vecs, index=d.index, columns=[f'eigenvector_{i}' for i in range(vecs.shape[1])])


def eigenvector_filter(d, zvars, y, w, g, ev, step=25):
    """Add Moran eigenvectors (largest eigenvalue first) in blocks of `step` until the permutation Moran's I of the
    Pearson residuals is no longer significant (p >= 0.05) or all are used. The first block is always added: Moran's
    I is tested after each block, also when it is already not significant for the model without eigenvectors.
    Returns the design matrix, coefficients, covariance matrix, fitted values, number of eigenvectors used, and
    Moran's I with its p value."""
    if ev.shape[1] < step:
        raise ValueError('fewer eigenvectors than one block')
    for m in range(step, ev.shape[1] + 1, step):
        X = design(d, zvars, extra=ev.iloc[:, :m])
        try:
            b, V, mu = fit_fractional_logit(y, X, w, g, name=f'robustness model 1 (moran_eigenvectors) with {m} '
                                                             'eigenvectors')
        except ConvergenceError as error:
            raise ConvergenceError(f'{error}; to run the models on this table, {FEWER_EIGENVECTORS}') from error
        I, pI = residual_moran(pearson_residuals(y, mu), d)
        if pI >= SIGNIFICANCE:
            break
    return X, b, V, mu, m, I, pI


# --------------------------------------------------------------------------------------------- the refits
def robustness_models(d, factors=FACTORS, n_eigenvectors=300, step=25):
    """Robustness models (1) to (6) on an analysis table from discrepancy_model.prepare() that also holds the
    projected coordinates x, y of the areas. Returns the estimates (one row per model and factor) and the result of
    the eigenvector filtering (eigenvectors used, residual Moran's I and its p value).

    Every fit is tested for convergence (ConvergenceError with the name of the robustness model). A ValueError is
    raised if the table is too small for the requested eigenvectors, if fewer than two counties have at least 10
    areas, or if the discrepancy is above 0 in every area, in no area, or in fewer than two counties."""
    zvars = ['z_' + f for f in factors]
    y, w, g = model_arrays(d)
    n, G = len(d), d['county'].nunique()
    check_eigenvector_request(n, n_eigenvectors, step)
    pos = y > 0
    if pos.all() or not pos.any() or d.loc[pos, 'county'].nunique() < 2:
        raise ValueError('robustness models 5 and 6 (two-part model): the discrepancy has to be above 0 in some areas '
                         f'but not in all, and above 0 in at least two counties; it is above 0 in {int(pos.sum())} of '
                         f'{n} areas')
    big = d.groupby('county')['county'].transform('size') >= MIN_AREAS_PER_COUNTY
    if d.loc[big, 'county'].nunique() < 2:
        raise ValueError(f'robustness model 2 (county_indicators) uses the counties with at least '
                         f'{MIN_AREAS_PER_COUNTY} areas and needs two of them; the table has '
                         f'{d.loc[big, "county"].nunique()}')
    out = []

    def add(model, est, n_areas, n_counties):
        out.append(estimate_table(est, n_areas, n_counties).assign(model=model))

    X = design(d, zvars)
    # (1) Moran eigenvectors
    ev = moran_eigenvectors(d, n_eigenvectors=n_eigenvectors)
    Xe, be, Ve, mue, n_used, Ie, pIe = eigenvector_filter(d, zvars, y, w, g, ev, step=step)
    del ev
    add('moran_eigenvectors', average_marginal_change(be, Ve, mue, Xe, w, zvars), n, G)
    filtered = dict(n_eigenvectors=int(n_used), morans_i_with_eigenvectors=Ie, p_with_eigenvectors=pIe)
    del Xe
    # (5), (6) two-part model. On the areas with a discrepancy above 0 the design matrix is built again: the spline
    # basis and the county means are those of the subset, the standardized factors keep their values.
    b1, V1, mu1 = fit_fractional_logit(pos.astype(float), X, w, g, name='robustness model 5 (two_part_probability)')
    add('two_part_probability', average_marginal_change(b1, V1, mu1, X, w, zvars), n, G)
    dp = d[pos].reset_index(drop=True)
    Xp = design(dp, zvars)
    yp, wp, gp = model_arrays(dp)
    b2, V2, mu2 = fit_fractional_logit(yp, Xp, wp, gp, name='robustness model 6 (two_part_level)')
    add('two_part_level', average_marginal_change(b2, V2, mu2, Xp, wp, zvars), len(dp), dp['county'].nunique())
    # (4) weighted least squares on the signed rank difference (the coefficient is the change in Q - S)
    gap = (d['rank_sampling_rate'] - d['rank_spatial_representativeness']).to_numpy(float)
    bg, Vg = fit_wls(gap, X, w, g)
    cols = list(X.columns)
    add('signed_rank_difference',
        [(v, float(bg[cols.index(v)]), float(np.sqrt(Vg[cols.index(v), cols.index(v)]))) for v in zvars], n, G)
    # (3) unweighted
    wu = np.ones_like(w)
    bu, Vu, muu = fit_fractional_logit(y, X, wu, g, name='robustness model 3 (unweighted)')
    add('unweighted', average_marginal_change(bu, Vu, muu, X, wu, zvars), n, G)
    # (2) county indicators in place of county means, counties with at least 10 areas. The spline basis is that of
    # the subset; the standardized factors keep their values.
    df = d[big].reset_index(drop=True)
    Xf = design(df, zvars, county='indicators')
    yf, wf, gf = model_arrays(df)
    bf, Vf, muf = fit_fractional_logit(yf, Xf, wf, gf, name='robustness model 2 (county_indicators)')
    add('county_indicators', average_marginal_change(bf, Vf, muf, Xf, wf, zvars), len(df), df['county'].nunique())

    est = pd.concat(out, ignore_index=True)
    return number_models(est), filtered


def number_models(est):
    """Rows in the order of the robustness models, with the number of the model in Table S7."""
    number = est['model'].map({m: i + 1 for i, m in enumerate(ROBUSTNESS_MODELS)})
    est = est.assign(model_number=number).sort_values('model_number', kind='stable').reset_index(drop=True)
    first = ['model_number', 'model']
    return est[first + [c for c in est.columns if c not in first]]


def sign_label(value):
    """'positive', 'negative', or 'zero' for an estimate of exactly 0."""
    return 'positive' if value > 0 else 'negative' if value < 0 else 'zero'


def sign_table(reported, robustness):
    """Sign and significance (q < 0.05) of every factor in the reported model and in the robustness models, and the
    number of robustness models that give the sign of the reported model with q < 0.05.

    reported: estimates of the reported census-tract model; robustness: estimates with the columns 'model_number'
    and 'model' (the six refits and, as model 7, the reported block-group model)."""
    numbers = sorted(set(robustness['model_number']))
    rows = []
    for r in reported.itertuples():
        row = dict(group=r.group, factor=r.factor, sign_reported=sign_label(r.estimate),
                   significant_reported=bool(r.q < 0.05))
        n_significant = n_sign = 0
        for k in numbers:
            x = robustness[(robustness['model_number'] == k) & (robustness['factor'] == r.factor)].iloc[0]
            same = np.sign(x['estimate']) == np.sign(r.estimate)
            row[f'sign_model_{k}'] = sign_label(x['estimate'])
            row[f'significant_model_{k}'] = bool(x['q'] < 0.05)
            n_sign += int(same)
            n_significant += int(same and x['q'] < 0.05)
        row['models_same_sign_and_significant'] = n_significant
        row['models_same_sign'] = n_sign
        rows.append(row)
    return pd.DataFrame(rows)
