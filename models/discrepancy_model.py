"""Regression model of the discrepancy between sampling rate and spatial representativeness.

One model is fitted to the areas (census tracts or block groups) of one dataset at one geographic scale.

Outcome
    discrepancy D = max(0, Q - S) / (1 - S), where Q and S are the resident-weighted percentile ranks of the
    sampling rate and of spatial representativeness.

Model
    Fractional logit (Bernoulli quasi-likelihood with a logit link), areas weighted by residents.
    Right-hand side: intercept, the ten factors standardized with resident weights, a cubic B-spline of Q with
    4 degrees of freedom, the log record count, and the resident-weighted county mean of every standardized factor.

Reported
    The average change in the discrepancy per one-standard-deviation increase of a factor (the resident-weighted
    mean of beta * m * (1 - m), m being the fitted discrepancy), its delta-method standard error from the covariance
    matrix clustered by county (scaled by G / (G - 1) for G counties), the interval estimate +/- 1.96 standard
    errors, the two-sided normal p value, and the Benjamini-Hochberg q value within the model.

Checks
    prepare() refuses a table whose ranks and discrepancy do not belong to its rows, fit_model() refuses a design
    matrix without full column rank, and a fit that does not converge raises ConvergenceError with the name of the
    model. A fit has converged if the fitting library says so and one further Newton step moves every coefficient
    by less than STEP_TOLERANCE. No warning of the fitting library is silenced.

Columns of an area-level table are described in README.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import PerfectSeparationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # the package folder, which holds measure/
# Resident-weighted percentile ranks and the discrepancy D = max(0, Q - S) / (1 - S): one definition for the whole
# package, in measure/ranks.py.
from measure.ranks import discrepancy, weighted_rank  # noqa: E402,F401

FACTOR_GROUPS = {
    'built_environment': ['population_density', 'building_density', 'multifamily_housing', 'distance_to_coast',
                          'residential_land_share'],
    'population': ['non_white_share', 'aged_65_or_older', 'bachelors_degree', 'poverty', 'no_home_internet'],
}
FACTORS = [f for group in FACTOR_GROUPS.values() for f in group]        # order of the columns of the model
GROUP_OF = {f: group for group, fs in FACTOR_GROUPS.items() for f in fs}
# order of the rows in the tables of the paper
TABLE_ORDER = ['population_density', 'building_density', 'multifamily_housing', 'residential_land_share',
               'distance_to_coast', 'non_white_share', 'aged_65_or_older', 'bachelors_degree', 'poverty',
               'no_home_internet']
MODEL_COLUMNS = ['county', 'residents', 'records', 'rank_sampling_rate', 'rank_spatial_representativeness',
                 'discrepancy']
RANK_TOLERANCE = 1e-9      # largest accepted error of the mean rank and of the discrepancy in the input checks
MAX_ITERATIONS = 200       # of the iteratively reweighted least squares
STEP_TOLERANCE = 1e-6      # a fit has converged if one further Newton step moves every coefficient by less


class ConvergenceError(RuntimeError):
    """A model fit that did not converge. The message names the model."""


# --------------------------------------------------------------------------------------------- data preparation
def check_ranks_and_discrepancy(d):
    """Raise ValueError unless the ranks and the discrepancy of a table belong to its rows: both ranks lie between 0
    and 1 and have a resident-weighted mean of 0.5 (true for resident-weighted percentile ranks computed on exactly
    these rows), and the discrepancy lies between 0 and 1 and equals max(0, Q - S) / (1 - S)."""
    w = d['residents'].to_numpy(float)
    Q = d['rank_sampling_rate'].to_numpy(float)
    S = d['rank_spatial_representativeness'].to_numpy(float)
    D = d['discrepancy'].to_numpy(float)
    if D.min() < 0 or D.max() > 1:
        raise ValueError(f'the discrepancy has to lie between 0 and 1; the table has values from {D.min():.6g} to '
                         f'{D.max():.6g}')
    if Q.min() < 0 or Q.max() > 1 or S.min() < 0 or S.max() >= 1:
        raise ValueError('the ranks have to lie between 0 and 1 (the rank of spatial representativeness below 1); '
                         f'rank_sampling_rate has values from {Q.min():.6g} to {Q.max():.6g}, '
                         f'rank_spatial_representativeness from {S.min():.6g} to {S.max():.6g}')
    for column, rank in (('rank_sampling_rate', Q), ('rank_spatial_representativeness', S)):
        mean = float(np.average(rank, weights=w))
        if abs(mean - 0.5) > RANK_TOLERANCE:
            raise ValueError(f'the resident-weighted mean of {column} is {mean:.9f}, not 0.5: the ranks do not belong '
                             'to the rows of the table. Compute the resident-weighted percentile ranks on exactly '
                             'the areas of the dataset and scale that are in the table (measure/ranks.py, '
                             'weighted_rank)')
    gap = float(np.abs(D - discrepancy(Q, S)).max())
    if gap > RANK_TOLERANCE:
        raise ValueError('the discrepancy differs from max(0, Q - S) / (1 - S) of the two ranks in the table (largest '
                         f'difference {gap:.3g}). Compute it from the ranks of the same rows (measure/ranks.py, '
                         'discrepancy)')


def prepare(areas, factors=FACTORS):
    """Analysis table of one dataset at one scale: the input rows with the log record count and the factors
    standardized with resident weights (columns 'z_<factor>': mean 0 and standard deviation 1 over residents).

    The ranks and the discrepancy are taken as given: they are defined on exactly these areas, so rows with missing
    values are an error here and are not dropped. A ValueError is raised for a missing column, a missing or infinite
    value, residents or records that are not positive, fewer than two counties, ranks or a discrepancy that do not
    belong to the rows (see check_ranks_and_discrepancy), and a factor without variation."""
    need = MODEL_COLUMNS + list(factors)
    missing = [c for c in need if c not in areas.columns]
    if missing:
        raise ValueError(f'columns missing from the area-level table: {missing}')
    d = areas.reset_index(drop=True).copy()
    numeric = d[[c for c in need if c != 'county']].astype(float)
    bad = [c for c in need if (d[c].isna() if c == 'county' else ~np.isfinite(numeric[c])).any()]
    if bad:
        raise ValueError(f'the area-level table has missing or infinite values in the columns of the model: {bad}')
    if (d['residents'] <= 0).any() or (d['records'] <= 0).any():
        raise ValueError('residents and records have to be positive in every area')
    n_counties = d['county'].nunique()
    if n_counties < 2:
        where = 'the table has no areas' if n_counties == 0 else 'the areas of the table lie in 1 county'
        raise ValueError(f'{where}; the model needs at least two counties (standard errors are clustered by county)')
    check_ranks_and_discrepancy(d)
    w = d['residents'].to_numpy(float)
    d['log_records'] = np.log(d['records'].astype(float))
    for c in factors:
        mu = np.average(d[c], weights=w)
        sd = np.sqrt(np.average((d[c] - mu) ** 2, weights=w))
        if not sd > 1e-12 * max(1.0, abs(mu)):
            raise ValueError(f'the factor {c} has the same value in every area (standard deviation 0) and cannot be '
                             'standardized; a model needs variation in every factor')
        d['z_' + c] = (d[c] - mu) / sd
    return d


def model_arrays(d):
    """Outcome, weights (residents divided by mean residents) and county labels of an analysis table."""
    y = d['discrepancy'].to_numpy(float)
    w = (d['residents'] / d['residents'].mean()).to_numpy(float)
    g = d['county'].to_numpy()
    return y, w, g


def design(d, zvars, controls=True, county='means', extra=None):
    """Design matrix. Columns: intercept, standardized factors, controls (cubic B-spline of the sampling-rate rank
    with 4 degrees of freedom, log record count), then the resident-weighted county means of the standardized
    factors (county='means') or one indicator per county but the first (county='indicators'), then extra columns."""
    w = d['residents'].to_numpy(float)
    X = pd.DataFrame({'const': 1.0}, index=d.index)
    for v in zvars:
        X[v] = d[v]
    if controls:
        bs = patsy.dmatrix('bs(Q, df=4, degree=3, include_intercept=False) - 1',
                           pd.DataFrame({'Q': d['rank_sampling_rate']}), return_type='dataframe')
        bs.columns = [f'spline_{i}' for i in range(bs.shape[1])]
        X = pd.concat([X, bs], axis=1)
        X['log_records'] = d['log_records']
    if county == 'means':
        g = d['county']
        for v in zvars:
            num = (d[v] * w).groupby(g).transform('sum')
            den = pd.Series(w, index=d.index).groupby(g).transform('sum')
            X['county_mean_' + v] = num / den
    elif county == 'indicators':
        X = pd.concat([X, pd.get_dummies(d['county'], prefix='county', drop_first=True, dtype=float)], axis=1)
    if extra is not None:
        X = pd.concat([X, extra], axis=1)
    return X


# --------------------------------------------------------------------------------------------- estimation
def cluster_covariance(X, resid_w, hess, groups):
    """Sandwich covariance A^-1 B A^-1 * G / (G - 1) with one cluster per group.
    resid_w = w_i * (y_i - mu_i); hess = X' diag(w_i * mu_i * (1 - mu_i)) X (or X' diag(w_i) X for least squares)."""
    S = X * resid_w[:, None]
    gid = pd.factorize(groups)[0]
    G = gid.max() + 1
    Sg = np.zeros((G, X.shape[1]))
    np.add.at(Sg, gid, S)
    B = Sg.T @ Sg
    Ainv = np.linalg.pinv(hess)
    return Ainv @ B @ Ainv * G / (G - 1)


def newton_step(y, Xv, w, mu):
    """Largest absolute change of a coefficient in one further Newton step at a solution with fitted values mu
    (0 at the optimum)."""
    XtW = Xv.T * (w * mu * (1 - mu))
    return float(np.max(np.abs(np.linalg.lstsq(XtW @ Xv, Xv.T @ (w * (y - mu)), rcond=None)[0])))


def fit_fractional_logit(y, X, w, groups, name='fractional-logit model'):
    """Weighted fractional logit by iteratively reweighted least squares (statsmodels GLM, Binomial family,
    var_weights = w). Returns coefficients, the covariance matrix clustered by group and the fitted values.

    Raises ConvergenceError, with the name of the model, if the fit reproduces the outcome exactly (the coefficients
    are then not finite), if the iterations have not converged after MAX_ITERATIONS, or if one further Newton step
    still moves a coefficient by STEP_TOLERANCE or more. Warnings of the fitting library are not silenced."""
    Xv = X.to_numpy(float)
    size = f'{Xv.shape[0]} areas, {Xv.shape[1]} columns'
    exact = f'{name}: the fit reproduces the outcome exactly, so the coefficients are not defined ({size})'
    try:
        res = sm.GLM(y, Xv, family=sm.families.Binomial(), var_weights=w).fit(maxiter=MAX_ITERATIONS, tol=1e-10)
    except PerfectSeparationError as error:
        raise ConvergenceError(exact) from error
    beta = res.params
    mu = 1 / (1 + np.exp(-(Xv @ beta)))
    if np.allclose(mu - y, 0):
        raise ConvergenceError(exact)
    if not res.converged:
        raise ConvergenceError(f'{name}: the fractional-logit fit did not converge in {MAX_ITERATIONS} iterations '
                               f'({size})')
    step = newton_step(y, Xv, w, mu)
    if not step < STEP_TOLERANCE:
        raise ConvergenceError(f'{name}: the fractional-logit fit did not converge: one further Newton step moves a '
                               f'coefficient by {step:.3g} ({size})')
    hess = (Xv * (w * mu * (1 - mu))[:, None]).T @ Xv
    V = cluster_covariance(Xv, w * (y - mu), hess, groups)
    return beta, V, mu


def average_marginal_change(beta, V, mu, X, w, names):
    """Average change in the outcome per one standard deviation of each named column (the columns are z scores):
    the weighted mean of beta_k * mu_i * (1 - mu_i), with the delta-method standard error. The gradient includes
    the dependence of mu_i * (1 - mu_i) on every coefficient."""
    Xv = X.to_numpy(float)
    cols = list(X.columns)
    ww = w / w.sum()
    s = mu * (1 - mu)
    ds = s * (1 - 2 * mu)
    out = []
    for v in names:
        k = cols.index(v)
        est = float(np.sum(ww * beta[k] * s))
        grad = (ww * beta[k] * ds) @ Xv
        grad[k] += float(np.sum(ww * s))
        se = float(np.sqrt(grad @ V @ grad))
        out.append((v, est, se))
    return out


def fit_wls(y, X, w, groups):
    """Weighted least squares with the covariance matrix clustered by group."""
    Xv = X.to_numpy(float)
    XtWX = (Xv * w[:, None]).T @ Xv
    beta = np.linalg.solve(XtWX, (Xv * w[:, None]).T @ y)
    resid = y - Xv @ beta
    V = cluster_covariance(Xv, w * resid, XtWX, groups)
    return beta, V


def bernoulli_deviance(y, mu, w):
    """Weighted deviance of the Bernoulli quasi-likelihood."""
    mu = np.clip(mu, 1e-15, 1 - 1e-15)
    t1 = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    t2 = np.where(y < 1, (1 - y) * np.log(np.where(y < 1, 1 - y, 1.0) / (1 - mu)), 0.0)
    return float(2 * np.sum(w * (t1 + t2)))


def quasi_log_likelihood(y, mu, w):
    """Weighted Bernoulli quasi-log-likelihood."""
    mu = np.clip(mu, 1e-15, 1 - 1e-15)
    return float(np.sum(w * (y * np.log(mu) + (1 - y) * np.log(1 - mu))))


def irls(y, Xv, w, tol=1e-11, maxiter=MAX_ITERATIONS):
    """Plain iteratively reweighted least squares for the same quasi-likelihood on a fixed design matrix (used for
    the delete-one-county refits). Returns coefficients, fitted values and the deviance. The caller tests the
    convergence (model_diagnostics.jackknife_se: one further Newton step)."""
    mu = np.full(len(y), np.average(y, weights=w))
    eta = np.log(mu / (1 - mu))
    dev_old = bernoulli_deviance(y, mu, w)
    beta = None
    for _ in range(maxiter):
        v = mu * (1 - mu)
        z = eta + (y - mu) / v
        W = w * v
        XtW = Xv.T * W
        beta = np.linalg.lstsq(XtW @ Xv, XtW @ z, rcond=None)[0]
        eta = Xv @ beta
        mu = 1 / (1 + np.exp(-eta))
        dev = bernoulli_deviance(y, mu, w)
        if abs(dev - dev_old) <= tol * (abs(dev) + 0.1):
            break
        dev_old = dev
    return beta, mu, dev


def check_full_rank(X, name='model'):
    """Raise ValueError if the design matrix has not full column rank (for example because a factor has the same
    value in all areas of every county and so equals its county mean)."""
    Xv = X.to_numpy(float)
    rank = int(np.linalg.matrix_rank(Xv))
    if rank < Xv.shape[1]:
        raise ValueError(f'{name}: the design matrix has {Xv.shape[1]} columns but only rank {rank}, so the '
                         'coefficients are not identified. Columns of the model are linear combinations of other '
                         'columns (for example, a factor that has one value per county equals its county mean)')


def fit(d, zvars, y, w, g, county='means', extra=None, name='model', require_full_rank=False):
    """Fit the model with the standardized factors zvars. Returns the design matrix, coefficients, clustered
    covariance matrix, fitted values, deviance, quasi-log-likelihood, number of parameters and the quasi-likelihood
    information criterion QIC = -2 * quasi-log-likelihood + 2 * trace(A V). A fit that does not converge raises
    ConvergenceError with `name`; with require_full_rank the column rank of the design matrix is tested first."""
    X = design(d, zvars, county=county, extra=extra)
    if require_full_rank:
        check_full_rank(X, name)
    beta, V, mu = fit_fractional_logit(y, X, w, g, name=name)
    Xv = X.to_numpy(float)
    hess = (Xv * (w * mu * (1 - mu))[:, None]).T @ Xv
    q = quasi_log_likelihood(y, mu, w)
    return dict(X=X, beta=beta, V=V, mu=mu, dev=bernoulli_deviance(y, mu, w), qll=q, p=X.shape[1],
                qic=-2 * q + 2 * float(np.trace(hess @ V)))


def table_order(t):
    """Rows of a table with a column 'factor' in the order of the tables of the paper."""
    if not set(t['factor']) <= set(TABLE_ORDER):
        return t
    position = t['factor'].map({f: i for i, f in enumerate(TABLE_ORDER)})
    return t.iloc[np.argsort(position.to_numpy(), kind='stable')].reset_index(drop=True)


def estimate_table(est, n_areas, n_counties):
    """Table of estimates from a list of (column, estimate, standard error): 95% interval, two-sided normal p value
    and Benjamini-Hochberg q value across the factors of the model. An estimate that is not finite or a standard
    error that is not positive is an error (the model is not identified)."""
    bad = [v for v, e, s in est if not (np.isfinite(e) and np.isfinite(s) and s > 0)]
    if bad:
        raise ValueError(f'no finite estimate with a positive standard error for {bad}: the model is not identified '
                         'on these areas')
    p = [2 * stats.norm.sf(abs(e / s)) for _, e, s in est]
    q = multipletests(p, method='fdr_bh')[1]
    rows = []
    for (v, e, s), pv, qv in zip(est, p, q):
        factor = v[2:] if v.startswith('z_') else v
        rows.append(dict(group=GROUP_OF.get(factor, ''), factor=factor, estimate=e, se=s, ci_low=e - 1.96 * s,
                         ci_high=e + 1.96 * s, p=pv, q=qv, n_areas=int(n_areas), n_counties=int(n_counties)))
    return table_order(pd.DataFrame(rows))


def fit_model(d, factors=FACTORS, name='reported model'):
    """The reported model on an analysis table from prepare(). Returns the table of estimates (one row per factor)
    and the fit (see fit()). Raises ValueError if the design matrix has not full column rank and ConvergenceError
    if the fit does not converge; both messages start with `name`."""
    zvars = ['z_' + f for f in factors]
    y, w, g = model_arrays(d)
    f = fit(d, zvars, y, w, g, name=name, require_full_rank=True)
    est = average_marginal_change(f['beta'], f['V'], f['mu'], f['X'], w, zvars)
    return estimate_table(est, len(d), d['county'].nunique()), f
