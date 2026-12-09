"""Diagnostics of the discrepancy model: model fit, residual deviance accounted for by each group of factors
(Shapley decomposition), variance inflation factors, residual Moran's I, and the delete-one-county jackknife.

Every function takes an analysis table from discrepancy_model.prepare(). Every fit is tested for convergence; a
fit that does not converge raises discrepancy_model.ConvergenceError with the name of the model.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from discrepancy_model import (FACTOR_GROUPS, FACTORS, GROUP_OF, STEP_TOLERANCE, ConvergenceError, bernoulli_deviance,
                               design, fit, irls, model_arrays, newton_step, table_order)
from robustness_models import pearson_residuals, residual_moran

JACKKNIFE_STEP_TOLERANCE = STEP_TOLERANCE          # convergence test of the delete-one-county refits


# --------------------------------------------------------------------------------------------- model fit
def model_fit(d, factors=FACTORS):
    """Fit of the controls-only model (B-spline of the sampling-rate rank and log record count) and of the model with
    the ten factors and their county means: deviance R2 (one minus deviance over the deviance of the intercept-only
    model), its increment over the controls-only model in percentage points, the share of the residual deviance of
    the controls-only model that the factors account for (percent), and QIC."""
    y, w, g = model_arrays(d)
    zvars = ['z_' + f for f in factors]
    base = fit(d, [], y, w, g, name='controls-only model')
    full = fit(d, zvars, y, w, g, name='model with the controls and the ten factors')
    mu0 = np.full(len(y), np.average(y, weights=w))
    D0 = bernoulli_deviance(y, mu0, w)
    Db = base['dev']
    rows = []
    for name, f in [('controls_only', base), ('controls_and_ten_factors', full)]:
        rows.append(dict(model=name, deviance_r2=1 - f['dev'] / D0,
                         increment_over_controls_only_pct_points=100 * (Db - f['dev']) / D0,
                         residual_deviance_accounted_pct=100 * (Db - f['dev']) / Db, qic=f['qic'],
                         n_areas=len(d), n_counties=int(d['county'].nunique()), n_parameters=f['p'],
                         deviance=f['dev'], null_deviance=D0))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- deviance by group
def shapley(value, K):
    """Shapley values of K players. value: dict frozenset(player indices) -> value, with value[frozenset()] = 0."""
    phi = np.zeros(K)
    for j in range(K):
        others = [k for k in range(K) if k != j]
        for s in range(K):
            for S in itertools.combinations(others, s):
                S = frozenset(S)
                inc = value[S | {j}] - value[S]
                phi[j] += math.factorial(s) * math.factorial(K - s - 1) / math.factorial(K) * inc
    return phi


def deviance_by_group(d, groups=FACTOR_GROUPS):
    """Shapley decomposition of the deviance explained over the controls-only model across the groups of factors:
    the model is fitted with every subset of the groups (each group enters with its factors and their county means),
    and a group's value is its mean gain in explained deviance over all orders in which the groups can be added.
    Returns one row per group and one row for all ten factors together (the groups add up to it)."""
    y, w, g = model_arrays(d)
    names = list(groups)
    K = len(names)
    fits = {}
    for s in range(K + 1):
        for S in itertools.combinations(range(K), s):
            zvars = ['z_' + v for j in S for v in groups[names[j]]]
            members = ', '.join(names[j] for j in S) if S else 'no group of factors (controls only)'
            fits[frozenset(S)] = fit(d, zvars, y, w, g, name=f'model of the deviance decomposition with {members}')
    D0 = bernoulli_deviance(y, np.full(len(y), np.average(y, weights=w)), w)
    Db = fits[frozenset()]['dev']
    value = {S: (Db - f['dev']) / D0 for S, f in fits.items()}          # increment in deviance R2
    phi = shapley(value, K)
    total = value[frozenset(range(K))]
    rows = [dict(group=b, residual_deviance_accounted_pct=100 * phi[j] * D0 / Db,
                 share_of_all_ten_factors_pct=100 * phi[j] / total, deviance_r2_pct_points=100 * phi[j])
            for j, b in enumerate(names)]
    rows.append(dict(group='all_ten_factors', residual_deviance_accounted_pct=100 * total * D0 / Db,
                     share_of_all_ten_factors_pct=100.0, deviance_r2_pct_points=100 * total))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- variance inflation
def vif_factors_only(d, zvars):
    """Resident-weighted variance inflation factor of each standardized factor on the other factors."""
    w = d['residents'].to_numpy(float)
    out = {}
    for v in zvars:
        others = [o for o in zvars if o != v]
        Xo = np.column_stack([np.ones(len(d))] + [d[o].to_numpy(float) for o in others])
        yv = d[v].to_numpy(float)
        beta = np.linalg.lstsq(Xo * np.sqrt(w)[:, None], yv * np.sqrt(w), rcond=None)[0]
        r = yv - Xo @ beta
        r2 = 1 - np.average(r ** 2, weights=w) / np.average((yv - np.average(yv, weights=w)) ** 2, weights=w)
        out[v] = 1 / (1 - r2)
    return out


def weighted_vif(M, wt):
    """Resident-weighted variance inflation factor of every column of M on all other columns (the diagonal of the
    inverse weighted correlation matrix)."""
    M = np.asarray(M, float)
    m = (wt[:, None] * M).sum(0) / wt.sum()
    Z = M - m
    Cv = (Z * wt[:, None]).T @ Z / wt.sum()
    sd = np.sqrt(np.diag(Cv))
    return np.diag(np.linalg.inv(Cv / np.outer(sd, sd)))


def variance_inflation(d, factors=FACTORS):
    """Variance inflation factor of each factor among the factors only, and with the county means of the factors
    added."""
    zvars = ['z_' + f for f in factors]
    wt = d['residents'].to_numpy(float)
    only = vif_factors_only(d, zvars)
    Xc = design(d, zvars, controls=False)                                # intercept, factors, county means
    zc = [c for c in Xc.columns if c != 'const']
    with_means = dict(zip(zc, weighted_vif(Xc[zc].to_numpy(float), wt)))
    return table_order(pd.DataFrame([dict(group=GROUP_OF.get(f, ''), factor=f, vif_factors_only=only['z_' + f],
                                          vif_with_county_means=with_means['z_' + f]) for f in factors]))


# --------------------------------------------------------------------------------------------- residual Moran's I
def moran_of_fit(d, f):
    """Moran's I of the Pearson residuals of a fit (eight nearest areas, 999 permutations) and its p value."""
    y, _, _ = model_arrays(d)
    return residual_moran(pearson_residuals(y, f['mu']), d)


# --------------------------------------------------------------------------------------------- jackknife
def jackknife_se(f, zvars, y, w, g):
    """Delete-one-county jackknife standard errors of the average changes. The design matrix of the full fit is held
    fixed (ranks, standardized factors, spline basis and county means are not recomputed); one county is left out at
    a time and the model is refitted. V = (G - 1) / G * sum over counties of (estimate without the county - mean)^2.
    Every refit is tested for convergence: one further Newton step has to move every coefficient by less than
    JACKKNIFE_STEP_TOLERANCE; otherwise ConvergenceError names the county that was left out. Returns the standard
    errors, the number of counties, the largest difference between the estimates of the refit routine and of the
    full fit on all counties, and the largest further Newton step."""
    cols = list(f['X'].columns)
    Xv = f['X'].to_numpy(float)
    idx = [cols.index(v) for v in zvars]
    counties = sorted(set(g))
    G = len(counties)
    th = np.empty((G, len(zvars)))
    steps = np.empty(G)
    for j, c in enumerate(counties):
        keep = g != c
        beta, mu, _ = irls(y[keep], Xv[keep], w[keep])
        steps[j] = newton_step(y[keep], Xv[keep], w[keep], mu)
        if not steps[j] < JACKKNIFE_STEP_TOLERANCE:
            raise ConvergenceError(f'delete-one-county jackknife: the refit without county {c} did not converge '
                                   f'(one further Newton step moves a coefficient by {steps[j]:.3g}; '
                                   f'{int(keep.sum())} areas, {Xv.shape[1]} columns)')
        ww = w[keep] / w[keep].sum()
        th[j] = beta[idx] * np.sum(ww * mu * (1 - mu))
    step = float(steps.max())
    se = np.sqrt((G - 1) / G * np.sum((th - th.mean(axis=0)) ** 2, axis=0))
    b0, mu0, _ = irls(y, Xv, w)
    full_irls = b0[idx] * np.sum(w / w.sum() * mu0 * (1 - mu0))
    full_glm = f['beta'][idx] * np.sum(w / w.sum() * f['mu'] * (1 - f['mu']))
    return dict(zip(zvars, se)), G, float(np.max(np.abs(full_irls - full_glm))), step


def jackknife_table(d, estimates, f, factors=FACTORS):
    """Estimates of the reported model with two 95% intervals: from the standard errors clustered by county and from
    the delete-one-county jackknife; se_ratio is the jackknife standard error over the clustered one."""
    zvars = ['z_' + v for v in factors]
    y, w, g = model_arrays(d)
    se_jk, G, _, _ = jackknife_se(f, zvars, y, w, g)
    t = estimates[['group', 'factor', 'estimate', 'ci_low', 'ci_high']].copy()
    jackknife = np.array([float(se_jk['z_' + v]) for v in t['factor']])
    t['jackknife_ci_low'] = t['estimate'] - 1.96 * jackknife
    t['jackknife_ci_high'] = t['estimate'] + 1.96 * jackknife
    t['se_ratio'] = jackknife / estimates['se'].to_numpy()
    t['n_counties'] = G
    t['se'] = estimates['se'].to_numpy()
    t['jackknife_se'] = jackknife
    t['jackknife_excludes_zero'] = t['estimate'].abs().to_numpy() > 1.96 * jackknife
    return t
