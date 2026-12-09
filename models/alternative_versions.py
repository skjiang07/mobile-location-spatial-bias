"""The discrepancy model refitted with an alternative version of spatial representativeness.

A version supplies, for every area, its own value of spatial representativeness and, where the version says so, its
own sampling rate and record count. The areas of analysis, the ranks, the discrepancy, the standardized factors and
the county means are recomputed on the areas of each version, so each version has its own areas of analysis.
Every refit is tested like the reported model (input checks, column rank, convergence); an error names the dataset,
the scale and the version.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from discrepancy_model import (FACTOR_GROUPS, FACTORS, ConvergenceError, discrepancy, fit_model, model_arrays, prepare,
                               weighted_rank)
from model_diagnostics import jackknife_se

VERSION_COLUMNS = ['county', 'residents', 'records', 'sampling_rate', 'spatial_representativeness']
SCALES = ['census_tract', 'block_group']


def version_areas(areas, factors=FACTORS):
    """Analysis table of one dataset, scale and version. Keeps the areas in which residents and the version's
    spatial representativeness, sampling rate and record count are finite and above 0 and every factor is finite;
    the other rows are left out without an error. Then recomputes the resident-weighted ranks and the discrepancy on
    the areas kept and standardizes the factors."""
    missing = [c for c in VERSION_COLUMNS + list(factors) if c not in areas.columns]
    if missing:
        raise ValueError(f'columns missing from the table of the version: {missing}')
    d = areas[['county', 'residents'] + list(factors)].copy()
    d['sampling_rate'] = areas['sampling_rate'].astype(float)
    d['records'] = areas['records'].astype(float)
    d['spatial_representativeness'] = areas['spatial_representativeness'].astype(float)
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=list(factors) + ['sampling_rate', 'spatial_representativeness', 'records'])
    d = d[(d['residents'] > 0) & (d['sampling_rate'] > 0) & (d['spatial_representativeness'] > 0)
          & (d['records'] > 0)].reset_index(drop=True)
    if d.empty:
        raise ValueError('no area of the version has a defined and positive spatial representativeness, sampling '
                         'rate and record count and all factors')
    w = d['residents'].to_numpy(float)
    d['rank_sampling_rate'] = weighted_rank(d['sampling_rate'].to_numpy(float), w)
    d['rank_spatial_representativeness'] = weighted_rank(d['spatial_representativeness'].to_numpy(float), w)
    d['discrepancy'] = discrepancy(d['rank_sampling_rate'], d['rank_spatial_representativeness'])
    return prepare(d, factors)


def refit_version(areas, factors=FACTORS):
    """Refit the model on the area-level table of one dataset, scale and version. Returns the estimates with the
    interval from standard errors clustered by county and the interval from the delete-one-county jackknife, and the
    analysis table."""
    d = version_areas(areas, factors)
    est, f = fit_model(d, factors, name='model of the version')
    zvars = ['z_' + v for v in factors]
    y, w, g = model_arrays(d)
    se_jk, G, _, _ = jackknife_se(f, zvars, y, w, g)
    est['jackknife_se'] = [float(se_jk['z_' + v]) for v in est['factor']]
    est['jackknife_ci_low'] = est['estimate'] - 1.96 * est['jackknife_se']
    est['jackknife_ci_high'] = est['estimate'] + 1.96 * est['jackknife_se']
    return est, d


def check_alternative_table(table):
    """Checks of the table of the alternative versions that need no fit: the columns 'dataset', 'scale' and 'version'
    are present, the table has rows, no label is missing in 'dataset', 'state', 'scale', 'version' or 'county', every
    label in 'scale' is 'census_tract' or 'block_group', and the rows of a dataset have one state (as in the
    area-level table). The columns and values of a version are checked when the version is fitted (version_areas,
    discrepancy_model.prepare)."""
    missing = [c for c in ['dataset', 'scale', 'version'] if c not in table.columns]
    if missing:
        raise ValueError(f'columns missing from the table of the alternative versions: {missing}')
    if table.empty:
        raise ValueError('the table of the alternative versions has no rows')
    for c in ['dataset', 'state', 'scale', 'version', 'county']:
        if c in table.columns and table[c].isna().any():
            raise ValueError(f'missing value in column {c} of the table of the alternative versions')
    unknown = sorted(set(table['scale']) - set(SCALES), key=str)
    if unknown:
        raise ValueError(f'unknown scale labels {unknown} in the table of the alternative versions; expected {SCALES}')
    if 'state' in table.columns:                               # the rows of a dataset form one model per scale
        states = table.groupby('dataset', sort=False, observed=True)['state'].nunique(dropna=False)
        several = [str(dataset) for dataset, n_states in states.items() if n_states > 1]
        if several:
            raise ValueError(f'the rows of a dataset form one model per scale and version, but {several} have rows of '
                             f'more than one state in the table of the alternative versions; give a dataset that '
                             f'covers two states one name per state')


def alternative_versions(table, factors=FACTORS, reference_version='A0', focus='residential_land_share'):
    """Refit the model for every dataset, scale and version of a stacked area-level table (columns 'dataset',
    'scale', 'version' and the columns of a version; 'state' and 'version_label' are copied if present). Returns
      summary    one row per dataset, scale and version: areas, residents retained (residents of the areas of the
                 version in percent of the residents of the areas of the reference version), the estimate of the
                 factor `focus` with both intervals, and the largest absolute estimate among the population factors;
      estimates  one row per dataset, scale, version and factor."""
    check_alternative_table(table)
    long, summary = [], []
    keys = [c for c in ['dataset', 'state', 'scale'] if c in table.columns]
    has_label = 'version_label' in table.columns
    groups = [(dict(zip(keys, key)), part) for key, part in table.groupby(keys, sort=False, observed=True)]
    # Order of the other tables: datasets as they first appear in the table, census tracts before block groups.
    datasets = list(dict.fromkeys(table['dataset']))
    groups.sort(key=lambda g: (datasets.index(g[0]['dataset']), SCALES.index(g[0]['scale'])))
    for key, part in groups:
        reference = None
        versions = list(dict.fromkeys(part['version']))
        if reference_version in versions:
            versions = [reference_version] + [v for v in versions if v != reference_version]
        for version in versions:
            rows = part[part['version'] == version]
            try:
                est, d = refit_version(rows, factors)
            except (ValueError, RuntimeError) as error:
                if type(error) not in (ValueError, RuntimeError, ConvergenceError):
                    raise
                raise type(error)(f'{key["dataset"]}, {key["scale"]}, version {version}: {error}') from error
            residents = float(d['residents'].to_numpy(float).sum())
            if version == reference_version:
                reference = residents
            retained = 100 * residents / reference if reference else np.nan
            label = {'version_label': rows['version_label'].iloc[0]} if has_label else {}
            head = dict(key, version=version, **label)
            long.append(est.assign(residents_retained_pct=retained, **head))
            r = est[est['factor'] == focus].iloc[0]
            population = est[est['factor'].isin(FACTOR_GROUPS['population'])]
            top = population.loc[population['estimate'].abs().idxmax()]
            summary.append(dict(head, n_areas=len(d), residents_retained_pct=retained, factor=focus,
                                estimate=r['estimate'], ci_low=r['ci_low'], ci_high=r['ci_high'],
                                jackknife_ci_low=r['jackknife_ci_low'], jackknife_ci_high=r['jackknife_ci_high'],
                                largest_absolute_population_estimate=abs(top['estimate']),
                                largest_absolute_population_factor=top['factor'],
                                n_counties=int(d['county'].nunique()), q=r['q']))
    long = pd.concat(long, ignore_index=True)
    first = keys + ['version'] + (['version_label'] if has_label else []) + ['group', 'factor']
    return pd.DataFrame(summary), long[first + [c for c in long.columns if c not in first]]
