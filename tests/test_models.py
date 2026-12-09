"""Software tests of the model code in models/ on random areas generated in memory.

These are tests of the code only. The areas are random numbers in which two factors have a known relation with the
outcome. They are not a dataset and they say nothing about any dataset of the paper. Most tests compare a function of
models/ with the same quantity computed a second time, in a few explicit lines, inside the test.

One test writes a small random table to a temporary folder, runs the command line of models/run_models.py on it and
removes the folder; another writes a small table through models/run_models.py to a temporary folder and removes
it. Nothing else is written to disk.

Run as a script (python -B test_models.py) or with pytest (python -B -m pytest test_models.py). The tests of
Moran's I, of the eigenvector filtering, of whole runs and of the command line need libpysal and esda. Without them
these tests are skipped: the script prints "skipped" for each of them and counts them separately from the tests
that passed.
"""
from __future__ import annotations

import contextlib
import functools
import io
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import BSpline

sys.dont_write_bytecode = True
MODELS = Path(__file__).resolve().parents[1] / 'models'
sys.path.insert(0, str(MODELS))

import alternative_versions as av  # noqa: E402
import discrepancy_model as dm  # noqa: E402
import model_diagnostics as md  # noqa: E402
import robustness_models as rm  # noqa: E402
import run_models  # noqa: E402

POSITIVE, NEGATIVE = 'residential_land_share', 'building_density'      # factors with a known effect in the test data
ZVARS = ['z_' + f for f in dm.FACTORS]
CONTROLS = ['const', 'spline_0', 'spline_1', 'spline_2', 'spline_3', 'log_records']
ESTIMATE_COLUMNS = ['group', 'factor', 'estimate', 'se', 'ci_low', 'ci_high', 'p', 'q', 'n_areas', 'n_counties']
# Columns of the output files after dataset, state and scale, as README.md of models/ lists them.
OUTPUT_COLUMNS = {
    'table2_estimates': ['dataset', 'state', 'scale'] + ESTIMATE_COLUMNS,
    'table2_deviance': ['dataset', 'state', 'scale', 'group', 'residual_deviance_accounted_pct'],
    'table2_models': ['dataset', 'state', 'scale', 'mean_discrepancy', 'n_areas', 'n_counties'],
    'table_S06_estimates': ['dataset', 'state', 'scale'] + ESTIMATE_COLUMNS,
    'table_S07_robustness': (['dataset', 'state', 'group', 'factor', 'sign_reported', 'significant_reported']
                             + [f'{c}_model_{k}' for k in range(1, 8) for c in ('sign', 'significant')]
                             + ['models_same_sign_and_significant', 'models_same_sign']),
    'table_S07_robustness_estimates': ['dataset', 'state', 'model_number', 'model'] + ESTIMATE_COLUMNS,
    'table_S08_model_fit': ['dataset', 'state', 'scale', 'model', 'deviance_r2',
                            'increment_over_controls_only_pct_points', 'residual_deviance_accounted_pct', 'qic',
                            'n_areas', 'n_counties', 'n_parameters', 'deviance', 'null_deviance'],
    'table_S09_deviance_by_group': ['dataset', 'state', 'scale', 'group', 'residual_deviance_accounted_pct',
                                    'share_of_all_ten_factors_pct', 'deviance_r2_pct_points'],
    'table_S10_variance_inflation': ['dataset', 'state', 'scale', 'group', 'factor', 'vif_factors_only',
                                     'vif_with_county_means'],
    'table_S11_residual_autocorrelation': ['dataset', 'state', 'scale', 'n_areas', 'morans_i', 'p', 'n_eigenvectors',
                                           'morans_i_with_eigenvectors', 'p_with_eigenvectors'],
    'table_S12_jackknife': ['dataset', 'state', 'scale', 'group', 'factor', 'estimate', 'ci_low', 'ci_high',
                            'jackknife_ci_low', 'jackknife_ci_high', 'se_ratio', 'n_counties', 'se', 'jackknife_se',
                            'jackknife_excludes_zero'],
    'table_S13_alternative_versions': ['dataset', 'state', 'scale', 'version', 'version_label', 'n_areas',
                                       'residents_retained_pct', 'factor', 'estimate', 'ci_low', 'ci_high',
                                       'jackknife_ci_low', 'jackknife_ci_high', 'largest_absolute_population_estimate',
                                       'largest_absolute_population_factor', 'n_counties', 'q'],
    'table_S13_alternative_versions_estimates': (['dataset', 'state', 'scale', 'version', 'version_label']
                                                 + ESTIMATE_COLUMNS + ['jackknife_se', 'jackknife_ci_low',
                                                                       'jackknife_ci_high', 'residents_retained_pct']),
}


# --------------------------------------------------------------------------------------------- helpers
class Skipped(Exception):
    """A test that cannot run in this environment."""


def need_spatial_libraries():
    """Skip the calling test if libpysal or esda is missing."""
    try:
        import esda  # noqa: F401
        import libpysal  # noqa: F401
    except ImportError:
        message = "libpysal and esda are needed for Moran's I and the eigenvector filtering"
        if 'pytest' in sys.modules:
            import pytest
            pytest.skip(message)
        raise Skipped(message)


def raises(kind, text, function, *args, **kwargs):
    """The message of the error if function(*args, **kwargs) raises `kind` with `text` in the message."""
    try:
        function(*args, **kwargs)
    except kind as error:
        assert text in str(error), f'{text!r} is not in the message: {error}'
        return str(error)
    raise AssertionError(f'{kind.__name__} with {text!r} was not raised')


def expit(v):
    return 1 / (1 + np.exp(-v))


def random_areas(n_counties=24, per_county=30, seed=1, small_counties=0, spatial=0.0):
    """Random areas (test data, not a dataset) with the columns of an area-level table.

    Spatial representativeness falls with the factor POSITIVE and rises with the factor NEGATIVE, so the discrepancy
    rises with the first and falls with the second; no other factor is related to it. The two ranks and the
    discrepancy are computed from the values, as in a real table. The first `small_counties` counties keep 4, 5, ...
    areas, and `spatial` adds a smooth spatial pattern to spatial representativeness."""
    rng = np.random.default_rng(seed)
    n = n_counties * per_county
    county_number = np.repeat(np.arange(n_counties), per_county)
    t = pd.DataFrame({'dataset': 'random test areas', 'state': 'FL', 'scale': 'census_tract',
                      'county': [f'{k:03d}' for k in county_number],
                      'residents': rng.integers(500, 6000, n).astype(float),
                      'records': rng.integers(20, 900, n).astype(float),
                      'x': rng.uniform(0, 50_000, n), 'y': rng.uniform(0, 50_000, n)})
    county_part = rng.normal(0, 0.5, (n_counties, len(dm.FACTORS)))
    for j, f in enumerate(dm.FACTORS):
        t[f] = county_part[county_number, j] + rng.normal(0, 1, n)
    t['sampling_rate'] = rng.lognormal(0, 0.6, n)
    field = np.sin(t['x'] / 2500.0) * np.cos(t['y'] / 2500.0)
    latent = -0.8 * t[POSITIVE] + 0.6 * t[NEGATIVE] - spatial * field + rng.normal(0, 1, n)
    t['spatial_representativeness'] = expit(latent)
    keep = np.ones(n, bool)
    for k in range(small_counties):
        keep[np.flatnonzero(county_number == k)[4 + k:]] = False
    t = t[keep].reset_index(drop=True)
    w = t['residents'].to_numpy(float)
    t['rank_sampling_rate'] = dm.weighted_rank(t['sampling_rate'], w)
    t['rank_spatial_representativeness'] = dm.weighted_rank(t['spatial_representativeness'], w)
    t['discrepancy'] = dm.discrepancy(t['rank_sampling_rate'], t['rank_spatial_representativeness'])
    return t


@functools.lru_cache(maxsize=None)
def fitted():
    """The standard test table, its analysis table, the estimates and the fit of the reported model."""
    areas = random_areas()
    d = dm.prepare(areas)
    est, f = dm.fit_model(d)
    return areas, d, est, f


@functools.lru_cache(maxsize=None)
def spatial_table():
    """Test table with a spatial pattern in the outcome and five small counties, with its analysis table."""
    areas = random_areas(seed=5, small_counties=5, spatial=1.0)
    return areas, dm.prepare(areas)


def newton_logit(X, y, w):
    """Weighted logit coefficients by Newton steps on the score equations (written for the test)."""
    b = np.zeros(X.shape[1])
    for _ in range(100):
        m = expit(X @ b)
        step = np.linalg.solve((X * (w * m * (1 - m))[:, None]).T @ X, X.T @ (w * (y - m)))
        b += step
        if np.abs(step).max() < 1e-13:
            break
    return b


def county_sandwich(X, score_weight, hessian, g):
    """Covariance matrix clustered by county with an explicit loop over the counties, times G / (G - 1)."""
    B = np.zeros_like(hessian)
    counties = pd.unique(g)
    for c in counties:
        s = (X[g == c] * score_weight[g == c, None]).sum(axis=0)
        B += np.outer(s, s)
    inverse = np.linalg.inv(hessian)
    return inverse @ B @ inverse * len(counties) / (len(counties) - 1)


def average_changes_by_hand(X, y, w, g, columns):
    """Average change per standard deviation and its delta-method standard error for the given columns of a weighted
    logit, from newton_logit and county_sandwich."""
    b = newton_logit(X, y, w)
    m = expit(X @ b)
    V = county_sandwich(X, w * (y - m), (X * (w * m * (1 - m))[:, None]).T @ X, g)
    share = w / w.sum()
    slope = m * (1 - m)
    out = []
    for k in columns:
        gradient = (share * b[k] * slope * (1 - 2 * m)) @ X
        gradient[k] += np.sum(share * slope)
        out.append((b[k] * np.sum(share * slope), np.sqrt(gradient @ V @ gradient)))
    return np.array(out)


def deviance_by_hand(y, m, w):
    total = 0.0
    for yi, mi, wi in zip(y, m, w):
        a = yi * np.log(yi / mi) if yi > 0 else 0.0
        b = (1 - yi) * np.log((1 - yi) / (1 - mi)) if yi < 1 else 0.0
        total += 2 * wi * (a + b)
    return total


def vif_by_hand(M, k, w):
    """Variance inflation factor of column k of M: resident-weighted regression on the other columns."""
    target = M[:, k]
    others = np.column_stack([np.ones(len(target)), np.delete(M, k, axis=1)])
    root = np.sqrt(w)
    b = np.linalg.lstsq(others * root[:, None], target * root, rcond=None)[0]
    residual = target - others @ b
    r2 = 1 - np.sum(w * residual ** 2) / np.sum(w * (target - np.average(target, weights=w)) ** 2)
    return 1 / (1 - r2)


def nearest_areas(xy, k=8):
    """Indices of the k nearest other areas of every area, from the full distance matrix."""
    distance = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=-1)
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1)[:, :k]


def morans_i_by_hand(values, neighbors):
    z = values - values.mean()
    return float((z * z[neighbors].mean(axis=1)).sum() / (z ** 2).sum())


# --------------------------------------------------------------------------------------------- inputs
def test_ranks_and_discrepancy():
    r = dm.weighted_rank([1.0, 2.0, 2.0, 3.0], [1.0, 1.0, 2.0, 4.0])
    assert np.allclose(r, [0.0625, 0.3125, 0.3125, 0.75])
    assert np.isclose(dm.discrepancy(0.8, 0.5), 0.6) and dm.discrepancy(0.3, 0.5) == 0.0


def test_prepare_standardizes_with_resident_weights():
    areas, d, _, _ = fitted()
    w = areas['residents'].to_numpy(float)
    for f in dm.FACTORS:                                               # resident-weighted mean 0 and SD 1
        assert abs(np.average(d['z_' + f], weights=w)) < 1e-12
        assert abs(np.average(d['z_' + f] ** 2, weights=w) - 1) < 1e-12
        assert abs(d['z_' + f].mean()) > 1e-6                          # the unweighted mean is not 0
    assert np.allclose(d['log_records'], np.log(areas['records']))
    y, weight, g = dm.model_arrays(d)
    assert np.allclose(weight, w / w.mean()) and np.array_equal(y, areas['discrepancy'])
    assert list(g) == list(areas['county'])


def test_input_checks():
    areas, d, _, _ = fitted()
    row = np.arange(len(areas)) == 3
    raises(ValueError, 'columns missing', dm.prepare, areas.drop(columns='poverty'))
    # the message names the columns with a missing or infinite value, also a missing county label
    raises(ValueError, "missing or infinite values in the columns of the model: ['poverty']", dm.prepare,
           areas.assign(poverty=np.where(row, np.nan, areas['poverty'])))
    raises(ValueError, "missing or infinite values in the columns of the model: ['records', 'poverty']", dm.prepare,
           areas.assign(poverty=np.where(row, np.nan, areas['poverty']),
                        records=np.where(row, np.inf, areas['records'])))
    raises(ValueError, "missing or infinite values in the columns of the model: ['county']", dm.prepare,
           areas.assign(county=np.where(np.arange(len(areas)) == 0, None, areas['county'])))
    raises(ValueError, 'have to be positive', dm.prepare, areas.assign(records=np.where(row, 0.0, areas['records'])))
    raises(ValueError, 'have to be positive', dm.prepare,
           areas.assign(residents=np.where(row, 0.0, areas['residents'])))
    # a factor without variation, also when its value is not a round number
    raises(ValueError, 'factor poverty has the same value', dm.prepare, areas.assign(poverty=3.0))
    raises(ValueError, 'factor poverty has the same value', dm.prepare, areas.assign(poverty=0.1 + 0.2))
    raises(ValueError, 'at least two counties', dm.prepare, areas.assign(county='one'))
    raises(ValueError, 'the table has no areas;', dm.prepare, areas.iloc[:0])
    # a discrepancy outside 0 to 1
    raises(ValueError, 'between 0 and 1', dm.prepare, areas.assign(discrepancy=areas['discrepancy'] * 3 - 0.5))
    raises(ValueError, 'between 0 and 1', dm.prepare, areas.assign(rank_sampling_rate=areas['rank_sampling_rate'] * 2))
    # ranks and a discrepancy that do not belong to the rows: every second row of a ranked table, or another table
    raises(ValueError, 'not 0.5', dm.prepare, areas.iloc[::2])
    other = random_areas(seed=2)
    raises(ValueError, 'max(0, Q - S) / (1 - S)', dm.prepare, areas.assign(discrepancy=other['discrepancy']))
    # the tolerance of 1e-9 of the discrepancy: a difference just inside passes, one just outside stops
    inside = np.flatnonzero(areas['discrepancy'].between(0.2, 0.8).to_numpy())[0]
    shifted = areas['discrepancy'].to_numpy(float).copy()
    shifted[inside] += 0.5 * dm.RANK_TOLERANCE
    assert len(dm.prepare(areas.assign(discrepancy=shifted))) == len(areas)
    shifted[inside] += 1.5 * dm.RANK_TOLERANCE
    raises(ValueError, 'largest difference 2e-09', dm.prepare, areas.assign(discrepancy=shifted))
    # a design matrix without full column rank in the reported model: a factor with one value per county
    flat = areas.assign(poverty=areas.groupby('county')['poverty'].transform('first'))
    message = raises(ValueError, 'rank 25', dm.fit_model, dm.prepare(flat))
    assert message.startswith('reported model:') and '26 columns' in message
    # the tables of the tests pass, and a table may hold other columns and any row labels
    assert len(dm.prepare(areas.set_index(areas.index + 100).assign(note='text'))) == len(areas)
    # a block size of eigenvectors below 1 is refused before any model is fitted
    raises(ValueError, 'the number of eigenvectors (25) has to be a positive multiple of the block size (0)',
           rm.check_eigenvector_request, 1000, 25, 0)
    # counts in the messages: one eigenvector, one area; 300 eigenvectors, 250 areas
    raises(ValueError, 'asked for 1 eigenvector, but the table has only 1 area;', rm.check_eigenvector_request, 1, 1, 1)
    raises(ValueError, 'asked for 300 eigenvectors, but the table has only 250 areas;', rm.check_eigenvector_request,
           250, 300, 25)
    raises(ValueError, 'random test areas, census_tract: the number of eigenvectors (25) has to be a positive multiple '
           'of the block size (0)', run_models.run, areas, n_eigenvectors=25, eigenvector_step=0, log=lambda *a: None)


def test_a_dataset_in_two_states_is_refused():
    areas, _, _, _ = fitted()
    two_states = areas.assign(state=np.where(np.arange(len(areas)) < 300, 'FL', 'CA'))
    message = raises(ValueError, 'more than one state', run_models.run, two_states, log=lambda *a: None)
    assert "['random test areas']" in message and 'one name per state' in message
    # one state per dataset is accepted: two datasets in two states pass this check and stop at the next one
    two_datasets = pd.concat([areas, areas.assign(dataset='random test areas 2', state='CA')], ignore_index=True)
    raises(ValueError, 'the eigenvector filtering was asked for 2000 eigenvectors', run_models.run, two_datasets,
           n_eigenvectors=2000, log=lambda *a: None)
    # the same rule for the table of the alternative versions: checked alone, by alternative_versions() and by run()
    ranks = ['rank_sampling_rate', 'rank_spatial_representativeness', 'discrepancy']
    versions = two_states.drop(columns=ranks).assign(version='A0')
    expected = ("the rows of a dataset form one model per scale and version, but ['random test areas'] have rows of "
                "more than one state in the table of the alternative versions; give a dataset that covers two states "
                "one name per state")
    for message in (raises(ValueError, expected, av.check_alternative_table, versions),
                    raises(ValueError, expected, av.alternative_versions, versions),
                    raises(ValueError, expected, run_models.run, areas, versions, n_eigenvectors=20,
                           eigenvector_step=10, log=lambda *a: None)):
        assert message == expected, message
    av.check_alternative_table(two_datasets.drop(columns=ranks).assign(version='A0'))
    av.check_alternative_table(versions.drop(columns='state'))


def test_missing_labels_are_refused():
    areas, _, _, _ = fitted()
    versions = areas.drop(columns=['rank_sampling_rate', 'rank_spatial_representativeness', 'discrepancy']).assign(
        version='A0')
    quiet = dict(n_eigenvectors=20, eigenvector_step=10, log=lambda *a: None)

    def without(table, column, rows):
        """The table with no label in `column` in the given rows."""
        return table.assign(**{column: np.where(np.isin(np.arange(len(table)), rows), None, table[column])})
    # a label missing in the first five rows, in the first row only or in the last row only; with and without a
    # state column
    for rows in (np.arange(5), [0], [len(areas) - 1]):
        for column in ['dataset', 'scale', 'county', 'state']:
            tables = [without(areas, column, rows)]
            if column != 'state':
                tables.append(tables[0].drop(columns='state'))
            for table in tables:
                message = raises(ValueError, f'missing value in column {column}', run_models.run, table, **quiet)
                assert message == f'missing value in column {column}', (message, rows, list(table.columns))
        # the table of the alternative versions, checked alone and by run()
        for column in ['dataset', 'state', 'scale', 'version', 'county']:
            tables = [without(versions, column, rows)]
            if column != 'state':
                tables.append(tables[0].drop(columns='state'))
            expected = f'missing value in column {column} of the table of the alternative versions'
            for table in tables:
                message = raises(ValueError, expected, av.alternative_versions, table)
                assert message == expected, (message, rows, list(table.columns))
                message = raises(ValueError, expected, run_models.run, areas, table, **quiet)
                assert message == expected, (message, rows, list(table.columns))
    # before the check of the scale labels
    both = without(areas, 'scale', np.arange(5)).assign(
        scale=lambda t: np.where(np.arange(len(t)) == 9, 'tract', t['scale']))
    assert raises(ValueError, 'missing value', run_models.run, both, log=lambda *a: None) == ('missing value in '
                                                                                              'column scale')
    # a table without a county column (or without a state column) reaches the check of the columns of the model
    raises(ValueError, "random test areas, census_tract: columns missing from the area-level table: ['county']",
           run_models.run, areas.drop(columns=['county', 'state']), log=lambda *a: None)
    # unknown scale labels of any type are listed in the message
    odd = areas.assign(scale=np.where(np.arange(len(areas)) < 3, 'tract', areas['scale']).astype(object))
    odd.loc[odd.index[3], 'scale'] = 1
    message = raises(ValueError, 'unknown scale labels', run_models.run, odd, log=lambda *a: None)
    assert message.startswith("unknown scale labels [1, 'tract']"), message
    # the same check of the table of the alternative versions, checked alone and by run(), after the missing labels
    odd_versions = versions.assign(scale=odd['scale'])
    expected = ("unknown scale labels [1, 'tract'] in the table of the alternative versions; expected ['census_tract', "
                "'block_group']")
    for message in (raises(ValueError, expected, av.check_alternative_table, odd_versions),
                    raises(ValueError, expected, av.alternative_versions, odd_versions),
                    raises(ValueError, expected, run_models.run, areas, odd_versions, **quiet)):
        assert message == expected, message
    message = raises(ValueError, 'missing value', av.check_alternative_table, without(odd_versions, 'scale', [5]))
    assert message == 'missing value in column scale of the table of the alternative versions', message
    both_scales = np.where(np.arange(len(versions)) < 9, 'block_group', 'census_tract')
    av.check_alternative_table(versions.assign(scale=both_scales))                       # the two labels pass


def test_alternative_table_is_checked_before_any_fit():
    """run() checks the table of the alternative versions after the area-level table and before the first fit."""
    areas, _, _, _ = fitted()
    versions = areas.drop(columns=['rank_sampling_rate', 'rank_spatial_representativeness', 'discrepancy']).assign(
        version='A0')
    no_version = versions.assign(version=np.where(np.arange(len(versions)) == 0, None, 'A0'))
    no_county = areas.assign(county=np.where(np.arange(len(areas)) == 0, None, areas['county']))
    cases = [(areas, no_version, 'missing value in column version of the table of the alternative versions'),
             (areas, versions.iloc[:0], 'the table of the alternative versions has no rows'),
             (areas, versions.drop(columns='version'),
              "columns missing from the table of the alternative versions: ['version']"),
             (areas, versions.assign(scale=np.where(np.arange(len(versions)) == 7, 'tract', 'census_tract')),
              "unknown scale labels ['tract'] in the table of the alternative versions; expected ['census_tract', "
              "'block_group']"),
             (areas, versions.assign(state=np.where(np.arange(len(versions)) == 7, 'CA', 'FL')),
              "the rows of a dataset form one model per scale and version, but ['random test areas'] have rows of "
              "more than one state in the table of the alternative versions; give a dataset that covers two states "
              "one name per state"),
             (no_county, no_version, 'missing value in column county'),
             (areas.iloc[:0], versions, 'the area-level table has no rows'),
             (areas.iloc[:0], None, 'the area-level table has no rows'),
             (areas.iloc[:0].drop(columns=['county', 'state']), None, 'the area-level table has no rows'),
             (pd.DataFrame(columns=['dataset', 'scale', 'x', 'y']), None, 'the area-level table has no rows'),
             (areas, versions.assign(state='CA'), 'the state of a dataset in the table of the alternative versions '
              "differs from its state in the area-level table (random test areas: 'CA' instead of 'FL')")]
    fit_model = run_models.fit_model
    for main, alternative, expected in cases:
        fits, lines = [], []
        run_models.fit_model = lambda *args, **kwargs: fits.append(1) or fit_model(*args, **kwargs)
        try:
            message = raises(ValueError, expected, run_models.run, main, alternative, n_eigenvectors=20,
                             eigenvector_step=10, log=lines.append)
        finally:
            run_models.fit_model = fit_model
        assert message == expected and fits == [] and lines == [], (message, len(fits), lines)


def test_states_of_the_two_tables_are_compared():
    """run() compares the state of every dataset that is in both tables, as values (' FL' is not 'FL', the number 12
    is not the text '12'), and only of such datasets: a dataset in one table only passes, and so does a category
    without rows of a categorical column 'dataset' (in either table)."""
    areas, _, _, _ = fitted()
    versions = areas.drop(columns=['rank_sampling_rate', 'rank_spatial_representativeness', 'discrepancy']).assign(
        version='A0', version_label='reported')
    two = pd.concat([areas, areas.assign(dataset='other areas', state='CA')], ignore_index=True)
    other = versions.assign(dataset='other areas', state='CA')
    both = pd.concat([versions, other], ignore_index=True)

    def categorical(table):
        """The table with a categorical column 'dataset' that has one category without rows."""
        return table.assign(dataset=pd.Categorical(table['dataset'], categories=['random test areas', 'other areas',
                                                                                 'no rows']))
    start = ('the state of a dataset in the table of the alternative versions differs from its state in the '
             'area-level table (')
    refused = [(two, pd.concat([versions, other.assign(state='FL')], ignore_index=True),
                "other areas: 'FL' instead of 'CA')"),                  # only the second of two datasets differs
               (two, pd.concat([versions.assign(state='GA'), other.assign(state='FL')], ignore_index=True),
                "random test areas: 'GA' instead of 'FL'; other areas: 'FL' instead of 'CA')"),
               (areas, versions.assign(state=' FL'), "random test areas: ' FL' instead of 'FL')"),
               (areas.assign(state=12), versions.assign(state='12'), "random test areas: '12' instead of 12)"),
               (categorical(two), categorical(pd.concat([versions, other.assign(state='FL')], ignore_index=True)),
                "other areas: 'FL' instead of 'CA')")]
    passed = [(areas, both),                                    # a dataset in the table of the versions only
              (two, versions),                                  # a dataset in the area-level table only
              (two, categorical(versions)),                     # categories without rows in the table of the versions
              (categorical(areas), both),                       # ... in the area-level table
              (categorical(two), categorical(both)),
              (areas.assign(state=1.0), versions.assign(state=1))]  # equal values

    class Reached(Exception):
        """Raised by the stand-in of fit_model: the checks before the first fit passed."""

    def stand_in(*args, **kwargs):
        raise Reached
    fit_model = run_models.fit_model
    run_models.fit_model = stand_in
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for main, alternative, end in refused:
                message = raises(ValueError, start, run_models.run, main, alternative, n_eigenvectors=20,
                                 eigenvector_step=10, log=lambda *a: None)
                assert message == start + end, message
            for i, (main, alternative) in enumerate(passed):
                try:
                    run_models.run(main, alternative, n_eigenvectors=20, eigenvector_step=10, log=lambda *a: None)
                except Reached:
                    continue
                raise AssertionError(f'case {i}: the checks did not reach the first fit')
    finally:
        run_models.fit_model = fit_model
    observed = [str(w.message)[:80] for w in caught if 'observed' in str(w.message)]
    assert observed == [], observed                     # every group-by of a dataset says observed=True


# --------------------------------------------------------------------------------------------- design matrix
def test_design_matrix():
    areas, d, _, f = fitted()
    X = f['X']
    county_means = ['county_mean_' + z for z in ZVARS]
    assert list(X.columns) == ['const'] + ZVARS + CONTROLS[1:] + county_means and X.shape[1] == 26
    assert (X['const'] == 1).all() and np.array_equal(X[ZVARS].to_numpy(), d[ZVARS].to_numpy())
    assert np.allclose(X['log_records'], np.log(areas['records']))
    # cubic B-spline of the sampling-rate rank: one interior knot at the unweighted median of the rank, boundary
    # knots at its smallest and largest value; the first of the five basis functions is left out
    Q = areas['rank_sampling_rate'].to_numpy(float)
    knots = np.r_[[Q.min()] * 4, np.median(Q), [Q.max()] * 4]
    basis = BSpline(knots, np.eye(5), 3)(Q)
    assert np.allclose(X[CONTROLS[1:5]].to_numpy(), basis[:, 1:], atol=1e-12)
    assert np.allclose(basis.sum(axis=1), 1)
    # resident-weighted county means of the standardized factors, by an explicit loop over the counties
    w = areas['residents'].to_numpy(float)
    for z in ZVARS:
        for c in areas['county'].unique():
            k = (areas['county'] == c).to_numpy()
            mean = np.sum(w[k] * d[z].to_numpy()[k]) / np.sum(w[k])
            assert np.allclose(X.loc[k, 'county_mean_' + z], mean, atol=1e-12)
    assert not np.allclose(X['county_mean_' + ZVARS[0]], d.groupby('county')[ZVARS[0]].transform('mean'))
    # county indicators in place of the county means: one column per county but the first
    Xi = dm.design(d, ZVARS, county='indicators')
    indicators = [c for c in Xi.columns if c.startswith('county_')]
    assert len(indicators) == areas['county'].nunique() - 1 and Xi.shape[1] == 16 + len(indicators)
    assert (Xi[indicators].sum(axis=1) == (areas['county'] != '000')).all()
    # the controls-only model
    assert list(dm.design(d, []).columns) == CONTROLS


# --------------------------------------------------------------------------------------------- estimation
def test_fit_uses_resident_weights():
    areas, d, est, f = fitted()
    y, w, g = dm.model_arrays(d)
    X = f['X'].to_numpy(float)
    # the fitted values solve the resident-weighted score equations X' W (y - m) = 0
    assert np.abs(X.T @ (w * (y - f['mu']))).max() < 1e-8
    assert np.abs(X.T @ (y - f['mu'])).max() > 1e-2                    # and not the unweighted ones
    # the coefficients are those of a separate weighted Newton fit, and differ from an unweighted fit
    assert np.allclose(f['beta'], newton_logit(X, y, w), atol=1e-9)
    assert np.abs(f['beta'] - newton_logit(X, y, np.ones(len(y)))).max() > 1e-3
    assert np.allclose(f['mu'], expit(X @ f['beta']))
    # the same residents in other units: nothing changes, because the weights are residents over their mean
    scaled, fs = dm.fit_model(dm.prepare(areas.assign(residents=areas['residents'] * 7)))
    assert np.allclose(scaled['estimate'], est['estimate'], atol=1e-12)
    assert np.allclose(scaled['se'], est['se'], atol=1e-12)
    assert np.isclose(fs['dev'], f['dev'], rtol=1e-12) and np.isclose(fs['qic'], f['qic'], rtol=1e-10)
    # weights that are not divided by their mean give the same coefficients and covariance matrix; the deviance and
    # QIC are multiplied by the mean
    raw = areas['residents'].to_numpy(float)
    fr = dm.fit(d, ZVARS, y, raw, g)
    assert np.allclose(fr['beta'], f['beta'], atol=1e-9) and np.allclose(fr['V'], f['V'], rtol=1e-7, atol=1e-14)
    assert np.isclose(fr['dev'], f['dev'] * raw.mean(), rtol=1e-9)
    assert np.isclose(fr['qic'], f['qic'] * raw.mean(), rtol=1e-7)


def test_standard_errors_are_clustered():
    _, d, _, f = fitted()
    y, w, g = dm.model_arrays(d)
    X = f['X']
    Xv = X.to_numpy(float)
    hessian = (Xv * (w * f['mu'] * (1 - f['mu']))[:, None]).T @ Xv
    # clustered by county: explicit loop over the counties
    assert np.allclose(f['V'], county_sandwich(Xv, w * (y - f['mu']), hessian, g), rtol=1e-8, atol=1e-14)
    # one cluster per area: the heteroskedasticity-robust sandwich times n / (n - 1), computed by hand
    b_single, V_single, mu = dm.fit_fractional_logit(y, X, w, np.arange(len(d)))
    assert np.allclose(f['beta'], b_single)                            # clusters do not change the coefficients
    assert not np.allclose(np.diag(f['V']), np.diag(V_single), rtol=1e-3)
    A = np.linalg.pinv(hessian)
    S = Xv * (w * (y - mu))[:, None]
    n = len(d)
    assert np.allclose(V_single, A @ (S.T @ S) @ A * n / (n - 1))
    # two areas form one cluster: their scores are added before the outer product
    pair = np.arange(n) // 2
    Sg = S.reshape(n // 2, 2, -1).sum(axis=1)
    _, V_pair, _ = dm.fit_fractional_logit(y, X, w, pair)
    assert np.allclose(V_pair, A @ (Sg.T @ Sg) @ A * (n // 2) / (n // 2 - 1))
    # weighted least squares with the same covariance matrix
    gap = (d['rank_sampling_rate'] - d['rank_spatial_representativeness']).to_numpy(float)
    b_ls, V_ls = dm.fit_wls(gap, X, w, g)
    XtWX = (Xv * w[:, None]).T @ Xv
    assert np.allclose(b_ls, np.linalg.lstsq(Xv * np.sqrt(w)[:, None], gap * np.sqrt(w), rcond=None)[0])
    assert np.allclose(V_ls, county_sandwich(Xv, w * (gap - Xv @ b_ls), XtWX, g), rtol=1e-8, atol=1e-14)


def test_estimates_interval_p_and_q():
    areas, d, est, f = fitted()
    y, w, g = dm.model_arrays(d)
    X = f['X'].to_numpy(float)
    columns = list(f['X'].columns)
    assert list(est.columns) == ESTIMATE_COLUMNS and list(est['factor']) == dm.TABLE_ORDER
    assert list(est['group']) == [dm.GROUP_OF[v] for v in dm.TABLE_ORDER]
    assert (est['n_areas'] == len(areas)).all() and (est['n_counties'] == areas['county'].nunique()).all()
    e = est.set_index('factor')
    residents = areas['residents'].to_numpy(float)

    def average_change(beta, k):
        m = expit(X @ beta)
        return np.sum(residents * beta[k] * m * (1 - m)) / residents.sum()
    for factor in dm.FACTORS:
        k = columns.index('z_' + factor)
        # the resident-weighted mean of beta * m * (1 - m)
        assert np.isclose(e.loc[factor, 'estimate'], average_change(f['beta'], k), rtol=1e-12)
        # delta-method standard error with a numerical gradient of the average change in all coefficients
        gradient = np.array([(average_change(f['beta'] + h, k) - average_change(f['beta'] - h, k)) / 2e-6
                             for h in np.eye(len(columns)) * 1e-6])
        assert np.isclose(e.loc[factor, 'se'], np.sqrt(gradient @ f['V'] @ gradient), rtol=1e-6)
    by_hand = average_changes_by_hand(X, y, w, g, [columns.index(z) for z in ZVARS])
    assert np.allclose(e.loc[dm.FACTORS, 'estimate'], by_hand[:, 0], atol=1e-10)
    assert np.allclose(e.loc[dm.FACTORS, 'se'], by_hand[:, 1], atol=1e-10)
    # interval of 1.96 standard errors and two-sided normal p value
    assert np.allclose(est['ci_low'], est['estimate'] - 1.96 * est['se'], rtol=0, atol=1e-15)
    assert np.allclose(est['ci_high'], est['estimate'] + 1.96 * est['se'], rtol=0, atol=1e-15)
    assert np.allclose(est['p'], 2 * stats.norm.sf(np.abs(est['estimate'] / est['se'])), rtol=1e-12, atol=0)
    # Benjamini-Hochberg q within the model, computed by hand
    p = est['p'].to_numpy()
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    assert np.allclose(est['q'].to_numpy()[o], np.minimum(q, 1))
    # the two factors of the test data, and no other factor
    assert e.loc[POSITIVE, 'estimate'] > 0 and e.loc[POSITIVE, 'q'] < 0.05
    assert e.loc[NEGATIVE, 'estimate'] < 0 and e.loc[NEGATIVE, 'q'] < 0.05
    others = e.drop([POSITIVE, NEGATIVE])
    assert others['estimate'].abs().max() < min(abs(e.loc[POSITIVE, 'estimate']), abs(e.loc[NEGATIVE, 'estimate'])) / 2
    # an estimate without a positive standard error is refused
    raises(ValueError, 'not identified', dm.estimate_table, [('z_poverty', 0.0, 0.0)], 10, 2)


def test_known_average_changes_recovered():
    """An outcome drawn from the model with known coefficients: the estimates are within 4 standard errors."""
    _, d, _, f = fitted()
    y0, w, g = dm.model_arrays(d)
    X = f['X']
    truth = pd.Series(0.0, index=X.columns)
    truth['const'], truth['z_' + POSITIVE], truth['z_' + NEGATIVE], truth['spline_2'] = -1.2, 0.8, -0.6, 0.7
    mean = expit(X.to_numpy(float) @ truth.to_numpy())
    y = np.random.default_rng(11).binomial(20, mean) / 20              # fractional outcome with exact zeros
    assert (y == 0).any() and y.max() <= 1
    beta, V, mu = dm.fit_fractional_logit(y, X, w, g, name='test model')
    est = dm.estimate_table(dm.average_marginal_change(beta, V, mu, X, w, ZVARS), len(d), 24).set_index('factor')
    for factor in dm.FACTORS:
        true_change = float(np.sum(w * truth['z_' + factor] * mean * (1 - mean)) / w.sum())
        assert abs(est.loc[factor, 'estimate'] - true_change) < 4 * est.loc[factor, 'se'], factor
    assert est.loc[POSITIVE, 'q'] < 0.05 and est.loc[NEGATIVE, 'q'] < 0.05
    assert est.loc[POSITIVE, 'estimate'] > 0.08 and est.loc[NEGATIVE, 'estimate'] < -0.06


def test_fits_that_do_not_converge_raise():
    areas, d, est, f = fitted()
    y, w, g = dm.model_arrays(d)
    # an outcome that one column separates perfectly has no finite coefficients
    separated = (d['z_' + POSITIVE] > 0).to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                # numerical warnings of the fitting library on the way there
        message = raises(dm.ConvergenceError, 'test model: the fit reproduces the outcome exactly',
                         dm.fit_fractional_logit, separated, f['X'], w, g, 'test model')
    assert '720 areas, 26 columns' in message
    # with two iterations no fit can converge: every function names its model
    iterations = dm.MAX_ITERATIONS
    dm.MAX_ITERATIONS = 2
    try:
        raises(dm.ConvergenceError, 'reported model: the fractional-logit fit did not converge in 2 iterations',
               dm.fit_model, d)
        raises(dm.ConvergenceError, 'controls-only model:', md.model_fit, d)
        raises(dm.ConvergenceError, 'model of the deviance decomposition with no group of factors',
               md.deviance_by_group, d)
        raises(dm.ConvergenceError, 'model of the version:', av.refit_version, areas)
        raises(dm.ConvergenceError, 'random test areas, census_tract, version A0: model of the version:',
               av.alternative_versions, areas.assign(version='A0'))
        raises(dm.ConvergenceError, 'random test areas, census_tract: reported model:', run_models.run, areas,
               n_eigenvectors=40, eigenvector_step=10, log=lambda *a: None)
    finally:
        dm.MAX_ITERATIONS = iterations
    # a fit has converged only if one further Newton step leaves the coefficients where they are
    assert dm.newton_step(y, f['X'].to_numpy(float), w, f['mu']) < 1e-9
    tolerance = dm.STEP_TOLERANCE
    dm.STEP_TOLERANCE = 0.0
    try:
        raises(dm.ConvergenceError, 'reported model: the fractional-logit fit did not converge: one further Newton '
               'step', dm.fit_model, d)
    finally:
        dm.STEP_TOLERANCE = tolerance
    # the delete-one-county refits are tested in the same way
    full_irls = md.irls
    md.irls = lambda y, X, w: full_irls(y, X, w, maxiter=1)
    try:
        message = raises(dm.ConvergenceError, 'delete-one-county jackknife: the refit without county 000',
                         md.jackknife_table, d, est, f)
        assert '690 areas, 26 columns' in message
    finally:
        md.irls = full_irls
    assert md.jackknife_se(f, ZVARS, y, w, g)[3] < md.JACKKNIFE_STEP_TOLERANCE


# --------------------------------------------------------------------------------------------- diagnostics
def test_model_fit_and_deviance_by_group():
    _, d, _, f = fitted()
    y, w, g = dm.model_arrays(d)
    X = f['X']
    # weighted deviance by hand
    three = dm.bernoulli_deviance(np.array([0.0, 0.3, 1.0]), np.array([0.2, 0.5, 0.9]), np.array([1.0, 2.0, 3.0]))
    assert np.isclose(three, 2 * (-np.log(0.8) + 2 * (0.3 * np.log(0.6) + 0.7 * np.log(1.4)) - 3 * np.log(0.9)))
    assert np.isclose(f['dev'], deviance_by_hand(y, f['mu'], w), rtol=1e-12)
    # QIC = -2 quasi-log-likelihood + 2 trace(A V), A being the model-based information matrix
    Xv = X.to_numpy(float)
    A = (Xv * (w * f['mu'] * (1 - f['mu']))[:, None]).T @ Xv
    qll = np.sum(w * (y * np.log(f['mu']) + (1 - y) * np.log(1 - f['mu'])))
    assert np.isclose(f['qll'], qll, rtol=1e-12)
    assert np.isclose(f['qic'], -2 * qll + 2 * np.trace(A @ f['V']), rtol=1e-10)
    assert abs(f['qic'] - (-2 * qll + 2 * X.shape[1])) > 1                 # not the number of parameters

    def deviance_of(columns):
        Xs = X[columns].to_numpy(float)
        return deviance_by_hand(y, expit(Xs @ newton_logit(Xs, y, w)), w)

    def columns_of(*groups):
        factors = [v for group in groups for v in dm.FACTOR_GROUPS[group]]
        return CONTROLS + ['z_' + v for v in factors] + ['county_mean_z_' + v for v in factors]
    null = deviance_by_hand(y, np.full(len(y), np.sum(w * y) / np.sum(w)), w)    # resident-weighted mean
    controls = deviance_of(CONTROLS)
    built, population = deviance_of(columns_of('built_environment')), deviance_of(columns_of('population'))
    both = deviance_of(columns_of('built_environment', 'population'))
    fit = md.model_fit(d).set_index('model')
    full, base = fit.loc['controls_and_ten_factors'], fit.loc['controls_only']
    assert np.isclose(base['null_deviance'], null, rtol=1e-12) and np.isclose(full['null_deviance'], null, rtol=1e-12)
    assert np.isclose(base['deviance'], controls, rtol=1e-10) and np.isclose(full['deviance'], both, rtol=1e-10)
    assert np.isclose(base['deviance_r2'], 1 - controls / null) and np.isclose(full['deviance_r2'], 1 - both / null)
    assert base['increment_over_controls_only_pct_points'] == 0 and base['residual_deviance_accounted_pct'] == 0
    assert np.isclose(full['increment_over_controls_only_pct_points'], 100 * (controls - both) / null)
    assert np.isclose(full['residual_deviance_accounted_pct'], 100 * (controls - both) / controls)
    assert np.isclose(full['qic'], f['qic']) and base['n_parameters'] == 6 and full['n_parameters'] == 26
    assert full['deviance_r2'] > base['deviance_r2'] > 0 and (fit['n_areas'] == len(d)).all()
    # Shapley decomposition over the two groups: the mean of the gain when a group is added first and when it is
    # added second; a group enters with its factors and their county means
    groups = md.deviance_by_group(d).set_index('group')
    assert list(groups.index) == ['built_environment', 'population', 'all_ten_factors']
    gain_built = 0.5 * ((controls - built) + (population - both))
    gain_population = 0.5 * ((controls - population) + (built - both))
    gains = np.array([gain_built, gain_population, controls - both])
    by_hand = pd.DataFrame({'residual_deviance_accounted_pct': 100 * gains / controls,
                            'share_of_all_ten_factors_pct': 100 * gains / (controls - both),
                            'deviance_r2_pct_points': 100 * gains / null}, index=groups.index)
    assert np.allclose(groups[by_hand.columns], by_hand, rtol=1e-8)
    assert abs(gain_built - (controls - built)) > 1e-6 * controls        # the order of the groups matters here
    assert np.isclose(md.shapley({frozenset(): 0, frozenset({0}): 1, frozenset({1}): 2, frozenset({0, 1}): 5}, 2),
                      [2, 3]).all()


def test_variance_inflation():
    areas, d, _, f = fitted()
    w = areas['residents'].to_numpy(float)
    vif = md.variance_inflation(d)
    assert list(vif.columns) == ['group', 'factor', 'vif_factors_only', 'vif_with_county_means']
    assert list(vif['factor']) == dm.TABLE_ORDER
    vif = vif.set_index('factor')
    Z = d[ZVARS].to_numpy(float)
    ZM = f['X'][ZVARS + ['county_mean_' + z for z in ZVARS]].to_numpy(float)       # factors and county means only
    for j, factor in enumerate(dm.FACTORS):
        assert np.isclose(vif.loc[factor, 'vif_factors_only'], vif_by_hand(Z, j, w), rtol=1e-9)
        assert np.isclose(vif.loc[factor, 'vif_with_county_means'], vif_by_hand(ZM, j, w), rtol=1e-9)
    unweighted = np.array([vif_by_hand(Z, j, np.ones(len(w))) for j in range(len(dm.FACTORS))])
    assert np.abs(vif.loc[dm.FACTORS, 'vif_factors_only'] - unweighted).max() > 1e-4      # the weights matter
    assert (vif['vif_factors_only'] >= 1).all() and (vif['vif_with_county_means'] > vif['vif_factors_only']).all()


def test_jackknife():
    areas, d, est, f = fitted()
    jk = md.jackknife_table(d, est, f)
    assert list(jk.columns) == ['group', 'factor', 'estimate', 'ci_low', 'ci_high', 'jackknife_ci_low',
                                'jackknife_ci_high', 'se_ratio', 'n_counties', 'se', 'jackknife_se',
                                'jackknife_excludes_zero']
    assert list(jk['factor']) == dm.TABLE_ORDER and (jk['n_counties'] == areas['county'].nunique()).all()
    same = ['estimate', 'ci_low', 'ci_high', 'se']
    assert np.array_equal(jk[same].to_numpy(), est[same].to_numpy())
    assert np.allclose(jk['jackknife_ci_low'], jk['estimate'] - 1.96 * jk['jackknife_se'], rtol=0, atol=1e-15)
    assert np.allclose(jk['jackknife_ci_high'], jk['estimate'] + 1.96 * jk['jackknife_se'], rtol=0, atol=1e-15)
    assert np.allclose(jk['se_ratio'], jk['jackknife_se'] / est['se']) and not np.allclose(jk['jackknife_se'], jk['se'])
    assert (jk['jackknife_excludes_zero'] == (jk['jackknife_ci_low'] > 0) | (jk['jackknife_ci_high'] < 0)).all()
    assert jk['jackknife_excludes_zero'].any() and not jk['jackknife_excludes_zero'].all()
    # by hand: refit without each county on the design matrix of the full fit; (G - 1) / G times the sum of squares
    y, w, g = dm.model_arrays(d)
    X = f['X'].to_numpy(float)
    index = [list(f['X'].columns).index(z) for z in ZVARS]
    changes = []
    for c in sorted(set(g)):
        keep = g != c
        b = newton_logit(X[keep], y[keep], w[keep])
        m = expit(X[keep] @ b)
        changes.append(b[index] * np.sum(w[keep] * m * (1 - m)) / w[keep].sum())
    changes = np.array(changes)
    G = len(changes)
    by_hand = np.sqrt((G - 1) / G * np.sum((changes - changes.mean(axis=0)) ** 2, axis=0))
    assert np.allclose(jk.set_index('factor').loc[dm.FACTORS, 'jackknife_se'], by_hand, rtol=1e-6)


# --------------------------------------------------------------------------------------------- robustness models
def test_pearson_residuals_and_sign_table():
    assert np.allclose(rm.pearson_residuals(np.array([0.5, 0.0]), np.array([0.2, 0.1])), [0.3 / 0.4, -0.1 / 0.3])
    reported = pd.DataFrame(dict(group='g', factor=['a', 'b', 'c', 'd'], estimate=[0.1, -0.2, 0.3, 0.0],
                                 q=[0.01, 0.01, 0.2, 1.0]))
    models = pd.concat([
        pd.DataFrame(dict(model_number=1, model='first', factor=['a', 'b', 'c', 'd'], estimate=[0.2, 0.3, 0.1, 0.1],
                          p=[0.01, 0.01, 0.01, 0.01], q=[0.2, 0.01, 0.01, 0.01])),
        pd.DataFrame(dict(model_number=2, model='second', factor=['a', 'b', 'c', 'd'], estimate=[0.2, -0.3, -0.1, 0.0],
                          p=[0.01, 0.01, 0.01, 1.0], q=[0.01, 0.01, 0.01, 1.0]))], ignore_index=True)
    s = rm.sign_table(reported, models).set_index('factor')
    assert s['sign_reported'].tolist() == ['positive', 'negative', 'positive', 'zero']
    assert s['significant_reported'].tolist() == [True, True, False, False]
    assert s['sign_model_1'].tolist() == ['positive'] * 4
    assert s['sign_model_2'].tolist() == ['positive', 'negative', 'negative', 'zero']
    assert s['significant_model_1'].tolist() == [False, True, True, True]
    # same sign as the reported model and q < 0.05 (not p < 0.05, and not q < 0.05 with the other sign)
    assert s['models_same_sign_and_significant'].tolist() == [1, 1, 1, 0]
    assert s['models_same_sign'].tolist() == [2, 1, 1, 1]
    three_models = pd.DataFrame(dict(model=['block_group', 'unweighted', 'moran_eigenvectors'], factor='a'))
    numbered = rm.number_models(three_models)
    assert numbered['model_number'].tolist() == [1, 3, 7] and list(numbered.columns)[:2] == ['model_number', 'model']


def test_morans_i_and_its_p_value():
    need_spatial_libraries()
    rng = np.random.default_rng(1)
    xy = rng.random((400, 2))
    values = rng.normal(size=400) + 0.3 * xy[:, 0]                     # weak spatial pattern: a p value in mid-range
    neighbors = nearest_areas(xy)
    before = np.random.get_state()
    I, p = rm.moran_knn(values, xy, 8, 12345)
    after = np.random.get_state()
    # the global random generator of numpy is left as it was
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    # Moran's I with row-standardized weights of the eight nearest areas
    assert abs(I - morans_i_by_hand(values, neighbors)) < 1e-12
    assert abs(I - morans_i_by_hand(values, nearest_areas(xy, 4))) > 1e-3
    # pseudo p value of 999 permutations: (m + 1) / 1000, m the smaller of the numbers of permutations with an I at
    # least as large as the observed one and with a smaller I; the permutations follow from the seed

    def p_by_hand(seed):
        generator = np.random.RandomState(seed)
        z = values - values.mean()
        permuted = np.array([morans_i_by_hand(generator.permutation(z), neighbors) for _ in range(999)])
        larger = int((permuted >= I).sum())
        return (min(larger, 999 - larger) + 1) / 1000
    assert np.isclose(p, p_by_hand(12345)) and 0.01 < p < 0.5
    assert rm.moran_knn(values, xy, 8, 12345) == (I, p)                # the same seed gives the same p value
    p_other = rm.moran_knn(values, xy, 8, 12346)[1]
    assert np.isclose(p_other, p_by_hand(12346)) and p_other != p      # another seed, other permutations
    # a strongly autocorrelated variable has the smallest possible p value, 1 / (999 + 1), also when I is negative
    I_strong, p_strong = rm.moran_knn(xy[:, 0], xy, 8, 1)
    assert I_strong > 0.8 and p_strong == 0.001
    assert rm.moran_knn(xy[:, 0], xy, 8, 1, permutations=99)[1] == 0.01
    # no value for a constant variable or for fewer than ten areas
    assert np.isnan(rm.moran_knn(np.full(400, 2.0), xy, 8, 1)).all()
    assert np.isnan(rm.moran_knn(values[:9], xy[:9], 8, 1)).all()
    # residuals of a fit: Pearson residuals, not weighted, coordinates x and y of the table
    _, d, _, f = fitted()
    y, _, _ = dm.model_arrays(d)
    residuals = (y - f['mu']) / np.sqrt(f['mu'] * (1 - f['mu']))
    I_fit, p_fit = md.moran_of_fit(d, f)
    assert abs(I_fit - morans_i_by_hand(residuals, nearest_areas(d[['x', 'y']].to_numpy(float)))) < 1e-12
    assert 0.001 <= p_fit <= 0.5


def test_moran_eigenvectors():
    need_spatial_libraries()
    _, d, _, _ = fitted()
    n = len(d)
    vectors = rm.moran_eigenvectors(d, n_eigenvectors=40)
    assert list(vectors.columns) == [f'eigenvector_{i}' for i in range(40)] and len(vectors) == n
    # eigenvectors of C (A + A') / 2 C from a dense decomposition, A the binary matrix of the eight nearest areas
    A = np.zeros((n, n))
    A[np.repeat(np.arange(n), 8), nearest_areas(d[['x', 'y']].to_numpy(float)).ravel()] = 1
    C = np.eye(n) - 1 / n
    values, dense = np.linalg.eigh(C @ (A + A.T) / 2 @ C)
    order = np.argsort(values)[::-1]
    for j in range(20):                                                # largest eigenvalues first
        assert 1 - abs(dense[:, order[j]] @ vectors.iloc[:, j].to_numpy()) < 1e-6, j
    assert np.abs(vectors.to_numpy().sum(axis=0)).max() < 1e-6        # centered
    positive = int((values > 1e-6 * values.max()).sum())
    assert 150 < positive < 300
    # requests that the table cannot serve are refused with the numbers and with what to do
    message = raises(ValueError, f'only {positive} of the leading eigenvectors of the table with 720 areas have a '
                     'positive eigenvalue;', rm.moran_eigenvectors, d, n_eigenvectors=300)
    assert 'request fewer eigenvectors' in message and '--eigenvectors' in message
    raises(ValueError, 'asked for 300 eigenvectors', rm.moran_eigenvectors, d.iloc[:250], n_eigenvectors=300)
    raises(ValueError, 'asked for 2 eigenvectors, but only 1 of the leading eigenvectors of the table with 10 areas has '
           'a positive eigenvalue;', rm.moran_eigenvectors, d.iloc[:10], n_eigenvectors=2)
    message = raises(ValueError, 'asked for 300 eigenvectors, but the table has only 250 areas',
                     rm.robustness_models, d.iloc[:250])
    assert 'request fewer eigenvectors' in message
    raises(ValueError, 'multiple of the block size', rm.robustness_models, d, n_eigenvectors=40, step=25)
    raises(ValueError, 'multiple of the block size', rm.robustness_models, d, n_eigenvectors=0, step=10)
    # run() names the dataset and the scale, before any model is fitted
    areas, _, _, _ = fitted()
    message = raises(ValueError, 'random test areas, census_tract: the eigenvector filtering was asked for 300',
                     run_models.run, areas.iloc[:250], log=lambda *a: None)
    assert 'only 250 areas' in message
    raises(ValueError, 'random test areas, census_tract: the eigenvector filtering was asked for 300 eigenvectors, '
           f'but only {positive} of the leading', run_models.run, areas, log=lambda *a: None)


def test_eigenvector_filter_blocks():
    need_spatial_libraries()
    # a strong spatial pattern: Moran's I stays significant, so a request of two blocks is used completely
    d = dm.prepare(random_areas(n_counties=12, seed=5, spatial=3.0))
    y, w, g = dm.model_arrays(d)
    vectors = rm.moran_eigenvectors(d, n_eigenvectors=20)
    for request in (20, 10):                                           # two blocks of 10, and exactly one block
        X, b, V, mu, used, I, p = rm.eigenvector_filter(d, ZVARS, y, w, g, vectors.iloc[:, :request], step=10)
        assert used == request and p < 0.05, (request, used, p)
        assert list(X.columns[-request:]) == list(vectors.columns[:request]) and X.shape[1] == 26 + request
        expected = expit(X.to_numpy(float) @ newton_logit(X.to_numpy(float), y, w))
        assert np.allclose(mu, expected, atol=1e-9)
        residuals = (y - mu) / np.sqrt(mu * (1 - mu))
        assert abs(I - morans_i_by_hand(residuals, nearest_areas(d[['x', 'y']].to_numpy(float)))) < 1e-12
    raises(ValueError, 'fewer eigenvectors than one block', rm.eigenvector_filter, d, ZVARS, y, w, g,
           vectors.iloc[:, :5], step=10)
    # without a spatial pattern the first block is still added: Moran's I is tested after each block
    d = dm.prepare(random_areas(n_counties=12, seed=3))
    y, w, g = dm.model_arrays(d)
    _, f = dm.fit_model(d)
    assert md.moran_of_fit(d, f)[1] >= 0.05
    used, p = rm.eigenvector_filter(d, ZVARS, y, w, g, rm.moran_eigenvectors(d, n_eigenvectors=20), step=10)[4::2]
    assert used == 10 and p >= 0.05


def test_robustness_models():
    need_spatial_libraries()
    areas, d = spatial_table()
    y, w, g = dm.model_arrays(d)
    n = len(d)
    est, f = dm.fit_model(d)
    assert md.moran_of_fit(d, f)[1] < 0.05                             # the residuals have a spatial pattern
    robust, filtered = rm.robustness_models(d, n_eigenvectors=60, step=10)
    assert list(robust.columns) == ['model_number', 'model'] + ESTIMATE_COLUMNS
    assert list(robust['model']) == [m for m in rm.ROBUSTNESS_MODELS[:6] for _ in range(10)]
    assert list(robust['factor']) == dm.TABLE_ORDER * 6
    r = robust.set_index(['model', 'factor'])
    X = f['X'].to_numpy(float)
    columns = list(f['X'].columns)
    index = [columns.index(z) for z in ZVARS]

    def compare(model, by_hand, tolerance=1e-9):
        rows = r.loc[model].loc[dm.FACTORS]
        difference = max(np.abs(rows['estimate'] - by_hand[:, 0]).max(), np.abs(rows['se'] - by_hand[:, 1]).max())
        assert difference < tolerance, (model, difference)

    # (1) eigenvector filtering by an explicit loop: blocks of 10 eigenvectors of a dense decomposition are added
    # until the p value of Moran's I of the Pearson residuals is at least 0.05
    xy = d[['x', 'y']].to_numpy(float)
    neighbors = nearest_areas(xy)
    A = np.zeros((n, n))
    A[np.repeat(np.arange(n), 8), neighbors.ravel()] = 1
    C = np.eye(n) - 1 / n
    values, vectors = np.linalg.eigh(C @ (A + A.T) / 2 @ C)
    E = vectors[:, np.argsort(values)[::-1][:60]]
    for used in range(10, 61, 10):
        Xe = np.column_stack([X, E[:, :used]])
        m = expit(Xe @ newton_logit(Xe, y, w))
        residuals = (y - m) / np.sqrt(m * (1 - m))
        morans_i = morans_i_by_hand(residuals, neighbors)
        p = rm.residual_moran(residuals, d)[1]
        if p >= 0.05:
            break
    assert 10 < used < 60                                              # more than one block, fewer than all
    assert filtered['n_eigenvectors'] == used
    assert abs(filtered['morans_i_with_eigenvectors'] - morans_i) < 1e-6 and filtered['p_with_eigenvectors'] >= 0.05
    # the eigenvectors of the sparse solver are accurate to about six digits
    compare('moran_eigenvectors', average_changes_by_hand(Xe, y, w, g, index), tolerance=1e-6)
    assert (r.loc['moran_eigenvectors', 'n_areas'] == n).all()
    # (2) county indicators in place of county means, counties with at least 10 areas; the spline basis is that of
    # these areas, the standardized factors keep their values
    size = d.groupby('county')['county'].transform('size')
    big = (size >= 10).to_numpy()
    assert (~big).sum() == 4 + 5 + 6 + 7 + 8
    assert (r.loc['county_indicators', 'n_areas'] == big.sum()).all()
    assert (r.loc['county_indicators', 'n_counties'] == 19).all()
    db = d[big].reset_index(drop=True)
    indicators = pd.get_dummies(db['county'], drop_first=True, dtype=float)
    X2 = np.column_stack([np.ones(len(db)), db[ZVARS], dm.design(db, []).drop(columns='const'), indicators])
    compare('county_indicators', average_changes_by_hand(X2, y[big], w[big], g[big], list(range(1, 11))))
    # (3) unweighted
    compare('unweighted', average_changes_by_hand(X, y, np.ones(n), g, index))
    assert np.abs(r.loc['unweighted', 'estimate'] - est.set_index('factor')['estimate']).max() > 1e-4
    # (4) weighted least squares on the signed rank difference Q - S
    gap = (d['rank_sampling_rate'] - d['rank_spatial_representativeness']).to_numpy(float)
    XtWX = (X * w[:, None]).T @ X
    b = np.linalg.solve(XtWX, X.T @ (w * gap))
    V = county_sandwich(X, w * (gap - X @ b), XtWX, g)
    compare('signed_rank_difference', np.column_stack([b[index], np.sqrt(np.diag(V)[index])]))
    assert r.loc[('signed_rank_difference', POSITIVE), 'estimate'] > 0
    # (5) two-part model, probability that the discrepancy is above 0
    positive = y > 0
    assert 0.3 < positive.mean() < 0.7
    compare('two_part_probability', average_changes_by_hand(X, positive.astype(float), w, g, index))
    # (6) two-part model, level where the discrepancy is above 0: the spline basis and the county means are those of
    # these areas, the standardized factors keep their values
    dp = d[positive].reset_index(drop=True)
    assert (r.loc['two_part_level', 'n_areas'] == positive.sum()).all()
    assert (r.loc['two_part_level', 'n_counties'] == dp['county'].nunique()).all()
    Xp = dm.design(dp, ZVARS)
    assert np.array_equal(Xp[ZVARS].to_numpy(), X[positive][:, index])
    assert not np.allclose(Xp['spline_1'], X[positive][:, columns.index('spline_1')])
    compare('two_part_level', average_changes_by_hand(Xp.to_numpy(float), y[positive], w[positive], g[positive], index))
    kept = average_changes_by_hand(X[positive], y[positive], w[positive], g[positive], index)   # nothing recomputed
    assert np.abs(r.loc['two_part_level', 'estimate'].to_numpy() - kept[:, 0]).max() > 1e-6
    # tables on which a robustness model cannot be fitted are refused
    _, small, _, _ = fitted()
    raises(ValueError, 'robustness models 5 and 6', rm.robustness_models,
           small.assign(discrepancy=small['discrepancy'].clip(lower=0.01)), n_eigenvectors=40, step=10)
    few = small.assign(county=np.where(np.arange(len(small)) < 700, 'a', small['county']))
    raises(ValueError, 'robustness model 2', rm.robustness_models, few.iloc[:705], n_eigenvectors=40, step=10)


# --------------------------------------------------------------------------------------------- alternative versions
def test_alternative_versions():
    areas, d, est, _ = fitted()
    base = areas.drop(columns=['rank_sampling_rate', 'rank_spatial_representativeness', 'discrepancy'])
    # version B1: the value is 0 in 30 areas and missing in 10; these 40 areas hold five times their residents
    residents = base['residents'].to_numpy(float).copy()
    residents[:40] *= 5
    base = base.assign(residents=residents)
    other = base.copy()
    other.loc[other.index[:30], 'spatial_representativeness'] = 0.0
    other.loc[other.index[30:40], 'spatial_representativeness'] = np.nan
    # version C1: the value rises steeply with a population factor, so that factor has the largest absolute estimate
    # among the population factors, and it is negative
    steep = expit(1.5 * base['poverty'] + np.random.default_rng(4).normal(0, 1, len(base)))
    third = base.assign(spatial_representativeness=steep, records=base['records'] * 2)
    table = pd.concat([other.assign(version='B1'), base.assign(version='A0'), third.assign(version='C1')],
                      ignore_index=True)
    summary, long = av.alternative_versions(table)
    assert list(summary['version']) == ['A0', 'B1', 'C1']
    assert list(long['version']) == ['A0'] * 10 + ['B1'] * 10 + ['C1'] * 10
    assert list(long['factor']) == dm.TABLE_ORDER * 3
    assert list(long.columns) == ['dataset', 'state', 'scale', 'version'] + ESTIMATE_COLUMNS + [
        'jackknife_se', 'jackknife_ci_low', 'jackknife_ci_high', 'residents_retained_pct']
    s = summary.set_index('version')
    assert s.loc['A0', 'n_areas'] == len(base) and s.loc['A0', 'residents_retained_pct'] == 100
    assert s.loc['B1', 'n_areas'] == len(base) - 40 and s.loc['C1', 'n_areas'] == len(base)
    assert np.isclose(s.loc['B1', 'residents_retained_pct'], 100 * residents[40:].sum() / residents.sum(), rtol=1e-12)
    assert abs(s.loc['B1', 'residents_retained_pct'] - 100 * (len(base) - 40) / len(base)) > 5
    assert (s['factor'] == 'residential_land_share').all() and list(s['n_counties']) == [24, 23, 24]
    # ranks, discrepancy, standardization and county means are recomputed on the areas of the version
    kept = other.iloc[40:]
    w = kept['residents'].to_numpy(float)
    by_hand = kept.assign(rank_sampling_rate=dm.weighted_rank(kept['sampling_rate'], w),
                          rank_spatial_representativeness=dm.weighted_rank(kept['spatial_representativeness'], w))
    by_hand['discrepancy'] = dm.discrepancy(by_hand['rank_sampling_rate'], by_hand['rank_spatial_representativeness'])
    expected, _ = dm.fit_model(dm.prepare(by_hand))
    b1 = long[long['version'] == 'B1'].reset_index(drop=True)
    assert np.allclose(b1[['estimate', 'se', 'q']], expected[['estimate', 'se', 'q']], rtol=0, atol=1e-12)
    assert np.allclose(b1['residents_retained_pct'], s.loc['B1', 'residents_retained_pct'])
    unweighted = dm.weighted_rank(kept['sampling_rate'], np.ones(len(kept)))
    assert np.abs(av.version_areas(other)['rank_sampling_rate'] - unweighted).max() > 0.01
    # jackknife interval of 1.96 jackknife standard errors, beside the clustered interval
    assert np.allclose(long['jackknife_ci_low'], long['estimate'] - 1.96 * long['jackknife_se'], rtol=0, atol=1e-15)
    assert np.allclose(long['jackknife_ci_high'], long['estimate'] + 1.96 * long['jackknife_se'], rtol=0, atol=1e-15)
    assert np.allclose(long['ci_high'], long['estimate'] + 1.96 * long['se'], rtol=0, atol=1e-15)
    assert not np.allclose(long['jackknife_se'], long['se'])
    # the row of the table: residential land share, and the largest absolute estimate among the population factors
    for version in ('A0', 'B1', 'C1'):
        rows = long[long['version'] == version].set_index('factor')
        for column in ('estimate', 'ci_low', 'ci_high', 'jackknife_ci_low', 'jackknife_ci_high', 'q'):
            assert s.loc[version, column] == rows.loc['residential_land_share', column]
        population = rows.loc[dm.FACTOR_GROUPS['population'], 'estimate']
        assert s.loc[version, 'largest_absolute_population_estimate'] == population.abs().max()
        assert s.loc[version, 'largest_absolute_population_factor'] == population.abs().idxmax()
    population = long[long['version'] == 'C1'].set_index('factor').loc[dm.FACTOR_GROUPS['population'], 'estimate']
    assert population['poverty'] < 0 and population.abs().idxmax() == 'poverty' and population.idxmax() != 'poverty'
    # tables that cannot be used
    raises(ValueError, 'has no rows', av.alternative_versions, table.iloc[:0])
    # a table with one row passes the checks of the table and stops at the checks of the model
    raises(ValueError, 'random test areas, census_tract, version A0: the areas of the table lie in 1 county',
           av.alternative_versions, base.iloc[:1].assign(version='A0'))
    raises(ValueError, 'columns missing', av.alternative_versions, table.drop(columns='version'))
    raises(ValueError, 'columns missing', av.version_areas, base.drop(columns='sampling_rate'))
    raises(ValueError, 'random test areas, census_tract, version B1: no area of the version', av.alternative_versions,
           pd.concat([base.assign(version='A0'), base.assign(version='B1', spatial_representativeness=0.0)]))
    # without the reference version the residents retained are not defined
    alone, _ = av.alternative_versions(other.assign(version='B1'))
    assert np.isnan(alone['residents_retained_pct'].iloc[0]) and alone['n_areas'].iloc[0] == len(base) - 40
    # a categorical column 'dataset' with a category without rows gives the same table
    labels = pd.Categorical(other['dataset'], categories=['random test areas', 'no rows'])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        same, _ = av.alternative_versions(other.assign(version='B1', dataset=labels))
    pd.testing.assert_frame_equal(same, alone)
    assert not [w for w in caught if 'observed' in str(w.message)]


def test_rows_left_out_of_a_version():
    """A version keeps the areas in which residents, records, sampling rate and spatial representativeness are finite
    and above 0 and every factor is finite. Its other rows are left out without an error, and the version gives the
    model of the areas kept. In the area-level table the same values of residents, records and the factors stop the
    run; its columns sampling_rate and spatial_representativeness are not used."""
    areas, _, _, _ = fitted()
    base = areas.drop(columns=['rank_sampling_rate', 'rank_spatial_representativeness', 'discrepancy'])
    cells = [(factor, [np.nan, np.inf, -np.inf][i % 3]) for i, factor in enumerate(dm.FACTORS)]     # every factor
    cells += [('residents', 0.0), ('residents', -10.0), ('residents', np.nan), ('residents', np.inf),
              ('records', 0.0), ('records', -3.0), ('records', np.nan), ('sampling_rate', 0.0),
              ('sampling_rate', np.inf), ('spatial_representativeness', 0.0), ('spatial_representativeness', -0.2),
              ('spatial_representativeness', np.nan)]
    marked = base.index[np.arange(5, 5 + 7 * len(cells), 7)]               # one problem per row
    version = base.copy()
    for row, (column, value) in zip(marked, cells):
        version.loc[row, column] = value
    kept = base.drop(index=marked)
    summary, long = av.alternative_versions(pd.concat([base.assign(version='A0'), version.assign(version='B1')],
                                                      ignore_index=True))
    by_hand, by_hand_long = av.alternative_versions(kept.assign(version='B1'))
    s = summary.set_index('version')
    assert s.loc['A0', 'n_areas'] == len(base) and s.loc['B1', 'n_areas'] == len(base) - len(cells) == len(kept)
    assert np.isclose(s.loc['B1', 'residents_retained_pct'], 100 * kept['residents'].sum() / base['residents'].sum(),
                      rtol=1e-12)
    b1 = long[long['version'] == 'B1'].reset_index(drop=True)
    numbers = ESTIMATE_COLUMNS[2:] + ['jackknife_se', 'jackknife_ci_low', 'jackknife_ci_high']
    assert np.allclose(b1[numbers], by_hand_long[numbers], rtol=0, atol=1e-13)
    assert (b1['estimate'] != long.loc[long['version'] == 'A0', 'estimate'].to_numpy()).all()
    d = av.version_areas(version)
    assert list(d['county']) == list(kept['county']) and np.array_equal(d['residents'], kept['residents'])
    # in the area-level table, whose ranks are given, the same values of residents, records and the factors are
    # refused, and the same values of sampling_rate and spatial_representativeness are not looked at
    refused, accepted = 0, 0
    for row, (column, value) in zip(marked, cells):
        changed = areas.assign(**{column: np.where(areas.index == row, value, areas[column])})
        if column in dm.MODEL_COLUMNS + dm.FACTORS:
            message = raises(ValueError, '', dm.prepare, changed)
            assert message.startswith(('the area-level table has missing or infinite values in the columns of the '
                                       f"model: ['{column}']", 'residents and records have to be positive')), message
            refused += 1
        else:
            assert len(dm.prepare(changed)) == len(areas)
            accepted += 1
    assert refused == len(dm.FACTORS) + 7 and accepted == 5


# --------------------------------------------------------------------------------------------- whole runs
def test_tables_without_rows_are_left_out():
    need_spatial_libraries()
    quiet = dict(n_eigenvectors=20, eigenvector_step=10, log=lambda *a: None)
    tracts = random_areas(n_counties=12, seed=41)
    blocks = random_areas(n_counties=12, per_county=36, seed=42).assign(scale='block_group')
    # block groups only: no Table 2 and no Table S7 file; Table S11 has one row, and so has Table S13 with one version
    lines = []
    version = blocks.drop(columns=['rank_sampling_rate', 'rank_spatial_representativeness', 'discrepancy'])
    out = run_models.run(blocks, version.assign(version='A0'), **dict(quiet, log=lines.append))
    assert sorted(out) == ['table_S06_estimates', 'table_S08_model_fit', 'table_S09_deviance_by_group',
                           'table_S10_variance_inflation', 'table_S11_residual_autocorrelation',
                           'table_S12_jackknife', 'table_S13_alternative_versions',
                           'table_S13_alternative_versions_estimates'], sorted(out)
    assert all(len(t) for t in out.values()) and len(out['table_S11_residual_autocorrelation']) == 1
    assert len(out['table_S13_alternative_versions']) == 1 and lines[-1].startswith('alternative versions: 1 model (')
    assert out['table_S11_residual_autocorrelation']['n_eigenvectors'].isna().all()
    # dataset B has census tracts only: robustness models 1 to 6, and the columns of model 7 are empty in its rows
    both = pd.concat([tracts, blocks, tracts.assign(dataset='random test areas B')], ignore_index=True)
    out = run_models.run(both, **quiet)
    assert len(out) == 11 and all(len(t) for t in out.values())
    signs = out['table_S07_robustness'].set_index('dataset')
    assert signs.loc['random test areas', ['sign_model_7', 'significant_model_7']].notna().all().all()
    assert signs.loc['random test areas B', ['sign_model_7', 'significant_model_7']].isna().all().all()
    assert (signs.loc['random test areas B', 'models_same_sign'] <= 6).all()
    robust = out['table_S07_robustness_estimates']
    assert sorted(set(robust.loc[robust['dataset'] == 'random test areas B', 'model_number'])) == list(range(1, 7))
    assert sorted(set(robust.loc[robust['dataset'] == 'random test areas', 'model_number'])) == list(range(1, 8))
    # census tracts only: Table S7 holds models 1 to 6
    out = run_models.run(tracts, **quiet)
    assert len(out) == 11 and not any(c.endswith('_7') for c in out['table_S07_robustness'].columns)
    assert sorted(set(out['table_S07_robustness_estimates']['model_number'])) == list(range(1, 7))


def test_files_have_lf_line_ends():
    """main() writes LF line ends also where the line end of the system is CR LF."""
    table = pd.DataFrame({'dataset': ['random test areas', 'random test areas'], 'estimate': [0.1, -2.5e-17]})
    full_run, line_end = run_models.run, os.linesep
    run_models.run = lambda *args, **kwargs: {'table_test': table, 'table_one_row': table.iloc[1:]}
    os.linesep = '\r\n'
    try:
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'areas.csv').write_text('dataset\n')
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                run_models.main(['--input', str(folder / 'areas.csv'), '--out', str(folder / 'out')])
            written = (folder / 'out' / 'table_test.csv').read_bytes()
            one_row = (folder / 'out' / 'table_one_row.csv').read_bytes()
            assert sorted(p.name for p in (folder / 'out').iterdir()) == ['table_one_row.csv', 'table_test.csv']
    finally:
        run_models.run, os.linesep = full_run, line_end
    assert written == b'dataset,estimate\nrandom test areas,0.1\nrandom test areas,-2.5e-17\n', written
    assert one_row == b'dataset,estimate\nrandom test areas,-2.5e-17\n', one_row
    assert printed.getvalue() == 'wrote table_test.csv (2 rows)\nwrote table_one_row.csv (1 row)\n'


# --------------------------------------------------------------------------------------------- command line
def test_command_line_end_to_end():
    """Writes a small random table to a temporary folder and runs python run_models.py on it."""
    need_spatial_libraries()
    name_b, name_a = 'random test areas B', 'random test areas A'
    first = random_areas(seed=21).assign(dataset=name_b, state='CA')
    first_blocks = random_areas(per_county=36, seed=22).assign(dataset=name_b, state='CA', scale='block_group')
    second = random_areas(seed=23).assign(dataset=name_a)
    second_blocks = random_areas(per_county=36, seed=24).assign(dataset=name_a, scale='block_group')
    # block groups before census tracts in the file; dataset B appears first
    areas = pd.concat([first_blocks, first, second_blocks, second], ignore_index=True)
    base = second.drop(columns=['rank_sampling_rate', 'rank_spatial_representativeness', 'discrepancy'])
    other = base.assign(spatial_representativeness=np.random.default_rng(3).uniform(0.05, 1, len(base)))
    other.loc[other.index[:25], 'spatial_representativeness'] = np.nan         # undefined in 25 areas of the version
    alternative = pd.concat([other.assign(version='B1', version_label='other values', scale='block_group'),
                             other.assign(version='B1', version_label='other values'),
                             base.assign(version='A0', version_label='reported', scale='block_group'),
                             base.assign(version='A0', version_label='reported')], ignore_index=True)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        areas.to_csv(folder / 'areas.csv', index=False)
        alternative.to_csv(folder / 'versions.csv', index=False)
        command = [sys.executable, '-B', str(MODELS / 'run_models.py'), '--input', str(folder / 'areas.csv'),
                   '--out', str(folder / 'out'), '--alternative-input', str(folder / 'versions.csv'),
                   '--eigenvectors', '40', '--eigenvector-step', '10']
        done = subprocess.run(command, capture_output=True, text=True, env=environment)
        assert done.returncode == 0, done.stderr[-2000:]
        assert sorted(p.name for p in (folder / 'out').iterdir()) == sorted(f'{name}.csv' for name in OUTPUT_COLUMNS)
        T = {name: run_models.read_table(folder / 'out' / f'{name}.csv') for name in OUTPUT_COLUMNS}
        # labels are read as text: county labels keep their leading zeros
        assert list(run_models.read_table(folder / 'areas.csv')['county'].unique()[:3]) == ['000', '001', '002']
        # a table that is too small for the default of 300 eigenvectors stops with a message that says so
        failed = subprocess.run(command[:5] + ['--out', str(folder / 'out_default')], capture_output=True, text=True,
                                env=environment)
        assert failed.returncode != 0 and not (folder / 'out_default').exists()
        last_line = failed.stderr.strip().splitlines()[-1]
        assert last_line.startswith('ValueError: random test areas B, census_tract: the eigenvector filtering was '
                                    'asked for 300 eigenvectors'), last_line
        assert 'the table with 720 areas' in last_line and '--eigenvectors' in last_line
    assert done.stdout.count('wrote ') == 13 and 'wrote table_S06_estimates.csv (40 rows)' in done.stdout
    # file names, columns and their order
    for name, columns in OUTPUT_COLUMNS.items():
        assert list(T[name].columns) == columns, name
    # rows and their order: datasets as they first appear, census tracts before block groups, factors as in the
    # tables of the paper, robustness models 1 to 7, the reported version first
    datasets, scales = [name_b, name_a], ['census_tract', 'block_group']
    states = {name_b: 'CA', name_a: 'FL'}
    by_factor = ['dataset', 'scale', 'factor']

    def expected_rows(*levels):
        index = pd.MultiIndex.from_product(levels)
        return [tuple(row) for row in index]

    def rows_of(name, columns):
        return [tuple(row) for row in T[name][columns].itertuples(index=False)]
    s6 = T['table_S06_estimates']
    assert rows_of('table_S06_estimates', by_factor) == expected_rows(datasets, scales, dm.TABLE_ORDER)
    assert (s6['state'] == s6['dataset'].map(states)).all()
    assert (s6['group'] == s6['factor'].map(dm.GROUP_OF)).all()
    assert rows_of('table2_estimates', by_factor) == expected_rows(datasets, scales[:1], dm.TABLE_ORDER)
    assert T['table2_estimates'].equals(s6[s6['scale'] == 'census_tract'].reset_index(drop=True))
    group_rows = ['built_environment', 'population', 'all_ten_factors']
    by_group = ['dataset', 'scale', 'group']
    assert rows_of('table_S09_deviance_by_group', by_group) == expected_rows(datasets, scales, group_rows)
    assert rows_of('table2_deviance', by_group) == expected_rows(datasets, scales[:1], group_rows)
    s9 = T['table_S09_deviance_by_group']
    tract_rows = s9.loc[s9['scale'] == 'census_tract', OUTPUT_COLUMNS['table2_deviance']].reset_index(drop=True)
    assert T['table2_deviance'].equals(tract_rows)
    assert rows_of('table2_models', ['dataset', 'scale']) == expected_rows(datasets, scales[:1])
    assert rows_of('table_S07_robustness', ['dataset', 'factor']) == expected_rows(datasets, dm.TABLE_ORDER)
    assert rows_of('table_S07_robustness_estimates', ['dataset', 'model_number', 'factor']) == expected_rows(
        datasets, range(1, 8), dm.TABLE_ORDER)
    robust = T['table_S07_robustness_estimates']
    assert list(robust['model'].iloc[::10][:7]) == rm.ROBUSTNESS_MODELS
    assert rows_of('table_S08_model_fit', ['dataset', 'scale', 'model']) == expected_rows(
        datasets, scales, ['controls_only', 'controls_and_ten_factors'])
    assert rows_of('table_S10_variance_inflation', by_factor) == expected_rows(datasets, scales, dm.TABLE_ORDER)
    assert rows_of('table_S11_residual_autocorrelation', ['dataset', 'scale']) == expected_rows(datasets, scales)
    assert rows_of('table_S12_jackknife', by_factor) == expected_rows(datasets, scales, dm.TABLE_ORDER)
    versions = [('A0', 'reported'), ('B1', 'other values')]
    assert rows_of('table_S13_alternative_versions', ['dataset', 'state', 'scale', 'version', 'version_label']) == [
        (name_a, 'FL', scale) + version for scale in scales for version in versions]
    assert rows_of('table_S13_alternative_versions_estimates', ['scale', 'version', 'factor']) == expected_rows(
        scales, ['A0', 'B1'], dm.TABLE_ORDER)
    # the files hold what the functions return for the same rows
    for dataset, table in ((name_b, first), (name_a, second)):
        expected, f = dm.fit_model(dm.prepare(table))
        rows = s6[(s6['dataset'] == dataset) & (s6['scale'] == 'census_tract')].reset_index(drop=True)
        assert np.allclose(rows[ESTIMATE_COLUMNS[2:8]], expected[ESTIMATE_COLUMNS[2:8]], rtol=1e-9, atol=1e-12)
        assert (rows['n_areas'] == 720).all() and (rows['n_counties'] == 24).all()
        models = T['table2_models'].set_index('dataset').loc[dataset]
        assert np.isclose(models['mean_discrepancy'], np.average(table['discrepancy'], weights=table['residents']))
        assert models['n_areas'] == 720 and models['n_counties'] == 24
    # model 7 is the reported block-group model of the same dataset
    for dataset in datasets:
        seventh = robust[(robust['dataset'] == dataset) & (robust['model'] == 'block_group')].reset_index(drop=True)
        blocks = s6[(s6['dataset'] == dataset) & (s6['scale'] == 'block_group')].reset_index(drop=True)
        assert seventh[ESTIMATE_COLUMNS].equals(blocks[ESTIMATE_COLUMNS]) and (blocks['n_areas'] == 24 * 36).all()
    # sign table: the two factors of the test data keep their sign in all seven robustness models
    signs = T['table_S07_robustness'].set_index(['dataset', 'factor'])
    for dataset in datasets:
        for factor, sign in ((POSITIVE, 'positive'), (NEGATIVE, 'negative')):
            assert signs.loc[(dataset, factor), 'sign_reported'] == sign
            assert signs.loc[(dataset, factor), 'models_same_sign'] == 7
        assert signs.loc[(dataset, POSITIVE), 'models_same_sign_and_significant'] >= 6
    for k in range(1, 8):
        estimate = robust[robust['model_number'] == k].set_index(['dataset', 'factor'])['estimate']
        assert (signs[f'sign_model_{k}'] == np.where(estimate.loc[signs.index] > 0, 'positive', 'negative')).all()
    assert signs['models_same_sign_and_significant'].between(0, 7).all()
    # Moran's I: both scales, eigenvectors at the census-tract scale only
    moran = T['table_S11_residual_autocorrelation']
    assert moran['morans_i'].between(-1, 1).all() and moran['p'].between(0.001, 0.5).all()
    tracts = moran['scale'] == 'census_tract'
    after = ['n_eigenvectors', 'morans_i_with_eigenvectors', 'p_with_eigenvectors']
    assert moran.loc[tracts, 'n_eigenvectors'].isin([10, 20, 30, 40]).all()
    assert moran.loc[tracts, after].notna().all().all()
    assert moran.loc[~tracts, after].isna().all().all()
    # alternative versions: the reported version reproduces the reported model of the same areas
    summary = T['table_S13_alternative_versions']
    assert list(summary['n_areas']) == [720, 695, 720, 695]
    assert (summary['residents_retained_pct'].iloc[[0, 2]] == 100).all()
    assert summary['residents_retained_pct'].iloc[1] < 100
    alt = T['table_S13_alternative_versions_estimates']
    a0 = alt[(alt['version'] == 'A0') & (alt['scale'] == 'census_tract')].reset_index(drop=True)
    same = s6[(s6['dataset'] == name_a) & (s6['scale'] == 'census_tract')].reset_index(drop=True)
    assert np.allclose(a0[ESTIMATE_COLUMNS[2:8]], same[ESTIMATE_COLUMNS[2:8]], rtol=1e-9, atol=1e-12)


TESTS = [function for name, function in list(globals().items()) if name.startswith('test_') and callable(function)]

if __name__ == '__main__':
    print('Software tests of models/ on random areas generated in memory (tests of the code, not a dataset).')
    passed = skipped = 0
    for test in TESTS:
        try:
            test()
        except Skipped as reason:
            skipped += 1
            print(f'skipped  {test.__name__}: {reason}')
            continue
        passed += 1
        print(f'ok  {test.__name__}')
    print(f'{passed} tests passed' + (f', {skipped} skipped' if skipped else ''))
