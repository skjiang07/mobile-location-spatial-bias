"""Fit the regression models of the discrepancy and write one CSV file per table of the paper.

    python -B run_models.py --input <area-level table> --out <folder> [--alternative-input <area-level table>]
                         [--eigenvectors 300] [--eigenvector-step 25]

--input              CSV file with one row per area and dataset at the census-tract and block-group scales
                     (columns in README.md).
--out                folder for the output files (created if it does not exist).
--alternative-input  optional CSV file with one row per area, dataset, scale and version of spatial
                     representativeness (Table S13).
--eigenvectors       largest number of Moran eigenvectors that robustness model 1 may add (default 300, as in the
                     paper). A census-tract table with fewer than about 1,200 areas needs a smaller number
                     (README.md, "Size of the table").
--eigenvector-step   number of eigenvectors added at a time (default 25, as in the paper); --eigenvectors has to be
                     a multiple of it.

Files written to the output folder (eleven have a file of the same name in results/, with the columns of that file
first; the two files with "estimates" in their name beyond Table 2 and Table S6 hold all estimates behind Tables S7
and S13):
  table2_estimates.csv                          Table 2: estimates of the census-tract models
  table2_deviance.csv                           Table 2: residual deviance accounted for, census tracts
  table2_models.csv                             Table 2: mean discrepancy and size of the census-tract models
  table_S06_estimates.csv                       Table S6: estimates at both scales
  table_S07_robustness.csv                      Table S7: sign and significance in the seven robustness models
  table_S07_robustness_estimates.csv            estimates behind Table S7
  table_S08_model_fit.csv                       Table S8: fit of the models
  table_S09_deviance_by_group.csv               Table S9: residual deviance accounted for by each group of factors
  table_S10_variance_inflation.csv              Table S10: variance inflation factors
  table_S11_residual_autocorrelation.csv        Table S11: spatial autocorrelation of the residuals
  table_S12_jackknife.csv                       Table S12: delete-one-county jackknife intervals
  table_S13_alternative_versions.csv            Table S13 (with --alternative-input)
  table_S13_alternative_versions_estimates.csv  estimates of every factor behind Table S13
A file without rows is not written: a table with block-group rows only, for example, gives no Table 2 and no Table S7
file. Line ends are LF on every system.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alternative_versions import alternative_versions, check_alternative_table  # noqa: E402
from discrepancy_model import ConvergenceError, fit_model, model_arrays, prepare  # noqa: E402
from model_diagnostics import (deviance_by_group, jackknife_table, model_fit, moran_of_fit,  # noqa: E402
                               variance_inflation)
from robustness_models import (check_eigenvector_request, number_models, robustness_models,  # noqa: E402
                               sign_table)

SCALES = ['census_tract', 'block_group']
TEXT_COLUMNS = {'dataset': str, 'state': str, 'scale': str, 'county': str, 'version': str, 'version_label': str}


def read_table(path):
    return pd.read_csv(path, dtype=TEXT_COLUMNS, low_memory=False)


def write_table(table, path):
    """Write a table as CSV with full precision and LF line ends on every system."""
    Path(path).write_bytes(table.to_csv(index=False, lineterminator='\n').encode('utf-8'))


class named:
    """Context manager that puts the dataset and scale in front of the message of an error of the model code
    (ValueError of an input check, ConvergenceError of a fit)."""

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if kind in (ValueError, RuntimeError, ConvergenceError):
            raise kind(f'{self.label}: {error}') from error
        return False


def shown(value):
    """A label as Python writes it, text in quotes, so that ' FL' and 'FL', or 12 and '12', look different in a
    message (a NumPy number as the plain number)."""
    return repr(value.item() if isinstance(value, np.generic) else value)


def run(areas, alternative=None, n_eigenvectors=300, eigenvector_step=25, log=print):
    """All models and diagnostics for an area-level table. Returns a dictionary of tables keyed by file name
    (without the extension); a table without rows is left out. n_eigenvectors and eigenvector_step set the
    eigenvector filtering of robustness model 1 (at most n_eigenvectors Moran eigenvectors, added eigenvector_step at
    a time).

    An error of a check of the whole table names the problem. These checks come before the first model is fitted:
    the columns 'dataset', 'scale', 'x' and 'y' are present, the table has rows, no label is missing in 'dataset',
    'scale', 'county' or 'state', every scale label is known, the rows of a dataset have one state, and the table has
    enough census tracts for the eigenvectors asked for; then the checks of the table of the alternative versions in
    check_alternative_table (the columns 'dataset', 'scale' and 'version' are present, the table has rows, no label
    is missing in 'dataset', 'state', 'scale', 'version' or 'county', every scale label is known, and the rows of a
    dataset have one state) and, where both tables have a column 'state', a dataset that is in both tables has the
    same state in both (the same value: ' FL' is not 'FL', and the number 12 is not the text '12'). The other columns
    and the values of a version are checked when the version is fitted, after the models of the area-level table. An
    error of an input check of one model or of a fit that does not converge names the dataset, the scale and the
    model (and the version). A categorical column 'dataset' may have categories without rows; they are left out."""
    t0 = time.time()
    for c in ['dataset', 'scale', 'x', 'y']:
        if c not in areas.columns:
            raise ValueError(f'column missing from the area-level table: {c}')
    if areas.empty:
        raise ValueError('the area-level table has no rows')
    for c in ['dataset', 'scale', 'county', 'state']:
        if c in areas.columns and areas[c].isna().any():
            raise ValueError(f'missing value in column {c}')
    unknown = sorted(set(areas['scale']) - set(SCALES), key=str)
    if unknown:
        raise ValueError(f'unknown scale labels {unknown}; expected {SCALES}')
    if 'state' in areas.columns:                               # the rows of a dataset form one model per scale
        states = areas.groupby('dataset', sort=False, observed=True)['state'].nunique(dropna=False)
        several = [str(dataset) for dataset, n_states in states.items() if n_states > 1]
        if several:
            raise ValueError(f'the rows of a dataset form one model per scale, but {several} have rows of more than '
                             f'one state; give a dataset that covers two states one name per state')
    tracts = areas.loc[areas['scale'] == 'census_tract', 'dataset'].astype(object)   # no unused category
    for dataset, n_tracts in tracts.value_counts(sort=False).items():
        with named(f'{dataset}, census_tract'):                # before any model is fitted
            check_eigenvector_request(n_tracts, n_eigenvectors, eigenvector_step)
    if alternative is not None:                                # also before any model is fitted
        check_alternative_table(alternative)
        if 'state' in areas.columns and 'state' in alternative.columns:     # Table 2 and Table S13 name one state
            main = areas.groupby('dataset', sort=False, observed=True)['state'].first()
            other = alternative.groupby('dataset', sort=False, observed=True)['state'].first()
            differ = [d for d in main.index if d in other.index and main[d] != other[d]]
            if differ:
                raise ValueError('the state of a dataset in the table of the alternative versions differs from its '
                                 'state in the area-level table (' + '; '.join(f'{d}: {shown(other[d])} instead of '
                                                                               f'{shown(main[d])}' for d in differ)
                                 + ')')
    has_state = 'state' in areas.columns
    estimates, models, robust, signs, fits, groups, vifs, morans, jacks = [], [], [], [], [], [], [], [], []
    for dataset in dict.fromkeys(areas['dataset']):
        part = areas[areas['dataset'] == dataset]
        key = dict(dataset=dataset, **({'state': part['state'].iloc[0]} if has_state else {}))
        reported, tract_models = {}, None
        for scale in SCALES:
            rows = part[part['scale'] == scale]
            if rows.empty:
                continue
            k = dict(key, scale=scale)
            with named(f'{dataset}, {scale}'):
                d = prepare(rows)
                if not np.isfinite(d[['x', 'y']].to_numpy(float)).all():
                    raise ValueError('missing coordinates x, y')
                est, f = fit_model(d)
                reported[scale] = est
                y, w, _ = model_arrays(d)
                estimates.append(est.assign(**k))
                models.append(dict(k, mean_discrepancy=float(np.average(y, weights=w)), n_areas=len(d),
                                   n_counties=int(d['county'].nunique())))
                fits.append(model_fit(d).assign(**k))
                groups.append(deviance_by_group(d).assign(**k))
                vifs.append(variance_inflation(d).assign(**k))
                jacks.append(jackknife_table(d, est, f).assign(**k))
                I, p = moran_of_fit(d, f)
                moran = dict(k, n_areas=len(d), morans_i=I, p=p, n_eigenvectors=np.nan,
                             morans_i_with_eigenvectors=np.nan, p_with_eigenvectors=np.nan)
                if scale == 'census_tract':
                    tract_models, filtered = robustness_models(d, n_eigenvectors=n_eigenvectors,
                                                               step=eigenvector_step)
                    moran.update(filtered)
                morans.append(moran)
            log(f'{dataset}, {scale}: {len(d)} areas, {d["county"].nunique()} counties '
                f'({time.time() - t0:.0f} s)')
        if tract_models is not None:
            if 'block_group' in reported:                  # robustness model 7: the reported block-group model
                tract_models = number_models(pd.concat([tract_models.drop(columns='model_number'),
                                                        reported['block_group'].assign(model='block_group')],
                                                       ignore_index=True))
            robust.append(tract_models.assign(**key))
            signs.append(sign_table(reported['census_tract'], tract_models).assign(**key))

    def table(frames, first):
        if not frames:
            return pd.DataFrame()
        t = pd.concat(frames, ignore_index=True) if isinstance(frames[0], pd.DataFrame) else pd.DataFrame(frames)
        first = [c for c in first if c in t.columns]
        return t[first + [c for c in t.columns if c not in first]]

    def census_tracts(t):
        return t[t['scale'] == 'census_tract'].reset_index(drop=True) if len(t) else t

    lead = ['dataset', 'state', 'scale']
    s6 = table(estimates, lead + ['group', 'factor'])
    s9 = table(groups, lead + ['group'])
    s11 = table(morans, lead)
    if len(s11):
        s11['n_eigenvectors'] = s11['n_eigenvectors'].astype('Int64')
    out = {
        'table2_estimates': census_tracts(s6),
        'table2_deviance': census_tracts(s9)[[c for c in lead + ['group', 'residual_deviance_accounted_pct']
                                              if c in s9.columns]] if len(s9) else s9,
        'table2_models': census_tracts(table(models, lead)),
        'table_S06_estimates': s6,
        'table_S07_robustness': table(signs, ['dataset', 'state', 'group', 'factor']),
        'table_S07_robustness_estimates': table(robust, ['dataset', 'state', 'model_number', 'model', 'group',
                                                         'factor']),
        'table_S08_model_fit': table(fits, lead + ['model']),
        'table_S09_deviance_by_group': s9,
        'table_S10_variance_inflation': table(vifs, lead + ['group', 'factor']),
        'table_S11_residual_autocorrelation': s11,
        'table_S12_jackknife': table(jacks, lead + ['group', 'factor']),
    }
    if alternative is not None:
        summary, long = alternative_versions(alternative)
        first = lead + ['version', 'version_label']
        out['table_S13_alternative_versions'] = table([summary], first)
        out['table_S13_alternative_versions_estimates'] = table([long], first + ['group', 'factor'])
        log(f'alternative versions: {len(summary)} model{"" if len(summary) == 1 else "s"} '
            f'({time.time() - t0:.0f} s)')
    return {name: t for name, t in out.items() if len(t)}


def main(argv=None):
    ap = argparse.ArgumentParser(description='Regression models of the discrepancy (ten factors).')
    ap.add_argument('--input', required=True, help='area-level table (CSV)')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--alternative-input', default=None,
                    help='area-level table of the alternative versions of spatial representativeness (CSV)')
    ap.add_argument('--eigenvectors', type=int, default=300,
                    help='largest number of Moran eigenvectors in robustness model 1 (default 300)')
    ap.add_argument('--eigenvector-step', type=int, default=25,
                    help='number of Moran eigenvectors added at a time (default 25)')
    a = ap.parse_args(argv)
    areas = read_table(a.input)
    alternative = read_table(a.alternative_input) if a.alternative_input else None
    tables = run(areas, alternative, n_eigenvectors=a.eigenvectors, eigenvector_step=a.eigenvector_step)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        write_table(t, out / f'{name}.csv')
        print(f'wrote {name}.csv ({len(t)} row{"" if len(t) == 1 else "s"})')


if __name__ == '__main__':
    main()
