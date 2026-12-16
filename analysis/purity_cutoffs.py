"""
Sensitivity of the label-proxy decisions to the purity cut-off (0.65 to 0.95) at a coverage cut-off of one half.
Same definitions as screen_words.py and coverage.py: values with at least 20 training records, coverage of the
2015-2022 training amputations. Development data only. Writes outputs/purity_cutoffs.json.
Usage: python analysis/purity_cutoffs.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402

RES = os.path.join(ROOT, 'outputs')
CUTS = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def main():
    df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'))
    y = df['y'].to_numpy()
    tr = np.where(df.Year < 2023)[0]
    ytr = y[tr]
    cols = {}
    for c in ('Nature', 'Part of Body', 'Event', 'Source'):
        cols[c] = df[c].astype(str)
        cols[c + ' (division)'] = L.division(df[c]).astype(str)
    cols.update({'Primary NAICS': df['Primary NAICS'].astype(str),
                 'Site location (1-degree cell)': (np.floor(df['Latitude'].fillna(-999)).astype(int).astype(str) + '_'
                                                   + np.floor(df['Longitude'].fillna(-999)).astype(int).astype(str)),
                 'Month': df['EventDate'].dt.month.astype(str), 'Weekday': df['EventDate'].dt.dayofweek.astype(str),
                 'Quarter': df['Quarter'].astype(str), 'Inspection flag': df['has_inspection'].astype(str),
                 'Secondary-source flag': df['has_secondary_source'].astype(str)})
    out = {'cuts': CUTS, 'coverage': {}}
    for name, s in cols.items():
        v = s.iloc[tr].to_numpy()
        g = pd.DataFrame({'c': v, 'y': ytr}).groupby('c')['y'].agg(['mean', 'size'])
        out['coverage'][name] = [float(pd.Series(v)[ytr == 1].isin(g[(g['size'] >= 20) & (g['mean'] >= q)].index).mean())
                                 for q in CUTS]
    raw = df['Final Narrative'].fillna('').astype(str).tolist()
    for regime in ('unmasked', 'outcome', 'strict'):
        t = pd.Series(L.text_variant(raw, regime)).str.replace(r'\[MASK\]', ' maskplaceholder ', regex=True)
        cv = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=20, lowercase=True,
                             token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b')
        A = cv.fit_transform(t.iloc[tr]).tocsc()
        pur = np.asarray(A[ytr == 1].sum(0)).ravel() / np.maximum(np.asarray(A.sum(0)).ravel(), 1)
        out['coverage']['Narrative, ' + regime] = [
            float((np.asarray(A[:, np.where(pur >= q)[0]].sum(1)).ravel() > 0)[ytr == 1].mean()) if (pur >= q).any() else 0.0
            for q in CUTS]
    ts = json.load(open(os.path.join(RES, 'screen_words.json')))
    i90 = CUTS.index(0.90)
    for r in ('unmasked', 'outcome', 'strict'):
        a, b = out['coverage']['Narrative, ' + r][i90], ts[r]['high_purity_coverage_train_amputations']
        assert abs(a - b) < 5e-4, (r, a, b)
    base = {k: v[i90] >= 0.5 for k, v in out['coverage'].items()}
    out['same_decisions'] = {str(q): [k for k, v in out['coverage'].items() if (v[i] >= 0.5) != base[k]]
                             for i, q in enumerate(CUTS)}
    json.dump(out, open(os.path.join(RES, 'purity_cutoffs.json'), 'w'), indent=1)
    for k, v in out['coverage'].items():
        print('%-32s' % k, ' '.join('%.3f' % x for x in v))
    print('changed decisions by cut-off:', out['same_decisions'])


if __name__ == '__main__':
    main()
