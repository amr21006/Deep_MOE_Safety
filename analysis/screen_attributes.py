"""
Lookup screen of every coded field and attribute, and shallow decision trees on the coded attributes: values ranked by
amputation purity in the training years with a support of at least 20 records, added while the training F1 rises, then
applied unchanged to the next year. Fitted on 2015 to 2022 and applied to 2023, and for robustness fitted on 2015 to
2021 and applied to 2022. Development data only; no model of the benchmark is involved.
Writes outputs/screen_attributes.json. Usage: python analysis/screen_attributes.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'screen_attributes.json')


def lookup(tr_codes, tr_y, va_codes, va_y, min_support=20):
    g = pd.DataFrame({'c': tr_codes, 'y': tr_y}).groupby('c')['y'].agg(['mean', 'size'])
    g = g[g['size'] >= min_support].sort_values('mean', ascending=False)
    chosen, best = [], -1.0
    for code in g.index:
        trial = chosen + [code]
        f = f1_score(tr_y, pd.Series(tr_codes).isin(trial).astype(int), zero_division=0)
        if f <= best:
            break
        chosen, best = trial, f
    pred = pd.Series(va_codes).isin(chosen).astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(va_y, pred, labels=[0, 1]).ravel()
    return {'codes_selected': len(chosen), 'train_F1': float(best),
            'coverage_train_amputations': float(pd.Series(tr_codes)[tr_y == 1].isin(chosen).mean()),
            'F1_2023': float(f1_score(va_y, pred, zero_division=0)),
            'precision_2023': float(precision_score(va_y, pred, zero_division=0)),
            'recall_2023': float(recall_score(va_y, pred, zero_division=0)),
            'TP': int(tp), 'FP': int(fp), 'FN': int(fn)}


def frame(df):
    div = {c: L.division(df[c]).astype(float) for c in ('Event', 'Source')}
    cell = (np.floor(df['Latitude'].fillna(-999)).astype(int).astype(str) + '_'
            + np.floor(df['Longitude'].fillna(-999)).astype(int).astype(str))
    return pd.DataFrame({
        'Nature (full code)': df['Nature'], 'Part of Body (full code)': df['Part of Body'],
        'Event (full code)': df['Event'], 'Source (full code)': df['Source'], 'Event division': div['Event'],
        'Source division': div['Source'], 'Primary NAICS': df['Primary NAICS'], 'Site location (1-degree cell)': cell,
        'Month': df['EventDate'].dt.month, 'Weekday': df['EventDate'].dt.dayofweek, 'Quarter': df['Quarter'],
        'Inspection flag': df['has_inspection'], 'Secondary-source flag': df['has_secondary_source']})


def trees(df, tr, va, y):
    X = pd.DataFrame({'event_div': L.division(df['Event']).astype(float), 'source_div': L.division(df['Source']).astype(float),
                      'naics': df['Primary NAICS'].astype(float), 'lat': df['Latitude'].fillna(0),
                      'lon': df['Longitude'].fillna(0), 'month': df.EventDate.dt.month,
                      'weekday': df.EventDate.dt.dayofweek, 'quarter': df.Quarter,
                      'inspection': df.has_inspection, 'secondary': df.has_secondary_source})
    out = {}
    for depth in (3, 5):
        for name, cols in (('all_admitted', list(X.columns)),
                           ('without_inspection', [c for c in X.columns if c != 'inspection'])):
            m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, class_weight='balanced',
                                       random_state=0).fit(X.loc[tr, cols], y[tr])
            p = m.predict_proba(X.loc[va, cols])[:, 1]
            out['depth_%d_%s' % (depth, name)] = {
                'best_F1_2023_any_threshold': float(max(f1_score(y[va], (p >= t).astype(int), zero_division=0)
                                                        for t in np.unique(p))),
                'AP_2023': float(average_precision_score(y[va], p)),
                'importances': {c: float(v) for c, v in zip(cols, m.feature_importances_)}}
    return out


def main():
    df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'))
    y, s = df['y'].to_numpy(), frame(df)
    tr, va = (df.Year <= 2022).to_numpy(), (df.Year == 2023).to_numpy()
    tr2, va2 = (df.Year <= 2021).to_numpy(), (df.Year == 2022).to_numpy()
    screen = {c: lookup(s.loc[tr, c].to_numpy(), y[tr], s.loc[va, c].to_numpy(), y[va]) for c in s.columns}
    screen['_evaluation_on_2022'] = {}
    for c in s.columns:
        r = lookup(s.loc[tr2, c].to_numpy(), y[tr2], s.loc[va2, c].to_numpy(), y[va2])
        screen['_evaluation_on_2022'][c] = {'F1_2022': r['F1_2023'], 'codes_selected': r['codes_selected']}
    json.dump({'screen_attr': screen, 'tree_check': trees(df, tr, va, y)}, open(OUT, 'w'), indent=1)
    print({c: (r['codes_selected'], round(r['F1_2023'], 3)) for c, r in screen.items() if 'F1_2023' in r})


if __name__ == '__main__':
    main()
